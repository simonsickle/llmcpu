#pragma once
#include "weights.hpp"
#include <cstdio>
#ifdef QW_AVX2
#include "compat_avx2.hpp"
#else
#include "compat.hpp"
#endif
namespace qw {
struct Layer {
    Matrix qkv, attn_out, gate_up, down;
    const float *attn_norm, *ffn_norm;
    vector<float> bias;
};

struct Profile {
    double attention=0, qkv=0, output=0, up=0, down=0, vocab=0;
    size_t passes=0, heads=0;
    void print() const {
        if (!passes) return;
        double units=1e3/passes;
        std::fprintf(stderr,"passes=%zu logits_passes=%zu ms_per_pass qkv=%.4f rope_attention=%.4f "
                     "out=%.4f gate_up=%.4f down=%.4f vocab=%.4f\n",passes,heads,qkv*units,
                     attention*units,output*units,up*units,down*units,vocab*units);
    }
};

struct Request {
    int id, pos, stream;
    // Alternate leaves have the same absolute position, but a private slot.
    int side=-1;
};

// x is converted once, with the hardware's round-to-nearest-even conversion.
// Interleaving by 64-column chunk lets the assembly advance one pointer.
inline void interleave(const float *x,int width,int n,uint32_t *pairs,int step) {
#ifdef QW_AVX2
    (void)step;
    // Emulate round-to-nearest-even BF16 conversion without changing MXCSR.
    // Each 32-bit word holds the high 16 bits of two consecutive rounded lanes.
    const auto bf=[](__m256 y) {
        auto a=_mm256_castps_si256(y);
        auto lsb=_mm256_and_si256(_mm256_srli_epi32(a,16),_mm256_set1_epi32(1));
        auto rounded=_mm256_add_epi32(a,_mm256_add_epi32(_mm256_set1_epi32(0x7fff),lsb));
        auto tiny=_mm256_cmpeq_epi32(_mm256_and_si256(a,_mm256_set1_epi32(0x7f800000)),_mm256_setzero_si256());
        return _mm256_blendv_epi8(rounded,_mm256_and_si256(a,_mm256_set1_epi32(INT32_MIN)),tiny);
    };
    for(int j=0;j<n*width;j+=16) {
        auto a=bf(_mm256_loadu_ps(x+j)),b=bf(_mm256_loadu_ps(x+j+8));
        auto words=_mm256_packus_epi32(_mm256_srli_epi32(a,16),_mm256_srli_epi32(b,16));
        expand_pairs(pairs+j,_mm256_permute4x64_epi64(words,0xd8));
    }
#else
    for(int b=0;b<n;b++) for(int j=0;j<width;j+=32) {
        int base=b/step*step, group=std::min(step,n-base);
        auto a=_mm512_loadu_ps(x+size_t(b)*width+j);
        auto c=_mm512_loadu_ps(x+size_t(b)*width+j+16);
        auto y=_mm512_cvtne2ps_pbh(c,a);
        _mm512_storeu_si512(pairs+base*(width/2)+(j/64*group+b-base)*32+(j%64)/2,(__m512i)y);
    }
#endif
}

struct Engine {
    ModelFile f;
    int d,h,layers,heads,kv_heads,kv,hs,vocab,capacity,streams;
    float eps,inv_sqrt;
    const uint16_t *embedding;
    const float *last_norm;
    vector<Layer> layer;
    Matrix classifier;
    vector<float> sine,cosine,x,norm,qkv,attn,tmp,gu,hidden,logits;
    vector<uint32_t> pairs;
    vector<uint16_t> keys,values;
    size_t body_bytes=0;
    Profile profile;
    bool timing=false, draft, interleaved, prompt=false;
    DraftInput draft_input;
    vector<int> draft_tiles;
    void start_draft(int shortlist, const vector<int> &prefix) {
        draft_tiles.clear();
        if(!shortlist || shortlist>=vocab) return;
        // Rank-ordered BPE vocabulary, plus every token tile in this prompt
        // and the special-token range. The verifier always uses all logits.
        vector<bool> enabled(vocab/64);
        for(int i=0;i<shortlist;i+=64) enabled[i/64]=true;
        for(int i:prefix) enabled[i/64]=true;
        if(vocab==151936) for(int i=151643/64;i<vocab/64;i++) enabled[i]=true;
        for(int i=0;i<vocab/64;i++) if(enabled[i]) draft_tiles.push_back(i);
        std::fill(logits.begin(),logits.begin()+vocab,-INFINITY);
    }
    void prepare(const float *v,int width,int n) {
        if (draft) draft_prepare(v,width,n,draft_input.input,draft_input.correction,draft_input.scales);
        else interleave(v,width,n,pairs.data(),prompt?prompt_lanes:lanes);
    }

    Engine(const char *path,int ctx,int streams_,bool compress,bool huge=true,bool is_draft=false):
            f(path),capacity(ctx),streams(streams_),draft(is_draft) {
        const string arch=f.architecture+".";
        interleaved=f.architecture=="llama";
        d=f.ints.at(arch+"embedding_length");
        h=f.ints.at(arch+"feed_forward_length");
        layers=f.ints.at(arch+"block_count");
        heads=f.ints.at(arch+"attention.head_count");
        kv_heads=f.ints.at(arch+"attention.head_count_kv");
        eps=f.floats.at(arch+"attention.layer_norm_rms_epsilon");
        float base=f.floats.at(arch+"rope.freq_base");
        vocab=f.tensors.at("token_embd.weight").rows;
        if (interleaved) {
            require(d==2048 && h==5632 && layers==22 && heads==32 && kv_heads==4 &&
                    vocab==32000 && f.tensors.contains("output.weight"),"Expected TinyLlama-1.1B");
        } else {
            require((d==896 && h==4864 && layers==24 && heads==14 && kv_heads==2) ||
                    (d==1536 && h==8960 && layers==28 && heads==12 && kv_heads==2) ||
                    (d==2048 && h==11008 && layers==36 && heads==16 && kv_heads==2),
                    "Expected Qwen2.5-0.5B, 1.5B or 3B");
            require(vocab==151936 && !f.tensors.contains("output.weight"),
                    "Expected tied Qwen2.5 BF16 GGUF");
        }
        require(eps>0 && base>0 && std::isfinite(base) && std::isfinite(eps),"Invalid norm or RoPE parameters");
        require(!draft || std::max(h,d)<=max_draft_dim,"Model exceeds draft input capacity");
        require(ctx>0 && ctx<=32768 && uint32_t(ctx)<=f.ints.at(arch+"context_length") &&
                streams>=1 && streams<=max_batch && ctx*streams<=65536,"Invalid context allocation");
        hs=d/heads; kv=hs*kv_heads; inv_sqrt=1.f/std::sqrt(float(hs));
        embedding=f.tensor<uint16_t>("token_embd.weight",d,vocab);
        last_norm=f.tensor<float>("output_norm.weight",d);
        auto output=interleaved?f.tensor<uint16_t>("output.weight",d,vocab):embedding;
        classifier.pack(d,{{output,vocab}},compress,huge,draft);
        layer.resize(layers);
        for(int i=0;i<layers;i++){
            string p="blk."+std::to_string(i)+".";
            auto weight=[&](const char *name,int rows,int cols) {
                return WeightSource{f.tensor<uint16_t>(p+name+".weight",cols,rows),rows};
            };
            Layer &a=layer[i];
            a.attn_norm=f.tensor<float>(p+"attn_norm.weight",d);
            a.ffn_norm=f.tensor<float>(p+"ffn_norm.weight",d);
            if(!interleaved) for(auto name:{"attn_q","attn_k","attn_v"}) {
                int count=string(name)=="attn_q"?d:kv;
                auto v=f.tensor<float>(p+name+".bias",count);
                a.bias.insert(a.bias.end(),v,v+count);
            }
            a.qkv.pack(d,{weight("attn_q",d,d),weight("attn_k",kv,d),
                          weight("attn_v",kv,d)},compress,huge,draft);
            a.attn_out.pack(d,{weight("attn_output",d,d)},compress,huge,draft);
            a.gate_up.pack(d,{weight("ffn_gate",h,d),weight("ffn_up",h,d)},compress,huge,draft);
            a.down.pack(h,{weight("ffn_down",d,h)},compress,huge,draft);
            body_bytes+=a.qkv.bytes+a.attn_out.bytes+a.gate_up.bytes+a.down.bytes;
        }
        sine.resize(ctx*hs/2); cosine.resize(sine.size());
        float ratio=std::pow(base,-2.f/hs);
        for(int p=0;p<ctx;p++) {
            float phase=p;
            for(int j=0;j<hs/2;j++){
                sine[p*hs/2+j]=std::sin(phase);
                cosine[p*hs/2+j]=std::cos(phase);
                phase*=ratio;
            }
        }
        keys.resize(size_t(ctx+lanes)*kv*layers*streams);
        values.resize(keys.size());
        x.resize(d*max_batch); norm.resize(x.size()); attn.resize(x.size()); tmp.resize(x.size());
        gu.resize(2*h*max_batch); hidden.resize(h*max_batch);
        qkv.resize((d+2*kv)*max_batch); logits.resize(vocab*(draft?1:max_batch));
#ifdef QW_AVX2
        pairs.resize(std::max(h,d)*max_batch);
#else
        pairs.resize(std::max(h,d)*max_batch/2);
#endif
    }

    void clear() {
        // Reset in place, without an aligned aggregate temporary on the stack.
        profile.attention=profile.qkv=profile.output=profile.up=profile.down=profile.vocab=0;
        profile.passes=profile.heads=0;
    }
    void rewind(int) {} // causal attention never visits positions after the cursor
    const float *row(int i) const { return logits.data()+i*vocab; }

    size_t cache_index(int layer_id,int s,int head,int pos) const {
        return (((size_t(layer_id)*streams+s)*kv_heads+head)*(capacity+lanes)+pos)*hs;
    }
    void commit(const Request &r) {
        // Only a verified alternate leaf becomes part of the visible prefix.
        for (int i=0;i<layers;i++) for (int a=0;a<kv_heads;a++) {
            size_t dest=cache_index(i,r.stream,a,r.pos);
            size_t src=cache_index(i,r.stream,a,capacity+r.side);
            std::memcpy(keys.data()+dest,keys.data()+src,hs*sizeof(uint16_t));
            std::memcpy(values.data()+dest,values.data()+src,hs*sizeof(uint16_t));
        }
    }

    void normalize(const float *input,const float *scale,int batch) {
        for(int b=0;b<batch;b++) {
            auto v=input+b*d;
            double sum=0;
            for(int j=0;j<d;j++) sum+=double(v[j]*v[j]);
            float factor=1.f/std::sqrt(float(sum/d)+eps);
            #pragma omp simd
            for(int j=0;j<d;j++) norm[b*d+j]=v[j]*factor*scale[j];
        }
        prepare(norm.data(),d,batch);
    }

    void rotate(int i,int b,const Request &r) {
        auto v=qkv.data()+b*(d+2*kv);
        if(!interleaved) for(int j=0;j<d+2*kv;j++) v[j]+=layer[i].bias[j];
        const float *c=cosine.data()+r.pos*hs/2,*s=sine.data()+r.pos*hs/2;
        for(int a=0;a<d+kv;a+=hs){
            if (interleaved) {
                #pragma omp simd
                for(int j=0;j<hs/2;j++) {
                    float u=v[a+2*j],t=v[a+2*j+1];
                    v[a+2*j]=u*c[j]-t*s[j];
                    v[a+2*j+1]=u*s[j]+t*c[j];
                }
                continue;
            }
            #pragma omp simd
            for(int j=0;j<hs/2;j++) {
                float u=v[a+j], t=v[a+j+hs/2];
                v[a+j]=u*c[j]-t*s[j];
                v[a+j+hs/2]=u*s[j]+t*c[j];
            }
        }
        for(int a=0;a<kv_heads;a++) {
            size_t offset=cache_index(i,r.stream,a,r.side<0?r.pos:capacity+r.side);
#ifdef QW_AVX2
            for(int j=0;j<hs;j+=8) {
                auto k=_mm256_loadu_ps(v+d+a*hs+j);
                auto value=_mm256_loadu_ps(v+d+kv+a*hs+j);
                _mm_storeu_si128((__m128i *)(keys.data()+offset+j),_mm256_cvtps_ph(k,0));
                _mm_storeu_si128((__m128i *)(values.data()+offset+j),_mm256_cvtps_ph(value,0));
            }
#else
            for(int j=0;j<hs;j+=16) {
                auto k=_mm512_loadu_ps(v+d+a*hs+j);
                auto value=_mm512_loadu_ps(v+d+kv+a*hs+j);
                _mm256_storeu_si256((__m256i *)(keys.data()+offset+j),_mm512_cvtps_ph(k,0));
                _mm256_storeu_si256((__m256i *)(values.data()+offset+j),_mm512_cvtps_ph(value,0));
            }
#endif
        }
    }

    template<int width> void attention(int l,int head,int b,const Request &r) {
        const size_t offset=cache_index(l,r.stream,head/(heads/kv_heads),0);
        const int self=r.side<0?r.pos:capacity+r.side;
        const uint16_t *k=keys.data()+offset,*v=values.data()+offset;
        const float *query=qkv.data()+b*(d+2*kv)+head*width;
        online_attention<width>(attn.data()+b*d+head*width,query,k,v,r.pos,self,inv_sqrt,!prompt);
    }

    template<int width>
    void prefill_head(int i,int head,const Request *r,int n) {
        auto offset=cache_index(i,r[0].stream,head/(heads/kv_heads),0);
        prompt_attention<width>(attn.data()+head*width,d,qkv.data()+head*width,d+2*kv,
                                keys.data()+offset,values.data()+offset,r[0].pos,n,inv_sqrt);
    }

    // A batch contains adjacent positions or independent sequences. A rejected
    // speculation needs no cache copies: positions past the accepted prefix are
    // invisible to attention and are overwritten before being read again.
    void evaluate(const Request *r,int n,bool want_logits=true,int reference_batch=1) {
        prompt=!draft && reference_batch>1;
        require(n>0 && n<=max_batch,"Invalid batch");
        for(int b=0;b<n;b++) {
            require(r[b].id>=0 && r[b].id<vocab && r[b].pos>=0 && r[b].pos<capacity &&
                    r[b].stream>=0 && r[b].stream<streams && r[b].side<lanes,"Invalid token or position");
            auto e=embedding+size_t(r[b].id)*d;
            for(int j=0;j<d;j++) x[b*d+j]=std::bit_cast<float>(uint32_t(e[j])<<16);
        }
        profile.passes++; profile.heads+=want_logits;
        #pragma omp parallel
        {
            bool track=timing && omp_get_thread_num()==0;
            double tic=track?omp_get_wtime():0;
            auto lap=[&](double &counter) {
                if(track) { double t=omp_get_wtime(); counter+=t-tic; tic=t; }
            };
            for(int i=0;i<layers;i++){
                const Layer &a=layer[i];
                #pragma omp single
                normalize(x.data(),a.attn_norm,n);
                a.qkv.run(n,pairs.data(),qkv.data(),&draft_input,prompt);
                lap(profile.qkv);
                #pragma omp for schedule(static)
                for(int b=0;b<n;b++) rotate(i,b,r[b]);
                if(prompt && reference_batch>=64) {
                    #pragma omp for schedule(static)
                    for(int a=0;a<heads;a++) {
                        if(hs==64) prefill_head<64>(i,a,r,n);
                        else prefill_head<128>(i,a,r,n);
                    }
                } else {
                    #pragma omp for schedule(static)
                    for(int j=0;j<n*heads;j++) {
                        int b=j/heads, head=j%heads;
                        if (hs==64) attention<64>(i,head,b,r[b]);
                        else attention<128>(i,head,b,r[b]);
                    }
                }
                lap(profile.attention);
                #pragma omp single
                prepare(attn.data(),d,n);
                a.attn_out.run(n,pairs.data(),tmp.data(),&draft_input,prompt);
                lap(profile.output);
                #pragma omp single
                {
                    for(int j=0;j<n*d;j++) x[j]+=tmp[j];
                    normalize(x.data(),a.ffn_norm,n);
                }
                a.gate_up.run(n,pairs.data(),gu.data(),&draft_input,prompt);
                lap(profile.up);
                #pragma omp for schedule(static)
                for(int b=0;b<n;b++)
                    swiglu(h,hidden.data()+b*h,gu.data()+2*b*h,gu.data()+(2*b+1)*h);
                #pragma omp single
                prepare(hidden.data(),h,n);
                a.down.run(n,pairs.data(),tmp.data(),&draft_input,prompt);
                #pragma omp single
                for(int j=0;j<n*d;j++) x[j]+=tmp[j];
                lap(profile.down);
            }
            if(want_logits){
                #pragma omp single
                normalize(x.data()+(draft?(n-1)*d:0),last_norm,draft?1:n);
                if(draft && !draft_tiles.empty()) {
                    project_draft(classifier.data.p,1,vocab,d,draft_input,logits.data(),
                                  draft_tiles.data(),draft_tiles.size());
                } else classifier.run(draft?1:n,pairs.data(),logits.data(),&draft_input,prompt);
                lap(profile.vocab);
            }
        }
    }
};
} // namespace qw
