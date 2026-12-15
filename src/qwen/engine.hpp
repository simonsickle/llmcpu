#pragma once
#include "weights.hpp"
#include <cstdio>
#include <cstdlib>
#include <memory>
#ifdef QW_AVX2
#include "compat_avx2.hpp"
#else
#include "compat.hpp"
#include "head_screen.hpp"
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

// A same-checkpoint Q4 draft can use the verifier's KV prefix. Both
// networks then pack from the very same mapping, never a file reopened
// by name. The context is local to this single request stream.
struct Context {
    const string path;
    const ModelFile file;
    vector<uint16_t> keys,values;
    explicit Context(const char *name):path(name),file(name) {}
};

struct Engine {
    std::shared_ptr<Context> context;
    bool shared_prefix=false;
    int d,h,layers,heads,kv_heads,kv,hs,vocab,capacity,streams;
    float eps,inv_sqrt;
    const uint16_t *embedding;
    const float *last_norm;
    vector<Layer> layer;
    enum class Output { full, greedy };
    Matrix classifier;
#ifndef QW_AVX2
    std::unique_ptr<HeadScreen> screen;
    void enable_screen(bool shadow,bool huge) {
        const auto &file=context->file;
        require(!draft && streams==1 && (shadow?classifier.compact:!classifier.data.p) &&
                file.architecture=="qwen2" &&
                !file.tensors.contains("output.weight") && !file.tensors.contains("output.bias"),
                "Head screening requires a tied Qwen2.5 classifier without output bias");
        require(__builtin_cpu_supports("avx512vnni"),"Head screening requires AVX-512 VNNI");
        auto next=std::make_unique<HeadScreen>();
        if(!next->prepare(embedding,vocab,d,shadow,huge)) {
            require(!shadow,"Cannot shadow an unsupported BF16 classifier");
            std::fprintf(stderr,"head_screen=disabled reason=unsupported_weights\n");
            return;
        }
        std::fprintf(stderr,"head_screen=%s plane_bytes=%zu\n",shadow?"shadow":"greedy",next->plane_bytes());
        std::fprintf(stderr,"head_storage=%s\n",classifier.data.p?"packed":"mapped");
        screen=std::move(next);
    }
#endif
    vector<float> sine,cosine,x,norm,qkv,attn,tmp,gu,hidden,logits;
    std::unique_ptr<uint32_t[],decltype(&std::free)> pairs{nullptr,&std::free};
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
        else interleave(v,width,n,pairs.get(),prompt?prompt_lanes:lanes);
    }

    Engine(const char *path,int ctx,int streams_,bool compress,bool huge=true,bool is_draft=false,
           const Engine *verifier=nullptr,[[maybe_unused]] Output head=Output::full)
           :capacity(ctx),streams(streams_),draft(is_draft) {
        if(verifier && verifier->context->path==path) {
            require(draft && !verifier->draft && streams==1 && verifier->streams==1 &&
                    ctx==verifier->capacity,"Incompatible shared draft context");
            context=verifier->context;
            shared_prefix=true;
        } else context=std::make_shared<Context>(path);
        const auto &f=context->file;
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
#ifndef QW_AVX2
        // Try the auxiliary table before allocating any packed head. If
        // preparation rejects a weight, use the ordinary classifier.
        if(head==Output::greedy) {
            require(compress,"Head screening requires a lossless body");
            enable_screen(false,huge);
        }
        if(!screen)
#endif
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
        if(!shared_prefix) {
            context->keys.resize(size_t(ctx+lanes)*kv*layers*streams);
            context->values.resize(context->keys.size());
        }
        x.resize(d*max_batch); norm.resize(x.size()); attn.resize(x.size()); tmp.resize(x.size());
        gu.resize(2*h*max_batch); hidden.resize(h*max_batch);
        qkv.resize((d+2*kv)*max_batch); logits.resize(vocab*(draft?1:max_batch));
        if (!draft) {
            // Each row pair reuses the same activation cache lines. Start on a
            // 64-byte boundary so no vector crosses into the next line.
            size_t words=size_t(std::max(h,d))*max_batch;
#ifndef QW_AVX2
            words/=2; // Native BF16 packs two elements per word.
#endif
            // All supported projection widths are multiples of 64.
            pairs.reset(static_cast<uint32_t *>(std::aligned_alloc(64,words*sizeof(uint32_t))));
            require(bool(pairs),"Out of memory allocating interleaved activations");
        }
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
            std::memcpy(context->keys.data()+dest,context->keys.data()+src,hs*sizeof(uint16_t));
            std::memcpy(context->values.data()+dest,context->values.data()+src,hs*sizeof(uint16_t));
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
                _mm_storeu_si128((__m128i *)(context->keys.data()+offset+j),_mm256_cvtps_ph(k,0));
                _mm_storeu_si128((__m128i *)(context->values.data()+offset+j),_mm256_cvtps_ph(value,0));
            }
#else
            for(int j=0;j<hs;j+=16) {
                auto k=_mm512_loadu_ps(v+d+a*hs+j);
                auto value=_mm512_loadu_ps(v+d+kv+a*hs+j);
                _mm256_storeu_si256((__m256i *)(context->keys.data()+offset+j),_mm512_cvtps_ph(k,0));
                _mm256_storeu_si256((__m256i *)(context->values.data()+offset+j),_mm512_cvtps_ph(value,0));
            }
#endif
        }
    }

    template<int width> void attention(int l,int head,int b,const Request &r,int count) {
        const size_t offset=cache_index(l,r.stream,head/(heads/kv_heads),0);
        const int self=r.side<0?r.pos:capacity+r.side;
        const uint16_t *k=context->keys.data()+offset,*v=context->values.data()+offset;
        const float *query=qkv.data()+b*(d+2*kv)+head*width;
        float *out=attn.data()+b*d+head*width;
#ifdef QW_AVX2
        for(int h=0;h<count;h++)
            online_attention<width>(out+h*width,query+h*width,k,v,r.pos,self,inv_sqrt,!prompt);
#else
        const int workers=prompt?1:omp_get_num_threads();
        switch(count) {
            case 1: online_attention<width,1>(out,query,k,v,r.pos,self,inv_sqrt,workers); break;
            case 2: online_attention<width,2>(out,query,k,v,r.pos,self,inv_sqrt,workers); break;
            case 3: online_attention<width,3>(out,query,k,v,r.pos,self,inv_sqrt,workers); break;
            case 4: online_attention<width,4>(out,query,k,v,r.pos,self,inv_sqrt,workers); break;
        }
#endif
    }

    template<int width>
    void prefill_head(int i,int head,const Request *r,int n) {
        auto offset=cache_index(i,r[0].stream,head/(heads/kv_heads),0);
        prompt_attention<width>(attn.data()+head*width,d,qkv.data()+head*width,d+2*kv,
                                context->keys.data()+offset,context->values.data()+offset,r[0].pos,n,inv_sqrt);
    }

    // A batch contains adjacent positions or independent sequences. A rejected
    // speculation needs no cache copies: positions past the accepted prefix are
    // invisible to attention and are overwritten before being read again.
    void evaluate(const Request *r,int n,bool want_logits=true,int reference_batch=1,
                  Output output=Output::full) {
        prompt=!draft && reference_batch>1;
        require(n>0 && n<=max_batch,"Invalid batch");
        if(output==Output::greedy)
            require(!draft && want_logits && !prompt && n==1 && streams==1 && r->side<0,
                    "Head screening requires one direct greedy position");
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
                a.qkv.run(n,pairs.get(),qkv.data(),&draft_input,prompt);
                lap(profile.qkv);
                #pragma omp for schedule(static)
                for(int b=0;b<n;b++) rotate(i,b,r[b]);
                // Prompt-only passes need the complete KV cache. The barrier
                // above finishes its last writes. With no logits requested,
                // the final attention and FFN would only feed discarded x.
                if(!want_logits && i+1==layers) {
                    lap(profile.attention);
                    break;
                }
                if(prompt && reference_batch>=64) {
                    #pragma omp for schedule(static)
                    for(int a=0;a<heads;a++) {
                        if(hs==64) prefill_head<64>(i,a,r,n);
                        else prefill_head<128>(i,a,r,n);
                    }
                } else {
                    // Split heads evenly first, then group only queries for
                    // one token sharing a KV head inside each worker's range.
                    const int workers=omp_get_num_threads(),id=omp_get_thread_num();
                    const int end=n*heads*(id+1)/workers, shared=heads/kv_heads;
                    for(int j=n*heads*id/workers;j<end;) {
                        int b=j/heads, head=j%heads;
                        int count=std::min(end-j,shared-head%shared);
                        if(count>4) count=std::min(4,(count+1)/2); // balance the final two groups
                        if(hs==64) attention<64>(i,head,b,r[b],count);
                        else attention<128>(i,head,b,r[b],count);
                        j+=count;
                    }
                    #pragma omp barrier
                }
                lap(profile.attention);
                #pragma omp single
                prepare(attn.data(),d,n);
                a.attn_out.run(n,pairs.get(),tmp.data(),&draft_input,prompt);
                lap(profile.output);
                #pragma omp single
                {
                    for(int j=0;j<n*d;j++) x[j]+=tmp[j];
                    normalize(x.data(),a.ffn_norm,n);
                }
                a.gate_up.run(n,pairs.get(),gu.data(),&draft_input,prompt);
                lap(profile.up);
                #pragma omp for schedule(static)
                for(int b=0;b<n;b++)
                    swiglu(h,hidden.data()+b*h,gu.data()+2*b*h,gu.data()+(2*b+1)*h);
                #pragma omp single
                prepare(hidden.data(),h,n);
                a.down.run(n,pairs.get(),tmp.data(),&draft_input,prompt);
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
                }
#ifndef QW_AVX2
                else if(screen && output==Output::greedy)
                    screen->run(classifier,pairs.get(),logits.data());
                else if(screen && !classifier.data.p)
                    screen->mapped(n,pairs.get(),logits.data(),prompt);
#endif
                else classifier.run(draft?1:n,pairs.get(),logits.data(),&draft_input,prompt);
                lap(profile.vocab);
            }
        }
#ifndef QW_AVX2
        if(screen && screen->errors) throw std::runtime_error("Greedy head bound, score or tie mismatch");
#endif
    }
};
} // namespace qw
