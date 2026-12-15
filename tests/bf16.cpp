#include "weights.hpp"
#include "compat.hpp"
#include "qwen_head.hpp"
#include <random>
#include <cstdio>
using namespace qw;

// Row-major oracle using two independent accumulators per output. Calling
// the reference library is optional, so the tests can run on a clean build.
#ifdef COMPARE_GGML
extern "C" void ggml_vec_dot_bf16(int,float *,size_t,const uint16_t *,size_t,const uint16_t *,size_t,int);
#endif
static float reference(const uint16_t *w,const uint32_t *x,int k,int stride,bool prompt) {
    vector<uint32_t> row(k/2);
    for(int j=0;j<k/64;j++)
        std::memcpy(row.data()+j*32,x+j*stride*32,128);
#ifdef COMPARE_GGML
    if(!prompt) {
        float result;
        ggml_vec_dot_bf16(k,&result,0,w,0,reinterpret_cast<const uint16_t *>(row.data()),0,1);
        return result;
    }
#endif
    __m512 a=_mm512_setzero_ps(),b=a;
    for(int j=0;j<k;j+=64) {
        auto weights=(__m512bh)_mm512_loadu_si512(w+j);
        auto inputs=(__m512bh)_mm512_loadu_si512(row.data()+j/2);
        a=_mm512_dpbf16_ps(a,weights,inputs);
        weights=(__m512bh)_mm512_loadu_si512(w+j+32);
        inputs=(__m512bh)_mm512_loadu_si512(row.data()+j/2+16);
        if(prompt) a=_mm512_dpbf16_ps(a,weights,inputs);
        else b=_mm512_dpbf16_ps(b,weights,inputs);
    }
    if(prompt) return _mm512_reduce_add_ps(a);
    return _mm512_reduce_add_ps(a)+_mm512_reduce_add_ps(b);
}

static void check(int n,int k,int kind) {
    std::mt19937 rng(6321+kind);
    vector<uint16_t> w(n*k);
    for(auto &v:w) {
        // A small high-byte alphabet, rare outliers, and all-literal data.
        int h=(rng()&7)+55+128*(rng()&1);
        if (kind==1 && rng()%900==0) h=45;
        if (kind==2) h=40+rng()%25;
        v=kind==3 ? 0 : (h<<8) | (rng()&255);
    }
    for(bool compact:{false,true}){
        Matrix m;
        m.pack(k,{{w.data(),64},{w.data()+64*k,n-64}},compact);
        for(bool prompt:{false,true}) for(int batch:{1,2,3,4,5,6,7,8,9,10,11,12,13,17,23,24,25,36,47,48}){
            int step=prompt?prompt_lanes:lanes;
            vector<uint32_t> x(k/2*batch);
            for(auto &v:x) v=(0x3f003f00u|(rng()&0x80ff80ffu));
            vector<float> y(n*batch+2,987.5f);
            #pragma omp parallel
            m.run(batch,x.data(),y.data()+1,nullptr,prompt);
            for(int b=0;b<batch;b++) for(int r=0;r<n;r++){
                int base=b/step*step;
                float ref=reference(w.data()+r*k,x.data()+base*(k/2)+32*(b-base),
                                    k,std::min(step,batch-base),prompt);
                if(std::bit_cast<uint32_t>(ref)!=std::bit_cast<uint32_t>(y[1+b*n+r])){
                    std::fprintf(stderr,"Mismatch %d %d %d %d %d %d %d %.9g %.9g\n",n,k,kind,
                                 compact,batch,b,r,ref,y[1+b*n+r]);
                    std::exit(1);
                }
            }
            require(y.front()==987.5f && y.back()==987.5f,"Out-of-bounds store");
        }
    }
}

// Use the original C packer as a byte oracle, including zero groups,
// opposite signs tied for largest magnitude, and exact rounding ties.
static void check_draft_packing() {
    std::mt19937 rng(91537);
    for(int width:{32,64,896,1536,2048,4864,8960,11008}) {
        constexpr int rows=128;
        vector<uint16_t> data(rows*width+1);
        auto w=data.data()+1;
        for(auto &x:data) x=uint16_t((rng()&0x8000)|(0x3680+rng()%2500));
        for(int r=0;r<rows;r++) for(int j=0;j<32;j++) {
            auto &x=w[r*width+j];
            switch(r%8) {
                case 0: x=0; break;
                case 1: x=(j%2?0x8000:0)|0x3f80; break;
                case 2: x=(j%2?0x8000:0)|0x0040; break;
                case 3: x=(j%2?0:0x8000)|0x3f80; break;
                case 4: x=j==31?0x4000:0x3c80; break;
                case 5: x=j==0?0xbf80:0x3d80; break;
            }
        }
        const size_t bytes=size_t(rows/64)*(width/32)*1152;
        vector<uint8_t> ref(bytes+128,0xaa),out(ref);
        draft_pack_bf16(ref.data()+64,w,rows,width);
        pack_draft_512(out.data()+64,w,rows,width);
        require(ref==out,"AVX-512 draft pack differs from scalar Q4 bytes or guards");
    }
}

// A row-at-a-time oracle, with scalar dot lanes and no shared key or
// value conversions. Check both regular positions and private leaves.
template<int W>
static void reference_attention(float *out,const float *query,const uint16_t *k,const uint16_t *v,
                                int pos,int self,float scale,int workers) {
    const int padded=(pos/256+1)*256;
    const int step=padded>=512?(padded+workers-1)/workers:padded;
    float peak=-INFINITY,total=0;
    std::fill_n(out,W,0.f);
    for(int begin=0;begin<=pos;begin+=step) {
        float local=-INFINITY,z=0,acc[W]{};
        for(int t=begin;t<std::min(begin+step,pos+1);t++) {
            const int idx=(t==pos?self:t)*W;
            float p[64]{};
            for(int j=0;j<W;j++) p[j%64]=std::fma(_cvtsh_ss(k[idx+j]),query[j],p[j%64]);
            for(int i=0;i<16;i++) p[i]=(p[i]+p[i+16])+(p[i+32]+p[i+48]);
            for(int step=8;step;step/=2)
                for(int j=0;j<step;j++) p[j]+=p[j+step];
            float score=p[0]*scale,shrink=1,add=1;
            if(score>local) {
                shrink=std::exp(local-score);
                local=score;
                for(auto &a:acc) a*=shrink;
            } else add=std::exp(score-local);
            for(int j=0;j<W;j++) acc[j]=std::fma(_cvtsh_ss(v[idx+j]),add,acc[j]);
            z=std::fma(z,shrink,add);
        }
        float next=std::max(peak,local),a=std::exp(peak-next),b=std::exp(local-next);
        for(int j=0;j<W;j++) out[j]=std::fma(out[j],a,acc[j]*b);
        total=total*a+z*b;
        peak=next;
    }
    for(int j=0;j<W;j++) out[j]*=1.f/total;
}

template<int W,int H>
static void check_attention() {
    std::mt19937 rng(895+W+H);
    constexpr int length=1029;
    vector<uint16_t> k(length*W),v(k.size());
    float query[H*W];
    auto random=[&] { return (int(rng()%2001)-1000)/512.f; };
    for(auto &x:query) x=random();
    for(auto &x:k) x=_cvtss_sh(random(),0);
    for(auto &x:v) x=_cvtss_sh(random(),0);
    // Force a rising maximum through the tile boundaries on one head,
    // with ties and alternating signs on adjacent heads.
    for(int j=0;j<W;j++) query[j]=0;
    query[0]=1.f;
    for(int t=0;t<length;t++) k[t*W]=_cvtss_sh(float(t/2),0);
    constexpr float guard=-5145.75f;
    const float scale=1.f/std::sqrt(float(W));
    for(int n:{1,2,17,63,64,65,128,255,256,257,511,512,513,1025})
        for(int workers:{1,3,5}) for(int self:{n-1,length-1}) {
            float expected[H*W], actual[H*W+2];
            std::fill_n(actual,H*W+2,guard);
            for(int h=0;h<H;h++)
                reference_attention<W>(expected+h*W,query+h*W,k.data(),v.data(),n-1,self,scale,workers);
            online_attention<W,H>(actual+1,query,k.data(),v.data(),n-1,self,scale,workers);
            require(actual[0]==guard && actual[H*W+1]==guard,"Attention exceeded output");
            if(std::memcmp(expected,actual+1,sizeof expected)) {
                std::fprintf(stderr,"Attention mismatch W=%d H=%d n=%d self=%d workers=%d\\n",W,H,n,self,workers);
                std::exit(1);
            }
        }
}

// Check the multi-token attention order without transposing keys or sharing
// values between rows. Use the same exponential and sum within 16 lanes.
template<int W>
static void check_prompt_attention() {
    constexpr int stride=W+11,query_stride=W+23,positions=512+max_batch;
    std::mt19937 rng(20115+W);
    const float scale=1.f/std::sqrt(float(W));
    auto random=[&]{return (int(rng()%2001)-1000)/512.f;};
    vector<uint16_t> k(positions*W),v(k.size());
    vector<float> query(query_stride*max_batch);
    for(auto &x:k) x=_cvtss_sh(random(),0);
    for(auto &x:v) x=_cvtss_sh(random(),0);
    for(auto &x:query) x=random();
    // Ties and repeated changes of peak across tiles.
    std::fill_n(query.data(),W,0.f);
    query[0]=1.f;
    for(int t=0;t<positions;t++) k[t*W]=_cvtss_sh(float(t/2),0);
    for(int first:{0,15,31,62,63,64,127,512}) for(int n:{1,2,3,4,7,17,24,47,48}) {
        vector<float> actual(n*stride+2,315.5f),expected(actual);
        for(int i=0;i<n;i++) {
            float *y=expected.data()+1+i*stride;
            std::fill_n(y,W,0.f);
            float peak=-INFINITY,total=0;
            for(int start=0;start<=first+i;start+=64) {
                const int count=std::min(64,first+i+1-start);
                alignas(64) float p[64];
                std::fill_n(p,64,-INFINITY);
                for(int t=0;t<count;t++) {
                    float dot=0;
                    for(int j=0;j<W;j++)
                        dot=std::fma(_cvtsh_ss(k[(start+t)*W+j]),query[i*query_stride+j],dot);
                    p[t]=dot*scale;
                }
                float m=*std::max_element(p,p+count);
                if(m>peak) {
                    float shrink=std::exp(peak-m);
                    for(int j=0;j<W;j++) y[j]*=shrink;
                    total*=shrink;
                    peak=m;
                }
                double denom=0;
                for(int t=0;t<64;t+=16) {
                    auto z=exp_vector(_mm512_sub_ps(_mm512_load_ps(p+t),_mm512_set1_ps(peak)));
                    _mm512_store_ps(p+t,z);
                    denom+=_mm512_reduce_add_ps(z);
                }
                total+=denom;
                for(int t=0;t<count;t++) for(int j=0;j<W;j++)
                    y[j]=std::fma(_cvtsh_ss(v[(start+t)*W+j]),p[t],y[j]);
            }
            for(int j=0;j<W;j++) y[j]*=1.f/total;
        }
        prompt_attention<W>(actual.data()+1,stride,query.data(),query_stride,
                            k.data(),v.data(),first,n,scale);
        if(std::memcmp(actual.data(),expected.data(),actual.size()*sizeof(float))) {
            std::fprintf(stderr,"Prompt attention mismatch W=%d first=%d n=%d\n",W,first,n);
            std::exit(1);
        }
    }
}

static void bandwidth() {
    // One 1 GiB sequential streaming read per pass, no projection arithmetic.
    Mapping a; a.alloc(1ull<<30);
    auto p=(__m512i *)a.p;
    int n=a.size/64;
    #pragma omp parallel for schedule(static)
    for(int i=0;i<n;i++) p[i]=_mm512_set1_epi32(i);
    for(int threads=1;threads<=5;threads++) {
        double rates[7];
        for(double &v:rates) {
            double t=omp_get_wtime();
            unsigned sink=0;
            #pragma omp parallel num_threads(threads) reduction(^:sink)
            {
                auto s0=_mm512_setzero_si512(),s1=s0,s2=s0,s3=s0;
                #pragma omp for schedule(static)
                for(int i=0;i<n;i+=4){
                    s0=_mm512_xor_si512(s0,p[i]); s1=_mm512_xor_si512(s1,p[i+1]);
                    s2=_mm512_xor_si512(s2,p[i+2]); s3=_mm512_xor_si512(s3,p[i+3]);
                }
                sink^=_mm512_reduce_or_epi32(_mm512_xor_si512(_mm512_xor_si512(s0,s1),_mm512_xor_si512(s2,s3)));
            }
            asm volatile(""::"r"(sink):"memory");
            v=a.size*1.e-9/(omp_get_wtime()-t);
        }
        std::sort(rates,rates+7);
        printf("threads=%d median_GB_s=%.3f min=%.3f max=%.3f\n",threads,rates[3],rates[0],rates[6]);
    }
}
int main(int argc,char **) {
    omp_set_dynamic(0);
    omp_set_num_threads(4);
    if(argc==2){bandwidth();return 0;}
    qwen_head_test::run();
    check_prompt_attention<64>(); check_prompt_attention<128>();
    puts("144 causal prompt attention cases passed, including partial tiles and strides.");
    check_draft_packing();
    puts("AVX-512 Q4 draft packing matches the C packer byte for byte.");
    check_attention<64,1>(); check_attention<64,2>(); check_attention<64,3>(); check_attention<64,4>();
    check_attention<128,1>(); check_attention<128,2>(); check_attention<128,3>(); check_attention<128,4>();
    puts("672 attention cases passed, covering KV partitions, grouped heads and alternate leaves.");
    for(int threads:{1,2,4,5}){
        omp_set_num_threads(threads);
        for(int kind=0;kind<4;kind++){
            check(128,64,kind); check(320,896,kind); check(192,1536,kind);
        }
    }
    puts("3840 BF16 projection cases passed, covering 1-48 inputs, both reductions, raw and lossless packing.");
}
