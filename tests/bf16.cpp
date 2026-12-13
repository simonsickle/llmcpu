#include "weights.hpp"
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
    for(int threads:{1,2,4,5}){
        omp_set_num_threads(threads);
        for(int kind=0;kind<4;kind++){
            check(128,64,kind); check(320,896,kind); check(192,1536,kind);
        }
    }
    puts("3840 BF16 projection cases passed, covering 1-48 inputs, both reductions, raw and lossless packing.");
}
