// GNU --wrap isolates the tile selector in the build that ran the model.
// Compare with its existing 8x16 path, including private late retries.
#include "cpu.hpp"
#include "repack.h"
#include "tiled/tiled-kernel.h"
#include "ggml-cpu.h"
#include "ggml-cpu-impl.h"
#include "rows.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <random>
#include <sys/mman.h>
#include <unistd.h>
#include <xmmintrin.h>

extern "C" {
int __real_llmcpu_f4x8(int,void *,const char * const *,size_t);
void __real_llmcpu_f4w16(int,void *,const void *);
void __real_llmcpu_f4w_fma_512(int,float *,const void *,const void *,int);
void __real_llmcpu_f4w_tile_512(int,float *,const void *,const void *,int);
}

static void need(bool ok, const char * why, int a=0, int b=0) {
    if (ok) return;
    std::fprintf(stderr,"Failure %s (%d, %d)\n",why,a,b);
    std::exit(2);
}

struct Counts {
    int packs, weights, overflows, fma, separate;
};
static Counts calls;
extern "C" int __wrap_llmcpu_f4x8(int groups,void * out,const char * const * inputs,size_t offset) {
    ++calls.packs;
    need(groups>=1 && groups<=32 && offset%sizeof(block_q8_K)==0,"input range");
    int status=__real_llmcpu_f4x8(groups,out,inputs,offset);
    calls.overflows+=status;
    return status;
}
extern "C" void __wrap_llmcpu_f4w16(int stride,void * out,const void * w) {
    ++calls.weights;
    need(stride>=144 && stride%144==0,"weight stride");
    __real_llmcpu_f4w16(stride,out,w);
}
extern "C" void __wrap_llmcpu_f4w_fma_512(int g,float * y,const void * w,const void * x,int pitch) {
    ++calls.fma;
    __real_llmcpu_f4w_fma_512(g,y,w,x,pitch);
}
extern "C" void __wrap_llmcpu_f4w_tile_512(int g,float * y,const void * w,const void * x,int pitch) {
    ++calls.separate;
    __real_llmcpu_f4w_tile_512(g,y,w,x,pitch);
}

// End each view immediately before an inaccessible page.
template<class T>
struct Guard {
    char * base;
    size_t size;
    T * p;
    explicit Guard(size_t n) {
        const size_t page=size_t(sysconf(_SC_PAGESIZE)), bytes=n*sizeof(T);
        size=((bytes+page-1)/page+1)*page;
        base=static_cast<char *>(mmap(nullptr,size,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0));
        need(base!=MAP_FAILED && mprotect(base+size-page,page,PROT_NONE)==0,"guard pages");
        p=::new (base+size-page-bytes) T[n];
    }
    Guard(const Guard&)=delete;
    Guard& operator=(const Guard&)=delete;
    ~Guard() { munmap(base,size); }
};

struct Shape { int m, n, k; bool eligible; };
static bool enabled, fused;
static std::mt19937 rng(141);
static int runs;

static void compare(Shape shape,int overflow,unsigned rounding,bool converted) {
    const auto [m,n,k,eligible]=shape;
    const int pitch=m+5;
    const int count=n*pitch;
    Guard<block_q4_K> weights(m*k);
    Guard<block_q8_K> inputs(n*k);
    Guard<float> ref(count), out(count);
    Guard<unsigned char> scratch(TILED_WS_SLOT);
    for (int i=0;i<m*k;++i) {
        auto & w=weights.p[i];
        const uint16_t d[]={uint16_t(i%9 ? (rng()%0x3200 | (rng()&0x8000)) : 0x8000),
                            uint16_t(i%7 ? (rng()%0x3000 | (rng()&0x8000)) : 0)};
        std::memcpy(&w,d,sizeof d);
        for (auto & v:w.scales) v=uint8_t(rng());
        for (auto & v:w.qs) v=uint8_t(rng());
    }
    for (int i=0;i<n*k;++i) {
        auto & x=inputs.p[i];
        x.d=float(int(rng()%4097)-2048)/2048.f;
        for (auto & q:x.qs) q=int8_t(i<k ? -128 : rng());
        for (int t=0;t<16;t+=2) {
            x.bsums[t]=int16_t((rng()&1) ? 32000 : -32000);
            x.bsums[t+1]=int16_t(rng()%1536-768);
        }
    }
    if (overflow) {
        // The last two sums of the very last token force a retry.
        auto & x=inputs.p[n*k-1];
        x.bsums[14]=x.bsums[15]=overflow>0 ? INT16_MAX : INT16_MIN;
    }
    auto * ctx=ggml_init({ggml_tensor_overhead()*3,nullptr,true});
    need(ctx!=nullptr,"context");
    auto * w=ggml_new_tensor_2d(ctx,GGML_TYPE_Q4_K,k*256,m);
    auto * x=ggml_new_tensor_2d(ctx,converted ? GGML_TYPE_F32 : GGML_TYPE_Q8_K,k*256,n);
    auto * y=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,m,n);
    w->data=weights.p;
    float dummy=0;
    x->data=converted ? static_cast<void *>(&dummy) : static_cast<void *>(inputs.p);
    y->src[0]=w;
    y->src[1]=x;
    y->nb[1]=4*pitch;
    ggml_compute_params p{};
    p.nth=1;
    if (converted) {
        p.wdata=inputs.p;
        p.wsize=n*k*sizeof(block_q8_K);
    }
    const unsigned saved=_mm_getcsr();
    _mm_setcsr(0x1f80u|rounding);
    auto execute=[&](float * dst,bool regular,size_t cap) {
        calls={};
        std::fill_n(dst,count,-473.f);
        y->data=dst+2;
        p.use_ref=regular;
        need(llmcpu_fold4_product(&p,y,scratch.p,cap,256,256,0),"dense execution",m,n);
    };
    execute(ref.p,true,TILED_WS_SLOT);
    need(!calls.packs && !calls.weights,"reference control");
    // The original workspace fits this smaller allocation. W16 must decline it.
    execute(out.p,false,340*1000);
    need(!calls.packs && !calls.weights && std::memcmp(ref.p,out.p,sizeof(float)*count)==0,
         "smaller capacity",m,n);
    execute(out.p,false,TILED_WS_SLOT);
    const bool used=eligible && enabled;
    const int panels=used ? (k-int(overflow!=0))*(m/16) : 0;
    need(calls.packs==(used ? k : 0),"pack dispatch",calls.packs,k);
    need(calls.overflows==int(used && overflow!=0),"overflow detection",m,n);
    need(calls.weights==panels && calls.fma==(fused ? panels : 0) &&
         calls.separate==(fused ? 0 : panels),"typed tile dispatch",calls.weights,panels);
    need(std::memcmp(ref.p,out.p,sizeof(float)*count)==0,"bitwise comparison",m,n);
    need(out.p[0]==-473.f && out.p[count-1]==-473.f,"sentinels");
    y->data=out.p+2;
    w->extra=&dummy;
    need(!llmcpu_fold4_product(&p,y,scratch.p,TILED_WS_SLOT,256,256,0),"extra layout");
    w->extra=nullptr;
    _mm_setcsr(saved);
    ggml_free(ctx);
    ++runs;
}

int main(int argc,char **argv) {
    need(argc==3,"arguments");
    enabled=std::atoi(argv[1])!=0;
    fused=std::atoi(argv[2])!=0;
    ggml_cpu_init();
    for (unsigned mode : {0u,0x2000u,0x4000u,0x6000u}) {
        for (Shape s : {Shape{16,8,1,true},{24,16,3,false},{32,9,10,true},
                        {32,16,11,false},{32,17,11,true},{32,24,35,true},
                        {32,25,35,false},{32,32,38,false},{32,40,38,true},
                        {32,41,38,false},{32,8,39,false},{32,56,38,false},
                        {32,127,6,true},{32,128,10,true},{32,255,10,true},
                        {48,256,6,true}}) {
            for (bool converted : {false,true}) compare(s,0,mode,converted);
        }
        for (int kind : {-1,1}) compare({32,33,10,true},kind,mode,false);
    }
    need(runs==136,"case count",runs);
    std::puts("PASS 136 guarded tiles and capacity checks");
}
