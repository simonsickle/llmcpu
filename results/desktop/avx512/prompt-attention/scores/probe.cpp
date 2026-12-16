// Visible-mask score tiles. Compare the wide score product and both
// subsequent b13171 vector operations with the candidate and its replay.
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-cpu-impl.h"
#include "common.h"
#include "vec.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <sys/mman.h>
#include <unistd.h>

#if !defined(__AVX2__) || !defined(__FMA__) || defined(__AVX512F__) || defined(__FAST_MATH__)
#error This probe requires the AVX2/FMA baseline without fast math.
#endif
extern "C" {
bool llmcpu_avx512();
bool llmcpu_use_f32();
}
#include "fa512.inc"

static void require(bool ok,const char * what) {
    if (!ok) {
        std::fprintf(stderr,"Score probe failed at %s\n",what);
        std::exit(1);
    }
}

static uint32_t bits(const float * src) {
    uint32_t u;
    std::memcpy(&u,src,sizeof(u));
    return u;
}

static void put(float * dst,uint32_t u) {
    std::memcpy(dst,&u,sizeof(u));
}

// The real caller clears a full tile. Only rows*64 values participate in
// the wide product and the two subsequent operations. Clear just this
// extent during replay so the output guard starts at the first unused row.
__attribute__((noinline))
static void original(float * dst,const float * q,const float * k,int rows,float scale) {
    std::memset(dst,0,rows*64*sizeof(float));
    fa512::gemm<128,64>(dst,q,k,rows);
    ggml_vec_scale_f32(rows*64,dst,scale);
    alignas(64) static constexpr float zero[64]={};
    for (int i=0;i<rows;++i) {
        float * row=dst+64*i;
        ggml_vec_add_f32(64,row,row,zero);
    }
}

struct Guard {
    unsigned char * base;
    size_t page,span;
    explicit Guard(int count) {
        long size=sysconf(_SC_PAGESIZE);
        require(size>0,"page size");
        page=size;
        span=((count*sizeof(float)+page-1)/page)*page;
        base=static_cast<unsigned char *>(mmap(nullptr,span+2*page,PROT_NONE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0));
        require(base!=MAP_FAILED,"mapping");
    }
    float * start(int count,bool end,int offset) {
        require(mprotect(base+page,span,PROT_READ|PROT_WRITE)==0,"writable pages");
        std::memset(base+page,0xa5,span);
        return reinterpret_cast<float *>(base+page+(end ? span-count*sizeof(float) : 0))+(end ? -offset : offset);
    }
    void seal() {
        require(mprotect(base+page,span,PROT_READ)==0,"read-only pages");
    }
    bool intact(const float * dst,int count) const {
        const auto * p=reinterpret_cast<const unsigned char *>(dst);
        const auto unmodified=[](unsigned char x){return x==0xa5;};
        return std::all_of(static_cast<const unsigned char *>(base+page),p,unmodified) &&
               std::all_of(p+count*sizeof(float),static_cast<const unsigned char *>(base+page+span),unmodified);
    }
    ~Guard() { require(munmap(base,span+2*page)==0,"unmap"); }
};

enum Kind { dense, edges, special, overflow };

static float inputs(float * q,float * k,int n,Kind kind) {
    if (kind==dense) {
        uint32_t seed=0x55a73b21u+n;
        auto next=[&] {
            seed^=seed<<13; seed^=seed>>17; seed^=seed<<5;
            return seed;
        };
        for (int i=0;i<n*128;++i) put(q+i,(next()&0x807fffffu)|0x3f000000u);
        for (int i=0;i<128*64;++i) put(k+i,(next()&0x807fe000u)|0x3f000000u);
        return 0x1.6a09e6p-4f;
    }
    static constexpr uint32_t terms[]={0,0x80000000,1,0x80000001,0x007fffff,0x807fffff,
                                       0x00800000,0x80800000,0x3f800001,0xbf800001};
    static constexpr float keys[]={0.f,-0.f,1.f,-1.f,0.5f,-0.5f,0x1p-24f,65504.f};
    std::fill_n(q,n*128,0.f);
    std::fill_n(k,128*64,0.f);
    for (int i=0;i<n;++i) {
        // Exact cancellation followed by the varied final term.
        q[128*i]=1.f;
        q[128*i+1]=-1.f;
        put(q+128*i+127,terms[(n+i)%10]);
    }
    for (int j=0;j<64;++j) {
        k[j]=k[64+j]=keys[(n+j)%8];
        k[127*64+j]=keys[j%8];
    }
    if (kind==special) {
        static constexpr uint32_t bad[]={0x7f800000,0xff800000,0x7fc12345,0xffc45678,0x7f812345,0xffa45678};
        // Either one column of K, the last Q row, or both with distinct payloads.
        if (n%3!=0) put(k+127*64+(n-1),bad[(n/3)%6]);
        if (n%3!=1) put(q+128*n-1,bad[(n/3+2)%6]);
    }
    if (kind==overflow) {
        put(q+128*n-1,n%2 ? 0xff7fffffu : 0x7f7fffffu);
        std::fill_n(k+127*64,64,1.f);
        return 2.f;
    }
    static constexpr float scale[]={0.5f,0x1.000002p+0f,0x1p-126f,1.f};
    return scale[n%4];
}

static void compare(int n,Kind kind,unsigned mode,Guard & qbuf,Guard & kbuf,Guard & out) {
    // Exact start/end placement plus every FP32 offset in a cache line.
    const bool end=kind==edges || kind==overflow;
    const int shift=kind==dense || kind==edges ? 0 : n%16;
    float * q=qbuf.start(128*n,end,shift);
    float * k=kbuf.start(128*64,end,shift);
    float * dst=out.start(64*n,end,shift);
    const float scale=inputs(q,k,n,kind);
    qbuf.seal();
    kbuf.seal();
    alignas(64) float expected[4096];
    const unsigned saved=_mm_getcsr();
    _mm_setcsr(mode);
    original(expected,q,k,n,scale);
    const unsigned want=_mm_getcsr();
    _mm_setcsr(mode);
    const bool accepted=fa512::scores(dst,q,k,n,scale);
    const unsigned attempt=_mm_getcsr();
    if (!accepted) original(dst,q,k,n,scale);
    const unsigned actual=_mm_getcsr();
    _mm_setcsr(saved);

    bool finite=true;
    for (int i=0;i<n*64;++i) finite&=(bits(expected+i)&0x7fffffffu)<0x7f800000u;
    require(kind!=special || !finite,"nonfinite fixture");
    require((kind!=dense && kind!=edges) || finite,"finite fixture");
    if (accepted!=finite || (!accepted && attempt!=mode) || actual!=want || !out.intact(dst,n*64) ||
        std::memcmp(expected,dst,n*64*sizeof(float))) {
        std::fprintf(stderr,"rows=%d case=%d mode=%04x finite=%d accepted=%d reference=%04x attempt=%04x final=%04x\n",
                     n,int(kind),mode,int(finite),int(accepted),want,attempt,actual);
        for (int i=0;i<n*64;++i) if (bits(expected+i)!=bits(dst+i)) {
            std::fprintf(stderr,"index=%d expected=%08x actual=%08x\n",i,bits(expected+i),bits(dst+i));
            break;
        }
        require(false,"selection, MXCSR, guard or output bits");
    }
}

int main(int argc,char ** argv) {
    if (argc==2 && !std::strcmp(argv[1],"--disabled")) {
        require(!fa512::scores_enabled(),"disabled selector");
        std::puts("PASS disabled selector");
        return 0;
    }
    ggml_cpu_init();
    require(argc==1 && llmcpu_avx512() && llmcpu_use_f32() && fa512::scores_enabled(),"controls");
    alignas(64) static float q[65*128]={},k[128*64]={},dst[65*64]={};
    // Initialize first-use traces outside MXCSR observations.
    original(dst,q,k,1,1.f);
    require(fa512::scores(dst,q,k,1,1.f),"first score");
    for (int n : {0,65}) require(!fa512::scores(dst,q,k,n,1.f),"invalid row count");
    for (unsigned bit=0x80;bit<=0x1000;bit<<=1) {
        const auto saved=_mm_getcsr();
        _mm_setcsr(0x1f80u^bit);
        const bool ok=fa512::scores(dst,q,k,1,1.f);
        const auto final=_mm_getcsr();
        _mm_setcsr(saved);
        require(!ok && final==(0x1f80u^bit),"unmasked exception");
    }
    Guard qbuf(64*128+15),kbuf(128*64+15),out(64*64+15);
    for (unsigned rounding : {_MM_ROUND_NEAREST,_MM_ROUND_DOWN,_MM_ROUND_UP,_MM_ROUND_TOWARD_ZERO})
        for (unsigned flush : {0u,0x40u,0x8000u,0x8040u})
            for (int n=1;n<=64;++n)
                for (Kind kind : {dense,edges,special,overflow})
                    compare(n,kind,0x1f80u|rounding|flush|(n%2 ? 0x24u : 0u),qbuf,kbuf,out);
    std::puts("PASS 4096 guarded tiles, 8519680 FP32 scores, 1 through 64 rows, 16 pointer offsets");
    std::puts("PASS 2048 finite tiles, 1024 nonfinite replays and 1024 overflow cases");
    std::puts("PASS MXCSR, four rounding modes, all FTZ/DAZ modes and six unmasked exception guards");
}
