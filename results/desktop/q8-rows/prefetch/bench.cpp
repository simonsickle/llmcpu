// Single-worker mapped-layout Q8_0 products. Each strip includes panel
// preparation, the eight-stream kernel, and scatter to ordinary row order.
#include "cpu.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <new>
#include <sched.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#include <vector>

// The assembler uses exactly the two pointers from src/desktop/rows.h.
struct llmcpu_row { const char *input; float *output; };
static_assert(sizeof(llmcpu_row)==16 && sizeof(float)==4);
extern "C" {
uint32_t llmcpu_prepare_rows512(int,void *,const llmcpu_row *,int,int);
using Kernel = void(int,float *,const void *,const void *,size_t);
Kernel llmcpu_rows8_1;
Kernel llmcpu_rows8_1_t0_8, llmcpu_rows8_1_t0_16;
Kernel llmcpu_rows8_1_t1_8, llmcpu_rows8_1_t1_16;
}

namespace {
using Byte = unsigned char;
using U64 = unsigned long long;
struct Arm { const char *name; Kernel *kernel; };
constexpr Arm arms[] = {
    {"x8",llmcpu_rows8_1},
    {"t0_8",llmcpu_rows8_1_t0_8}, {"t0_16",llmcpu_rows8_1_t0_16},
    {"t1_8",llmcpu_rows8_1_t1_8}, {"t1_16",llmcpu_rows8_1_t1_16},
};

void require(bool ok,const char *reason) {
    if (!ok) {
        std::fprintf(stderr,"FAIL %s\n",reason);
        std::exit(1);
    }
}

struct Buffer {
    Byte *base,*p;
    size_t bytes;
    const size_t page=size_t(sysconf(_SC_PAGESIZE));
    explicit Buffer(size_t n) {
        bytes=(2+(n+page-1)/page)*page;
        base=static_cast<Byte *>(mmap(nullptr,bytes,PROT_NONE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0));
        require(base!=MAP_FAILED && !mprotect(base+page,bytes-2*page,PROT_READ|PROT_WRITE),"guard pages");
        p=base+bytes-page-n;
        require(uintptr_t(p)%64==0,"shape alignment");
    }
    Buffer(const Buffer &)=delete;
    Buffer &operator=(const Buffer &)=delete;
    ~Buffer() { munmap(base,bytes); }
    void seal() { require(!mprotect(base+page,bytes-2*page,PROT_READ),"read-only inputs"); }
};

void generate(Byte *x, int blocks, Byte *w, size_t rows) {
    uint32_t rng=0x53c121b9;
    auto next=[&] {
        rng^=rng<<13;
        rng^=rng>>17;
        rng^=rng<<5;
        return rng;
    };
    // Normal finite positive half scales. Include a saturated code in
    // each block and avoid the exceptional -128 activation fallback.
    auto fill=[&](Byte *p,size_t count) {
        for (size_t i=0;i<count;++i,p+=34) {
            const uint16_t scale=uint16_t(0x1800+(next()&0x7ff));
            std::memcpy(p,&scale,2);
            p[2]=Byte(next()&1 ? 127 : -127);
            for (int j=3;j<34;++j) p[j]=Byte(int(next()%255)-127);
        }
    };
    fill(x,blocks);
    fill(w,rows*blocks);
}

float scale(const Byte *p) {
    uint16_t value;
    std::memcpy(&value,p,2);
    return _cvtsh_ss(value);
}

// Independent arithmetic for the eight FP32 chains of the pinned x86
// GGML Q8_0 dot. Do not use the panel, a VNNI kernel, or reassociation.
float oracle(int blocks,const Byte *w,const Byte *x) {
    float a[8]{};
    for (int i=0;i<blocks;++i,x+=34,w+=34) {
        const float d=scale(w)*scale(x);
        for (int j=0;j<8;++j) {
            int sum=0;
            for (int t=0;t<4;++t) {
                const int b=2+4*j+t;
                sum+=((w[b]^128)-128)*((x[b]^128)-128);
            }
            a[j]=std::fma(d,float(sum),a[j]);
        }
    }
    for (int j=0;j<4;++j) a[j]=a[j+4]+a[j];
    return (a[0]+a[2])+(a[1]+a[3]);
}

U64 digest(const void *data,size_t bytes) {
    U64 hash=14695981039346656037ull;
    const auto *p=static_cast<const Byte *>(data);
    for (size_t i=0;i<bytes;++i) hash=(hash^p[i])*1099511628211ull;
    return hash;
}

U64 now() {
    timespec t;
    require(!clock_gettime(CLOCK_MONOTONIC_RAW,&t),"clock");
    return U64(t.tv_sec)*1000000000+t.tv_nsec;
}

bool product(Kernel *kernel,int blocks,int rows,const Byte *w,const Byte *x,Byte *panel,float *out) {
    const llmcpu_row input{reinterpret_cast<const char *>(x),out};
    if (llmcpu_prepare_rows512(blocks,panel,&input,1,128)) return false;
    const size_t stride=34*blocks;
    const int length=rows/8;
    for (int i=0;i<length;++i) {
        // No following row remains inside a stream for the last call.
        alignas(64) float values[32];
        const auto fn=i+1<length ? kernel : llmcpu_rows8_1;
        fn(blocks,values,w+i*stride,panel,length*stride);
        for (int j=0;j<8;++j) out[i+j*length]=values[j];
    }
    return true;
}

void sweep(int width,int strip,bool hot,bool timing) {
    const int blocks=width/32;
    const size_t stride=34*blocks, bytes=strip*stride;
    const int work=int(((64u<<20)+bytes-1)/bytes);
    const int strips=hot ? 1 : work, passes=hot ? work : 1;
    const size_t rows=size_t(strips)*strip, scores=rows*passes;
    require((blocks==32 || blocks==64 || blocks==96) && strip>=16 && strip%8==0,"shape");
    require(rows*stride+scores*8+blocks*130<(240u<<20),"working set");
    // Repeated strips also receive separate outputs. Every score from
    // every repetition is checked outside the interval.
    Buffer weights(rows*stride), input(stride), panel(96*blocks), output(scores*4);
    auto *out=::new (output.p) float[scores];
    generate(input.p,blocks,weights.p,rows);
    weights.seal();
    input.seal();
    std::vector<float> ref(scores);
    for (size_t row=0;row<rows;++row) {
        ref[row]=oracle(blocks,weights.p+row*stride,input.p);
        require(std::isfinite(ref[row]),"nonfinite reference");
    }
    for (int pass=1;pass<passes;++pass)
        std::copy_n(ref.data(),rows,ref.data()+pass*rows);
    const U64 expected=digest(ref.data(),scores*4);

    auto interval=[&](const Arm &arm,int round,int slot) {
        std::memset(out,0xff,scores*4);
        bool ok=true;
        const U64 start=round<0 ? 0 : now();
        for (int pass=0;pass<passes;++pass)
            for (int i=0;i<strips;++i)
                ok&=product(arm.kernel,blocks,strip,weights.p+i*bytes,input.p,panel.p,out+pass*rows+i*strip);
        const U64 end=round<0 ? 0 : now();
        require(ok,"activation fallback");
        require(!std::memcmp(out,ref.data(),scores*4),"FP32 disagreement");
        const U64 hash=digest(out,scores*4);
        require(hash==expected,"output digest");
        if (round>=0) {
            require(end>start,"clock interval");
            std::printf("%d\t%d\t%d\t%d\t%d\t%d\t%s\t%llu\t%016llx\n",
                        width,strip,strips,passes,round,slot,arm.name,end-start,hash);
        }
    };
    for (const auto &arm : arms) interval(arm,-1,0);
    if (!timing) {
        std::printf("%d\t%d\t%d\t%d\t%016llx\n",width,strip,strips,passes,expected);
        return;
    }
    // Five rotations and their reverses balance positions and directed
    // neighbor pairs across ten Williams rounds.
    constexpr int order[]={0,1,4,2,3};
    for (int r=0;r<10;++r) for (int s=0;s<5;++s)
        interval(arms[(order[r<5 ? s : 4-s]+r)%5],r,s);
}
} // namespace

int main(int argc,char **argv) {
    const bool timing=argc==2 && !std::strcmp(argv[1],"--time");
    require(timing || (argc==2 && !std::strcmp(argv[1],"--check")),"use --check or --time");
    require(llmcpu::detect().evex(),"requires AVX-512 VNNI and OS state");
    cpu_set_t cpus;
    require(!sched_getaffinity(0,sizeof cpus,&cpus) && CPU_COUNT(&cpus)==1,"pin one logical CPU");
    for (int width : {1024,2048,3072}) sweep(width,128,false,timing);
    sweep(1024,3072,false,timing);
    sweep(3072,1024,false,timing);
    sweep(1024,151936,false,timing);
    for (int width : {1024,2048,3072}) sweep(width,128,true,timing);
    if (!timing) std::puts("PASS");
}
