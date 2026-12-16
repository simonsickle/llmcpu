// Two Q8_K activations and contiguous mapped Q4_K rows. Include
// preparation and all stores. Compare each score to an independent
// raw single-input product, without using any panels for the oracle.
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
void llmcpu_q4raw_512(int,float *,const void *,const void *);
void llmcpu_q4rows_pack2(int,void *,const llmcpu_row *);
void llmcpu_q4rows_2(int,float *,const void *,const void *);
void llmcpu_q4dual_512(int,float *,const void *,const void *,int,float *);
void llmcpu_q4dual_split(int,float *,const void *,const void *,int,float *);
void llmcpu_q4dual_t0_2(int,float *,const void *,const void *,int,float *);
void llmcpu_q4dual_t1_4(int,float *,const void *,const void *,int,float *);
void llmcpu_q4dual_t1_6(int,float *,const void *,const void *,int,float *);
}

namespace {
using Byte = unsigned char;
using U64 = unsigned long long;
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
    // Original Q8_K layout with sixteen sums computed from its actual codes.
    for (int i=0;i<2*blocks;++i,x+=292) {
        const float d=float(256+(next()&255))*(i%2 ? -1.f : 1.f)/32768.f;
        std::memcpy(x,&d,4);
        for (int j=0;j<16;++j) {
            int16_t sum=0;
            for (int l=0;l<16;++l) {
                const int value=j==0 && l==0 ? -128 : int(next()&255)-128;
                x[4+16*j+l]=Byte(value);
                sum+=value;
            }
            std::memcpy(x+260+2*j,&sum,2);
        }
    }
    // Positive, finite FP16 scales. The remaining bytes hold compressed
    // six-bit coefficients and unsigned nibble codes in ordinary order.
    for (size_t b=0;b<rows*blocks;++b,w+=144) {
        const uint16_t d=uint16_t(0x1000+(next()&4095));
        const uint16_t minimum=uint16_t(0x1400+(next()&4095));
        std::memcpy(w,&d,2);
        std::memcpy(w+2,&minimum,2);
        for (int j=4;j<144;j+=4) {
            const uint32_t value=next();
            std::memcpy(w+j,&value,4);
        }
    }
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

struct Arm {
    const char *name;
    decltype(&llmcpu_q4dual_512) kernel;
};
constexpr Arm arms[]={
    {"x1",nullptr}, {"dual",llmcpu_q4dual_512}, {"split",llmcpu_q4dual_split},
    {"t0_2",llmcpu_q4dual_t0_2}, {"t1_4",llmcpu_q4dual_t1_4}, {"t1_6",llmcpu_q4dual_t1_6},
};

void product(const Arm &arm,int blocks,int rows,const Byte *w,const Byte *x,Byte *panel,float *a,float *b) {
    const llmcpu_row v[]={{reinterpret_cast<const char *>(x),a},
                          {reinterpret_cast<const char *>(x+292*blocks),b}};
    llmcpu_q4rows_pack2(blocks,panel,v);
    if (arm.kernel) {
        arm.kernel(blocks,a,w,panel,rows,b);
    } else {
        // Same temporary result and scatter as llmcpu_q4rows512 for two inputs.
        const size_t stride=size_t(blocks)*144;
        for (int i=0;i<rows;++i) {
            alignas(32) float values[8];
            llmcpu_q4rows_2(blocks,values,w+i*stride,panel);
            a[i]=values[0];
            b[i]=values[1];
        }
    }
}

void sweep(int k,int strip,bool hot,bool timing) {
    const int blocks=k/256;
    const size_t stride=144*blocks, group=strip*stride;
    const int work=int(((64u<<20)+group-1)/group);
    const int strips=hot ? 1 : work, passes=hot ? work : 1;
    const size_t rows=size_t(strips)*strip, total=rows*passes;
    require(k%256==0 && rows*stride+16*total+blocks*1288<(128u<<20),"shape");
    Buffer weights(rows*stride),input(2*292*blocks),panel(704*blocks),output(total*2*sizeof(float));
    require(uintptr_t(panel.p)%64==0 && uintptr_t(weights.p)%64==0,"alignment");
    auto *out=::new (output.p) float[2*total];
    generate(input.p,blocks,weights.p,rows);
    input.seal();
    weights.seal();

    // Keep every repetition's outputs so even hot runs validate every score.
    std::vector<float> ref(2*total);
    for (int t=0;t<2;++t) {
        auto *base=ref.data()+t*total;
        for (size_t i=0;i<rows;++i) {
            llmcpu_q4raw_512(blocks,base+i,weights.p+i*stride,input.p+t*292*blocks);
            require(std::isfinite(base[i]),"nonfinite reference");
        }
        for (int pass=1;pass<passes;++pass) std::copy_n(base,rows,base+pass*rows);
    }
    const size_t bytes=ref.size()*sizeof(float);
    const U64 expected=digest(ref.data(),bytes);
    auto interval=[&](const Arm &arm,int round,int slot) {
        std::memset(out,0xff,bytes);
        const U64 start=round<0 ? 0 : now();
        for (int pass=0;pass<passes;++pass) for (int i=0;i<strips;++i) {
            float *a=out+pass*rows+i*strip;
            product(arm,blocks,strip,weights.p+i*group,input.p,panel.p,a,a+total);
        }
        const U64 end=round<0 ? 0 : now();
        require(!std::memcmp(out,ref.data(),bytes),"FP32 disagreement");
        const U64 hash=digest(out,bytes);
        require(hash==expected,"output digest");
        if (round>=0) {
            require(end>start,"clock interval");
            std::printf("%d\t%d\t%d\t%d\t%d\t%d\t%s\t%llu\t%016llx\n",
                        k,strip,strips,passes,round,slot,arm.name,end-start,hash);
        }
    };
    for (const Arm &arm : arms) interval(arm,-1,0);
    if (!timing) {
        std::printf("%d\t%d\t%d\t%d\t%016llx\n",k,strip,strips,passes,expected);
        return;
    }
    // Williams design, then the same six sequences in reverse. Each arm
    // occupies each position twice and follows each other arm twice.
    constexpr int order[]={0,1,5,2,4,3};
    for (int r=0;r<12;++r) for (int slot=0;slot<6;++slot) {
        const int index=(order[r<6 ? slot : 5-slot]+r)%6;
        interval(arms[index],r,slot);
    }
}
} // namespace

int main(int argc,char **argv) {
    const bool timing=argc==2 && !std::strcmp(argv[1],"--time");
    require(timing || (argc==2 && !std::strcmp(argv[1],"--check")),"use --check or --time");
    require(llmcpu::detect().evex(),"requires AVX-512 VNNI and OS state");
    cpu_set_t cpus;
    require(!sched_getaffinity(0,sizeof cpus,&cpus) && CPU_COUNT(&cpus)==1,"pin one logical CPU");
    constexpr int widths[]={1024,1536,2560,3072,8960,9728};
    for (int width : widths) sweep(width,128,false,timing);
    for (int width : {8960,9728}) sweep(width,64,false,timing);
    for (int width : widths) sweep(width,128,true,timing);
    if (!timing) std::puts("PASS");
}
