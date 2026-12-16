// Four Q8_K activations on one contiguous Q4_K strip. Charge each arm
// for packing and stores. Verify all scores against unpacked single dots.
#include "cpu.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <sched.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#include <vector>

// Identical to the two-pointer ABI in src/desktop/rows.h.
struct llmcpu_row { const char *input; float *output; };
static_assert(sizeof(llmcpu_row)==16 && sizeof(float)==4);
extern "C" {
void llmcpu_q4raw_512(int,float *,const void *,const void *);
void llmcpu_q4rows_pack4(int,void *,const llmcpu_row *);
void llmcpu_q4rows_4(int,float *,const void *,const void *);
void llmcpu_q4quad_split(int,const llmcpu_row *,const void *,const void *,int);
void llmcpu_q4quad_word(int,const llmcpu_row *,const void *,const void *,int);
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
    // Preserve the first pair and all weights from the two-input study.
    auto pair=[&] {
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
    };
    pair();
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
    rng=0xf2ae0577;
    pair();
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

// Same one-row call and scatter as llmcpu_q4rows512 at count 4.
void single_rows(int blocks,const llmcpu_row *vectors,const void *weights,const void *panel,int rows) {
    const auto *w=static_cast<const Byte *>(weights);
    const size_t stride=size_t(blocks)*144;
    for (int i=0;i<rows;++i) {
        alignas(32) float values[8];
        llmcpu_q4rows_4(blocks,values,w+i*stride,panel);
        for (int j=0;j<4;++j) vectors[j].output[i]=values[j];
    }
}

struct Arm {
    const char *name;
    decltype(&llmcpu_q4quad_split) kernel;
};
constexpr Arm arms[]={
    {"x1",single_rows}, {"split",llmcpu_q4quad_split}, {"word",llmcpu_q4quad_word},
};

void product(const Arm &arm,int blocks,int rows,const Byte *w,const Byte *x,Byte *panel,
             float *out,size_t total) {
    llmcpu_row vectors[4];
    for (int j=0;j<4;++j) {
        vectors[j]={reinterpret_cast<const char *>(x+292*blocks*j),out+total*j};
    }
    llmcpu_q4rows_pack4(blocks,panel,vectors);
    arm.kernel(blocks,vectors,w,panel,rows);
}

void sweep(int k,int strip,bool hot,U64 first_pair,bool timing) {
    const int blocks=k/256;
    const size_t stride=144*blocks, group=strip*stride;
    const int work=int(((64u<<20)+group-1)/group);
    const int strips=hot ? 1 : work, passes=hot ? work : 1;
    const size_t rows=size_t(strips)*strip, total=rows*passes;
    const size_t bytes=4*total*sizeof(float);
    require(k%256==0 && rows*stride+2*bytes+blocks*(4*292+1216)<(128u<<20),"shape");
    Buffer weights(rows*stride),input(4*292*blocks),panel(1216*blocks),output(bytes);
    require(uintptr_t(panel.p)%64==0 && uintptr_t(weights.p)%64==0,"alignment");
    auto *out=::new (output.p) float[4*total];
    generate(input.p,blocks,weights.p,rows);
    input.seal();
    weights.seal();

    // Keep every repetition's outputs so even hot runs validate every score.
    std::vector<float> ref(4*total);
    for (int t=0;t<4;++t) {
        auto *base=ref.data()+t*total;
        for (size_t i=0;i<rows;++i) {
            llmcpu_q4raw_512(blocks,base+i,weights.p+i*stride,input.p+t*292*blocks);
            require(std::isfinite(base[i]),"nonfinite reference");
        }
        for (int pass=1;pass<passes;++pass) std::copy_n(base,rows,base+pass*rows);
    }
    require(digest(ref.data(),bytes/2)==first_pair,"changed first two inputs or reference");
    const U64 expected=digest(ref.data(),bytes);
    auto interval=[&](const Arm &arm,int round,int slot) {
        std::memset(out,0xff,bytes);
        const U64 start=round<0 ? 0 : now();
        for (int pass=0;pass<passes;++pass) for (int i=0;i<strips;++i) {
            product(arm,blocks,strip,weights.p+i*group,input.p,panel.p,
                    out+pass*rows+i*strip,total);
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
    // Repeat all six orders twice. Each arm occupies each slot four times.
    constexpr int order[][3]={{0,1,2},{0,2,1},{1,2,0},{1,0,2},{2,0,1},{2,1,0}};
    for (int r=0;r<12;++r)
        for (int slot=0;slot<3;++slot) interval(arms[order[r%6][slot]],r,slot);
}
} // namespace

int main(int argc,char **argv) {
    const bool timing=argc==2 && !std::strcmp(argv[1],"--time");
    require(timing || (argc==2 && !std::strcmp(argv[1],"--check")),"use --check or --time");
    require(llmcpu::detect().evex(),"requires AVX-512 VNNI and OS state");
    cpu_set_t cpus;
    require(!sched_getaffinity(0,sizeof cpus,&cpus) && CPU_COUNT(&cpus)==1,"pin one logical CPU");
    // Reference digests from results/desktop/avx512/q4-decode/two/streams/check.log.
    constexpr struct { int k,strip; bool hot; U64 first_pair; } cases[]={
        {1024,128,false,0x1ffa902f31ab4aa6ULL},
        {1536,128,false,0x38f8a6880e21d4b3ULL},
        {2560,128,false,0x5fc3b17e48b1e752ULL},
        {3072,128,false,0x7ad8ea97d386f29cULL},
        {8960,128,false,0x4b92d0f7f242bf55ULL},
        {9728,128,false,0x4435992e98c7f6f3ULL},
        {8960, 64,false,0x32d17664cccb6161ULL},
        {9728, 64,false,0x4435992e98c7f6f3ULL},
        {1024,128,true, 0x6d602a212e6e85aaULL},
        {1536,128,true, 0x5a9012985ab00153ULL},
        {2560,128,true, 0x1c0a46daa4f9236aULL},
        {3072,128,true, 0x2dc3fcbfb3a24d45ULL},
        {8960,128,true, 0x35621958b793a461ULL},
        {9728,128,true, 0xcfedf49dbeea68e5ULL},
    };
    for (const auto &c : cases) sweep(c.k,c.strip,c.hot,c.first_pair,timing);
    if (!timing) std::puts("PASS");
}
