// Compare the candidate on the actual b13171 rows, including the fallback.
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

extern "C" {
bool llmcpu_avx512();
bool llmcpu_use_f32();
}
#include "fa512.inc"

static void require(bool ok, const char * operation) {
    if (!ok) {
        std::fprintf(stderr,"Maximum probe failed at %s\n",operation);
        std::exit(1);
    }
}

static void write_bits(float * addr, uint32_t bits) {
    std::memcpy(addr,&bits,sizeof(bits));
}

static uint32_t read_bits(const float * addr) {
    uint32_t bits;
    std::memcpy(&bits,addr,sizeof(bits));
    return bits;
}

// This oracle uses magnitude bits alone. Its classification has no
// dependency on the processor's current treatment of denormal inputs.
static uint64_t ordinary(const float * src, int n) {
    uint64_t bits=0;
    for (int i=0; i<n; ++i) {
        bool valid=true;
        for (int j=0; j<64; ++j) {
            uint32_t mag=read_bits(src+i*64+j)&0x7fffffffu;
            if (mag<0x00800000u || mag>0x7f800000u) valid=false;
        }
        if (valid) bits|=uint64_t(1)<<i;
    }
    return bits;
}

__attribute__((noinline))
static void original(float * dst, const float * src) {
    ggml_vec_max_f32(64,dst,src);
}

static uint64_t check(float * dst, const float * src, int n, unsigned mode) {
    constexpr uint32_t canary=0x42abcd01;
    float expected[64];
    for (int i=0; i<n; ++i) write_bits(dst+i,canary);
    const uint64_t wanted=ordinary(src,n);

    const auto saved=_mm_getcsr();
    _mm_setcsr(mode);
    for (int i=0; i<n; ++i) original(expected+i,src+i*64);
    const auto reference_flags=_mm_getcsr();
    _mm_setcsr(mode);
    const uint64_t valid=fa512::max_rows(dst,src,n);
    const auto integer_flags=_mm_getcsr();
    require(valid==wanted,"valid row bitmap");
    require(integer_flags==mode,"integer path changed MXCSR");
    for (int i=0; i<n; ++i) {
        if (valid & (uint64_t(1)<<i)) continue;
        require(read_bits(dst+i)==canary,"write to exceptional row");
        original(dst+i,src+i*64);
    }
    const auto candidate_flags=_mm_getcsr();
    _mm_setcsr(saved);
    require(!std::memcmp(dst,expected,n*sizeof(float)),"maximum bits");
    require(reference_flags==candidate_flags,"fallback changed MXCSR");
    return valid;
}

static void encodings(unsigned mode) {
    // One row per possible location of the varied word, shifted inputs
    // and outputs, and an ordered chain cut short by each interior NaN.
    alignas(64) float scores[4097], result[65];
    float * input=scores+1;
    for (uint32_t sign : {0u,0x80000000u}) {
        for (unsigned exponent=0; exponent<256; ++exponent) {
            for (uint32_t fraction : {0u,1u,0x400001u,0x7fffffu}) {
                const uint32_t bits=sign|(exponent<<23)|fraction;
                std::fill_n(input,4096,-INFINITY);
                for (int i=0; i<64; ++i) {
                    float * row=input+64*i;
                    if (exponent==255 && fraction && i>0) row[i-1]=99.f;
                    write_bits(row+i,bits);
                }
                check(result+1,input,64,mode);
            }
        }
    }
}

struct Guard {
    char * base;
    size_t page, span;
    explicit Guard(int count) {
        const auto size=sysconf(_SC_PAGESIZE);
        require(size>0,"page size");
        page=size;
        span=((count*sizeof(float)+page-1)/page)*page;
        base=static_cast<char *>(mmap(nullptr,span+2*page,PROT_NONE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0));
        require(base!=MAP_FAILED,"mapping");
    }
    float * access(int count, bool last, int flags) {
        require(mprotect(base+page,span,flags)==0,"page protection");
        return reinterpret_cast<float *>(base+page+(last?span-count*sizeof(float):0));
    }
    ~Guard() {
        require(munmap(base,span+2*page)==0,"release");
    }
};

static uint32_t next_word() {
    static uint32_t seed=0x71cc7f10u;
    seed^=seed<<13;
    seed^=seed>>17;
    seed^=seed<<5;
    return seed;
}

static void boundaries(unsigned mode, Guard & input, Guard & output) {
    for (bool last : {false,true}) {
        for (int n=1; n<=64; ++n) {
            float * scores=input.access(64*n,last,PROT_READ|PROT_WRITE);
            float * result=output.access(n,last,PROT_READ|PROT_WRITE);
            for (int i=0; i<n; ++i) {
                float * row=scores+i*64;
                for (int j=0; j<64; ++j) {
                    // Random signs, significands and normal exponents.
                    auto bits=next_word();
                    if (((bits>>23)&255)%255==0) bits=0xff800000;
                    write_bits(row+j,bits);
                }
                if (i%8==0) std::fill_n(row,64,-1.f);
                switch (i%8) {
                    case 0: row[0]=0.f; row[63]=-0.f; break;
                    case 1: write_bits(row+31,0x7fcab123); row[63]=1.f; break;
                    case 2: write_bits(row+63,0xffaab456); break;
                    case 3: row[63]=row[42]=INFINITY; break;
                    case 4: std::fill_n(row,64,-INFINITY); break;
                    case 5: write_bits(row+18,1); write_bits(row+25,0x80000001); break;
                    case 6: std::fill_n(row,64,-3.f); row[5]=-0.f; row[9]=0.f; break;
                    default: break;
                }
            }
            input.access(n*64,last,PROT_READ);
            check(result,scores,n,mode);
        }
    }
}

int main() {
    ggml_cpu_init();
    require(llmcpu_avx512() && llmcpu_use_f32() && fa512::max_requested(),"hardware and controls");
    float row[64], result;
    std::fill_n(row,64,1.f);
    require(fa512::max_rows(&result,row,1)==1 && result==1.f,"initial trace");

    Guard input(4096), output(64);
    for (unsigned rounding : {_MM_ROUND_NEAREST,_MM_ROUND_DOWN,_MM_ROUND_UP,_MM_ROUND_TOWARD_ZERO}) {
        for (unsigned flush : {0u,0x0040u,0x8000u,0x8040u}) {
            const unsigned mode=0x1f80u|rounding|flush;
            encodings(mode);
            // Preserve pre-existing precision and divide-by-zero flags.
            boundaries(mode|0x24u,input,output);
        }
    }
    std::puts("PASS 2097152 rows, 64 columns, both signs, all exponents, four significands");
    std::puts("PASS 2048 guarded tiles, 66560 mixed rows, original results and MXCSR");
    std::puts("PASS four rounding modes and four DAZ/FTZ combinations");
}
