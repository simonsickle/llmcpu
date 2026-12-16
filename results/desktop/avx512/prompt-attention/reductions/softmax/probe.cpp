// Compare the private 64-column implementation with the original ggml
// function in the linked CPU archive, including every denominator bit.
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-cpu-impl.h"
#include "common.h"
#include "vec.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>

#if !defined(__AVX2__) || !defined(__FMA__) || defined(__AVX512F__) || defined(__FAST_MATH__)
#error This probe needs an AVX2/FMA baseline without fast math.
#endif

extern "C" {
bool llmcpu_avx512();
bool llmcpu_use_f32();
}
#include "fa512.inc"
static_assert(sizeof(ggml_float)==8);

static uint32_t seed=0x8333b4c7;
static unsigned comparisons;

static uint32_t random_bits() {
    seed^=seed<<13;
    seed^=seed>>17;
    seed^=seed<<5;
    return seed;
}

static void require(bool ok, const char * why) {
    if (!ok) {
        std::fprintf(stderr,"FAIL %s\n",why);
        std::exit(1);
    }
}

static void compare(const float * src, float maximum, unsigned env) {
    alignas(64) float a[96], b[96];
    const int start=1+int(comparisons%16);
    std::memset(a,0x7a,sizeof(a));
    std::memcpy(a+start,src,64*sizeof(float));
    std::memcpy(b,a,sizeof(a));
    _mm_setcsr(env);
    const auto sum_a=ggml_vec_soft_max_f32(64,a+start,a+start,maximum);
    const unsigned state_a=_mm_getcsr();
    _mm_setcsr(env);
    const auto sum_b=fa512::softmax(b+start,maximum);
    const unsigned state_b=_mm_getcsr();
    if (std::memcmp(a,b,sizeof(a)) || std::memcmp(&sum_a,&sum_b,sizeof(ggml_float)) || state_a!=state_b) {
        std::fprintf(stderr,"FAIL row %u MXCSR %04x => %04x / %04x, max %a, sums %a / %a\n",
                     comparisons,env,state_a,state_b,maximum,sum_a,sum_b);
        for (int i=0; i<64; ++i)
            if (std::memcmp(a+start+i,b+start+i,sizeof(float)))
                std::fprintf(stderr,"lane %d x %a outputs %a / %a\n",i,src[i],a[start+i],b[start+i]);
        std::exit(1);
    }
    ++comparisons;
}

static void accuracy() {
    const auto old=_mm_getcsr();
    alignas(64) float row[64];
    // The middle value and either immediate neighbor of 86, in both
    // directions, plus both sides of the AVX2 exponential's slow branch.
    const uint32_t cases[]={
        0x00000000u,0x80000000u,0x00000001u,0x80000001u,0x007fffffu,0x807fffffu,0x00800000u,0x80800000u,
        0x42abffffu,0x42ac0000u,0x42ac0001u,0xc2abffffu,0xc2ac0000u,0xc2ac0001u,0x42ae0000u,0xc2ae0000u,
        0x42b00000u,0xc2b00000u,0x42d00000u,0xc2d00000u,0x43060000u,0xc3060000u,0x7f7fffffu,0xff7fffffu,
        0x7f800000u,0xff800000u,0x7fc12345u,0xffc54321u,0x7f800002u,0xff800003u,0x3f800000u,0xbf800000u
    };
    for (unsigned rounding : {0u,0x2000u,0x4000u,0x6000u}) {
        for (unsigned flush : {0u,0x40u,0x8000u,0x8040u}) {
            const unsigned env=0x1f80u|rounding|flush;
            _mm_setcsr(env);
            for (int i=0;i<64;++i) row[i]=-float((i*723)%197)/32;
            for (unsigned bits=0;bits<65536;++bits) {
                const auto pos=bits%64;
                const float old_value=row[pos];
                row[pos]=_cvtsh_ss(static_cast<unsigned short>(bits));
                compare(row,0.f,env);
                row[pos]=old_value;
            }
            for (const auto bits : cases) {
                float maximum;
                std::memcpy(&maximum,&bits,sizeof(bits));
                compare(row,maximum,env);
                for (int i=0;i<64;++i) {
                    const float saved=row[i];
                    std::memcpy(row+i,&bits,sizeof(bits));
                    compare(row,0.f,env);
                    row[i]=saved;
                }
            }
            for (int limit=0; limit<=64; ++limit) {
                for (int i=0;i<64;++i) row[i]=i<limit ? -float(i)/8 : -INFINITY;
                compare(row,0.f,env);
            }
            for (int sample=0;sample<4096;++sample) {
                const float maximum=float(int(random_bits()%65536)-32768)/512;
                const unsigned scale=sample%2 ? 8192 : 1024;
                for (float & value : row) value=maximum-float(random_bits()%65536)/scale;
                row[sample%64]=maximum;
                compare(row,maximum,env);
            }
        }
    }
    _mm_setcsr(old);
    require(comparisons==16*(65536+32*65+65+4096),"comparison count");
    std::printf("PASS %u rows, %u FP32 values, %u FP64 sums, matching MXCSR\n",
                comparisons,64*comparisons,comparisons);
    std::puts("PASS all FP16 encodings, 32 edge cases, 65 causal masks and 4096 finite rows per mode");
    std::puts("PASS four rounding modes with all four FTZ/DAZ combinations and 16 pointer offsets");
}

// An optional CPU microbenchmark. Four workloads vary how frequently
// a group of 64 rows ends in a triangular mask.
namespace timing {
constexpr int rows=4096, repeats=16;
alignas(64) static float input[rows][64], work[2][rows][64];
alignas(64) static ggml_float sums[2][rows];

template<bool wide> static int64_t sample() {
    using Clock=std::chrono::steady_clock;
    std::memcpy(work[wide],input,sizeof(input));
    const auto start=Clock::now();
    for (int r=0;r<rows;++r) {
        float * row=work[wide][r];
        sums[wide][r]=wide ? fa512::softmax(row,0.f) : ggml_vec_soft_max_f32(64,row,row,0.f);
    }
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
}

static void run() {
    std::printf("tail_period,round,first,rows,avx2_ns,avx512_ns\n");
    for (int period : {0,1,8,64}) {
        for (int r=0;r<rows;++r) {
            const bool tail=period && (r/64+1)%period==0;
            for (int k=0;k<64;++k)
                input[r][k]=(tail && k>r%64) ? -INFINITY : -float(random_bits()%65536)/8192;
            input[r][r%64]=0.f;
        }
        for (int n=-1;n<8;++n) {
            int64_t ns[2]={};
            const bool reverse=n%4==1 || n%4==2;
            for (int j=0;j<repeats;++j) {
                if (reverse) {
                    ns[1]+=sample<true>();
                    ns[0]+=sample<false>();
                } else {
                    ns[0]+=sample<false>();
                    ns[1]+=sample<true>();
                }
                require(!std::memcmp(work[0],work[1],sizeof(input)),"timed row mismatch");
                require(!std::memcmp(sums[0],sums[1],sizeof(sums[0])),"timed sum mismatch");
            }
            if (n>=0) std::printf("%d,%d,%s,%d,%lld,%lld\n",period,n,reverse?"avx512":"avx2",
                                  repeats*rows,(long long)ns[0],(long long)ns[1]);
        }
    }
}
}

int main(int argc, char ** argv) {
    require(llmcpu_avx512() && llmcpu_use_f32(),"expected AVX-512 CPU and F32 dispatch");
    require(fa512::softmax_enabled(),"missing softmax flag");
    float zero[64]={};
    require(fa512::softmax(zero,0.f)==64.,"warm-up");
    if (argc==1) accuracy();
    else if (argc==2 && !std::strcmp(argv[1],"--time")) timing::run();
    else require(false,"usage: probe [--time]");
}
