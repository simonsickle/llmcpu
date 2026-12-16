// The visible-tile case immediately after key packing in b13171.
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
#include <sched.h>
#include <time.h>

#if !defined(__AVX2__) || !defined(__FMA__) || defined(__AVX512F__) || defined(__FAST_MATH__)
#error Compile with an AVX2/FMA baseline and ordinary floating point.
#endif
extern "C" {
bool llmcpu_avx512();
bool llmcpu_use_f32();
}
#include "fa512.inc"

static void check(bool ok,const char * message) {
    if (!ok) {
        std::fprintf(stderr,"Tile benchmark failed at %s\n",message);
        std::exit(1);
    }
}

constexpr int panels=8, width=64, full=64, depth=128;
constexpr int sizes[]={full,22};
constexpr float scale=0x1.6a09e6p-4f; // 1/sqrt(128)
alignas(64) static float query[full*depth],keys[panels][depth*width];
alignas(64) static float result[panels][full*width],expected[2][panels][full*width];

static void init() {
    uint32_t state=0x55a73b21u;
    auto fill=[&](float & f,uint32_t mask) {
        state^=state<<13; state^=state>>17; state^=state<<5;
        const uint32_t u=(state&mask)|0x3f000000u;
        std::memcpy(&f,&u,sizeof(f));
    };
    for (auto & f : query) fill(f,0x807fffffu);
    for (auto & panel : keys)
        for (auto & f : panel) fill(f,0x807fe000u); // exactly representable in FP16
}

__attribute__((noipa))
static bool baseline(float * dst,const float * q,const float * k,int rows,float factor) {
    // The real operator clears even the unused tail of the score panel.
    std::memset(dst,0,full*width*sizeof(float));
    fa512::gemm<depth,width>(dst,q,k,rows);
    ggml_vec_scale_f32(rows*width,dst,factor);
    alignas(64) static constexpr float zero[width]={};
    for (int i=0;i<rows;++i) {
        float * row=dst+i*width;
        ggml_vec_add_f32(width,row,row,zero);
    }
    return true;
}

__attribute__((noipa))
static bool fused(float * dst,const float * q,const float * k,int rows,float factor) {
    return fa512::scores(dst,q,k,rows,factor);
}

static uint64_t now() {
    timespec ts;
    check(!clock_gettime(CLOCK_MONOTONIC_RAW,&ts),"clock");
    return uint64_t(ts.tv_sec)*1000000000ull+ts.tv_nsec;
}

static uint64_t compare(int shape) {
    uint64_t sum=14695981039346656037ull;
    for (int i=0;i<panels;++i) {
        const auto bytes=sizes[shape]*width*sizeof(float);
        check(!std::memcmp(expected[shape][i],result[i],bytes),"score bits");
        const auto * p=reinterpret_cast<const unsigned char *>(result[i]);
        for (size_t j=0;j<bytes;++j) sum=(sum^p[j])*1099511628211ull;
    }
    return sum;
}

// Both arms cross the same function pointer boundary. A compiler barrier
// makes the stores from each iteration observable before the next call.
__attribute__((noipa))
static bool repeat(decltype(&baseline) op,int rows,int count) {
    bool ok=true;
    for (int i=0;i<count;++i) {
        const int p=i&(panels-1);
        ok&=op(result[p],query,keys[p],rows,scale);
        __asm__ __volatile__("" ::: "memory");
    }
    return ok;
}

static uint64_t measure(int cpu,int shape,int round,int arm,int count) {
    const auto op=arm ? fused : baseline;
    const int rows=sizes[shape];
    check(sched_getcpu()==cpu,"start CPU");
    std::memset(result,0xa5,sizeof(result));
    check(repeat(op,rows,256),"warmup");
    const auto warm=compare(shape);
    std::memset(result,0xa5,sizeof(result));
    const auto begin=now();
    const bool ok=repeat(op,rows,count);
    const auto end=now();
    check(ok && end>begin && sched_getcpu()==cpu,"timing or dispatch");
    const auto sum=compare(shape);
    check(warm==sum,"warmup scores");
    std::printf("%d\t%d\t%d\t%c\t%d\t%llu\t%llu\t%016llx\n",
        cpu,rows,round,arm?'B':'A',count,
        (unsigned long long)begin,(unsigned long long)end,(unsigned long long)sum);
    return end-begin;
}

int main() {
    ggml_cpu_init();
    const int cpu=sched_getcpu();
    check(cpu>=0 && llmcpu_avx512() && llmcpu_use_f32() &&
          fa512::masking() && fa512::scores_enabled(),"CPU or switches");
    init();
    for (int s=0;s<2;++s) {
        for (int i=0;i<panels;++i)
            baseline(expected[s][i],query,keys[i],sizes[s],scale);
        check(repeat(fused,sizes[s],panels),"candidate");
        compare(s);
    }
    std::puts("cpu\trows\tround\tarm\ttiles\tbegin_ns\tend_ns\tchecksum");
    int count[2];
    for (int s=0;s<2;++s) {
        uint64_t elapsed=0;
        for (int j=0;j<2;++j) elapsed+=measure(cpu,s,0,j^s,1024);
        const auto n=350000000ull*1024/elapsed;
        count[s]=int(std::clamp(n,256ull,131072ull)/panels)*panels;
    }
    for (int r=0;r<8;++r) {
        for (int p=0;p<2;++p) {
            const int s=p^((r/2)&1);
            const int first=s^((r&3)==1 || (r&3)==2);
            for (int j=0;j<2;++j) measure(cpu,s,r+1,first^j,count[s]);
        }
    }
    return 0;
}
