// Linux proof of a two-head, 128-channel AVX-512 attention inner loop.
// The engine's existing 48-row mask walk, online softmax, split boundaries and
// final partial reducer remain in place. Link with GNU --wrap for the two symbols.
#include "cpu.hpp"
#include <immintrin.h>
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace {
constexpr int width = 128;
struct Step {
    const char * value;
    float add[3], scale[3];
    uint32_t changed;
};
static_assert(sizeof(Step)==40 && offsetof(Step,scale)==20 && offsetof(Step,changed)==32);

#define WIDE __attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,fma,f16c")))

WIDE inline __m512 widen(const char * p) {
    return _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(p)));
}

// Each ZMM carries two of the original four 8-lane accumulators. Preserve
// ((s0+s1)+(s2+s3)) before the reference's final 8 -> 4 -> 2 -> 1 tree.
WIDE inline __m256 halves(__m512 x) {
    return _mm256_add_ps(_mm512_castps512_ps256(x),_mm512_extractf32x8_ps(x,1));
}
WIDE inline __m128 quarters(__m512 a, __m512 b) {
    const auto x=_mm256_add_ps(halves(a),halves(b));
    return _mm_add_ps(_mm256_castps256_ps128(x),_mm256_extractf128_ps(x,1));
}

WIDE __attribute__((noinline))
void scores(int n, float * __restrict out, const char * __restrict k,
            const float * __restrict q, size_t stride) {
    for (int i=0; i<n; ++i) {
        __m512 a=_mm512_setzero_ps(), b=a, c=a, d=a;
        const char * key=k+size_t(i)*stride;
        #pragma GCC unroll 4
        for (int x=0; x<width; x+=32) {
            const __m512 u=widen(key+x*2), v=widen(key+x*2+32);
            a=_mm512_fmadd_ps(u,_mm512_loadu_ps(q+x),a);
            b=_mm512_fmadd_ps(v,_mm512_loadu_ps(q+x+16),b);
            c=_mm512_fmadd_ps(u,_mm512_loadu_ps(q+width+x),c);
            d=_mm512_fmadd_ps(v,_mm512_loadu_ps(q+width+x+16),d);
        }
        const __m128 first=quarters(a,b), second=quarters(c,d);
        const __m128 pairs=_mm_add_ps(_mm_movelh_ps(first,second),_mm_movehl_ps(second,first));
        _mm_storel_epi64(reinterpret_cast<__m128i *>(out+2*i),_mm_castps_si128(_mm_hadd_ps(pairs,pairs)));
    }
}

// Hold the two complete value accumulators in 16 registers. Convert each
// row once for both heads. Rescaling on a new maximum rounds before the FMA.
WIDE __attribute__((noinline))
void values(int n, float * __restrict out, const char * __restrict steps) {
    __m512 a[8],b[8];
    #pragma GCC unroll 8
    for (int r=0; r<8; ++r) {
        a[r]=_mm512_loadu_ps(out+r*16);
        b[r]=_mm512_loadu_ps(out+width+r*16);
    }
    for (int i=0; i<n; ++i) {
        Step step;
        std::memcpy(&step,steps+i*sizeof(step),sizeof(step));
        if (step.changed) {
            const __m512 u=_mm512_set1_ps(step.scale[0]), v=_mm512_set1_ps(step.scale[1]);
            #pragma GCC unroll 8
            for (int r=0; r<8; ++r) {
                a[r]=_mm512_mul_ps(a[r],u);
                b[r]=_mm512_mul_ps(b[r],v);
            }
        }
        const __m512 p=_mm512_set1_ps(step.add[0]), q=_mm512_set1_ps(step.add[1]);
        #pragma GCC unroll 8
        for (int r=0; r<8; ++r) {
            const auto value=widen(step.value+32*r);
            a[r]=_mm512_fmadd_ps(value,p,a[r]);
            b[r]=_mm512_fmadd_ps(value,q,b[r]);
        }
    }
    #pragma GCC unroll 8
    for (int r=0; r<8; ++r) {
        _mm512_storeu_ps(out+r*16,a[r]);
        _mm512_storeu_ps(out+width+r*16,b[r]);
    }
}
#undef WIDE

bool selected(const char * key, const char * expected) {
    const char * value=std::getenv(key);
    return value && std::strcmp(value, expected)==0;
}

std::atomic<int> control{0};
std::atomic<uint64_t> counters[4]{};

inline bool active(int n,int columns,int kind) {
    const int state=control.load(std::memory_order_relaxed);
    const bool use=(state&1) && columns==width && n>0 && n<=48;
    if (state&2) counters[(use ? 2 : 0)+kind].fetch_add(n,std::memory_order_relaxed);
    return use;
}
} // namespace

// Called by the experiment controller between graphs with all workers idle.
extern "C" int kvwide_mode(int mode,int trace) {
    control.store(0,std::memory_order_relaxed);
    for (auto & c : counters) c.store(0,std::memory_order_relaxed);
    if ((mode!=0 && mode!=1) || (trace!=0 && trace!=1)) return 0;
    if (mode && (!selected("LLMCPU_KV512","1") || !selected("LLMCPU_GROUPED_KV","1") ||
                 (std::getenv("LLMCPU_STOCK") && !selected("LLMCPU_STOCK","0")) ||
                 std::getenv("LLMCPU_NO_F32") || !llmcpu_avx512())) return 0;
    control.store(mode|trace<<1,std::memory_order_relaxed);
    return 1;
}

extern "C" void kvwide_counts(uint64_t * data) {
    for (int i=0; i<4; ++i) data[i]=counters[i].load(std::memory_order_relaxed);
}

extern "C" void __real_llmcpu_kv_scores2(int,float *,const void *,const float *,int,size_t);
extern "C" void __real_llmcpu_kv_values2(int,float *,const void *,int);

extern "C" void __wrap_llmcpu_kv_scores2(int n,float * y,const void * k,const float * q,int w,size_t stride) {
    if (active(n,w,0)) return scores(n,y,static_cast<const char *>(k),q,stride);
    __real_llmcpu_kv_scores2(n,y,k,q,w,stride);
}

extern "C" void __wrap_llmcpu_kv_values2(int n,float * y,const void * steps,int w) {
    if (active(n,w,1)) return values(n,y,static_cast<const char *>(steps));
    __real_llmcpu_kv_values2(n,y,steps,w);
}
