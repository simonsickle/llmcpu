#pragma once
#include "ggml-cpu-impl.h"
#include "ggml-cpu.h"
#include "cpu.hpp"
#include "rows.h"
#include "tiles.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <memory>

namespace llmcpu {
// The shared ticket counter starts at nth after the input conversion
// barrier. Never reset it or start a second queue for this projection.
template<class Run>
static void q8_rows(const ggml_compute_params * p, int rows, int unit, Run run) {
    static const int grain=Q8RowPlan::parse_grain(std::getenv("LLMCPU_Q8_ONE_GRAIN"));
    const bool shared=grain && p->threadpool && p->nth>1 && !ggml_is_numa();
    const Q8RowPlan plan(rows,p->nth,unit,shared ? grain : 0);
    if (plan.jobs==p->nth) {
        const auto strip=plan[p->ith];
        run(strip.first,strip.rows);
        return;
    }
    static const bool traced=std::getenv("LLMCPU_TRACE") &&
        std::fprintf(stderr,"llmcpu Q8_0 GEMV queue grain %d\n",grain);
    (void)traced;
    for (int j=p->ith; j<plan.jobs; j=ggml_threadpool_chunk_add(p->threadpool,1)) {
        const auto strip=plan[j];
        run(strip.first,strip.rows);
    }
}

namespace q8_avx2 {
// A matrix already quantized to ggml's 34-byte Q8_0 blocks. Keep the
// original weights mapped and gather four input columns once per strip.
struct alignas(32) Group {
    __m256i codes[4];
    __m256 scales;
};
static_assert(sizeof(Group)==160 && sizeof(short)==2);

static inline short half(const char * p) {
    short bits;
    std::memcpy(&bits,p,sizeof bits);
    return bits;
}

static inline __m256i codes(const char * p) {
    return _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p+2));
}

static inline float reduce(__m256 sum) {
    auto x = _mm_add_ps(_mm256_extractf128_ps(sum,1),_mm256_castps256_ps128(sum));
    x = _mm_add_ps(x,_mm_movehl_ps(x,x));
    return _mm_cvtss_f32(_mm_add_ss(x,_mm_movehdup_ps(x)));
}

// Constant indices help the compiler retain accumulators in registers.
// A partial group stores only the columns present in the caller's view.
static inline void store(float * dst, size_t pitch, const __m256 * s, int count) {
    dst[0] = reduce(s[0]);
    if (count>1) dst[pitch] = reduce(s[1]);
    if (count>2) dst[2*pitch] = reduce(s[2]);
    if (count>3) dst[3*pitch] = reduce(s[3]);
}

template<int lane>
static inline __m256 add(__m256 sum, __m256i w, __m256i magnitude, __m256 scales, __m256i x) {
    // Match the pinned x86 dot, including PSIGNB's wrapping negation
    // of activation -128. Each signed pair lies in [-32768,32512].
    const auto sx = _mm256_sign_epi8(x,w);
    const auto pairs = _mm256_maddubs_epi16(magnitude,sx);
    const auto dots = _mm256_madd_epi16(pairs,_mm256_set1_epi16(1));
    return _mm256_fmadd_ps(_mm256_permute_ps(scales,85*lane),_mm256_cvtepi32_ps(dots),sum);
}

template<int groups>
static void strip(int blocks, int rows, int count, const char * weights, size_t stride,
                  const char * input, size_t step, float * output, size_t pitch, Group * panel) {
    for (int b=0; b<blocks; ++b) {
        for (int g=0; g<groups; ++g) {
            auto & dst = panel[b*groups+g];
            short scale[4];
            for (int t=0; t<4; ++t) {
                // Duplicate the last valid input only for a partial group.
                const auto * p = input+std::min(g*4+t,count-1)*step+b*34;
                dst.codes[t] = codes(p);
                scale[t] = half(p);
            }
            const auto d = _mm_cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(scale)));
            dst.scales = _mm256_set_m128(d,d);
        }
    }
    for (int r=0; r<rows; ++r) {
        __m256 sums[groups*4]{};
        for (int b=0; b<blocks; ++b) {
            const auto * p = weights+r*stride+b*34;
            const auto w = codes(p);
            const auto magnitude = _mm256_abs_epi8(w);
            const auto dw = _mm256_cvtph_ps(_mm_set1_epi16(half(p)));
            for (int g=0; g<groups; ++g) {
                const auto & src = panel[b*groups+g];
                const auto d = _mm256_mul_ps(dw,src.scales);
                auto * s = sums+4*g;
                s[0] = add<0>(s[0],w,magnitude,d,src.codes[0]);
                s[1] = add<1>(s[1],w,magnitude,d,src.codes[1]);
                s[2] = add<2>(s[2],w,magnitude,d,src.codes[2]);
                s[3] = add<3>(s[3],w,magnitude,d,src.codes[3]);
            }
        }
        store(output+r,pitch,sums,count);
        if constexpr (groups==2) store(output+r+4*pitch,pitch,sums+4,count-4);
    }
}

extern "C" void llmcpu_q8one_avx2(int, float *, const void *, const void *, int);
extern "C" void llmcpu_q8one_vnni(int, float *, const void *, const void *, int);
extern "C" uint32_t llmcpu_prepare32(int, void *, const void *, int);
extern "C" void stock_q8(int, float *, size_t, const void *, size_t, const void *, size_t, int);

static bool enabled(const char * name) {
    const char * flag=std::getenv(name);
    const char * stock=std::getenv("LLMCPU_STOCK");
    return (!flag || !std::strcmp(flag,"1")) && (!stock || std::strcmp(stock,"1")) &&
           !std::getenv("LLMCPU_NO_PAIRS");
}

static bool default_rows() {
    static const bool use=!std::getenv("LLMCPU_NO_OFFSETS") && !std::getenv("LLMCPU_NO_GROUPS") &&
                          !std::getenv("LLMCPU_STREAM_ROWS");
    return use;
}

static bool product(const ggml_compute_params * p, int64_t m, int64_t n, int64_t k,
                    const void * a, int64_t lda, const void * b, int64_t ldb, void * c, int64_t ldc) {
    if (p->use_ref || p->nth<1 || p->ith<0 || p->ith>=p->nth ||
        n<1 || n>65536 || k<8 || k>256 || m<4LL*p->nth ||
        lda<k || lda>INT32_MAX/34 || ldb<k || ldb>INT32_MAX/34 || ldc<m || ldc>INT32_MAX/4) return false;
    // The C callback may use signed VPDPBSSD even when this file was
    // compiled for AVX2. Avoid mixing its reduction with wrapping PSIGNB
    // in singletons or the last one or two columns of a panel.
    if (llmcpu_signed_q8_exception(int(k),b,size_t(ldb)*34,n)) return false;
    // Share one aligned 40 KiB allocation between the prompt and
    // 256-bit singleton paths. The AVX2 singleton needs no scratch.
    static thread_local std::unique_ptr<Group[]> scratch;
    if (n==1) {
        if (k<16 || lda!=k || m%4) return false;
        const bool vnni=llmcpu_vnni();
        auto kernel=llmcpu_q8one_avx2;
        if (vnni) {
            static const bool one=enabled("LLMCPU_Q8_ONE_VNNI") && default_rows();
            if (!one || llmcpu_avx512()) return false;
            if (!scratch) scratch.reset(new Group[256]);
            // Everyone inspects the same activation before taking a
            // ticket. Decline as a group if PSIGNB must wrap at -128.
            if (llmcpu_prepare32(int(k),scratch.get(),b,128)) return false;
            b=scratch.get();
            kernel=llmcpu_q8one_vnni;
        } else {
            static const bool one=enabled("LLMCPU_Q8_ONE_AVX2");
            if (!one) return false;
        }
        q8_rows(p,int(m),4,[&](int first,int rows) {
            kernel(int(k),static_cast<float *>(c)+first,static_cast<const char *>(a)+first*k*34,b,rows);
        });
        static const bool traced=std::getenv("LLMCPU_TRACE") &&
            std::fprintf(stderr,"llmcpu Q8_0 GEMV %s\n",vnni ? "AVX-VNNI" : "AVX2-FMA");
        (void)traced;
        return true;
    }
    static const bool prompt=enabled("LLMCPU_Q8_PROMPT_AVX2");
    if (!prompt || n<4 || m<16) return false;
    static const bool traced=std::getenv("LLMCPU_TRACE") &&
        std::fprintf(stderr,"llmcpu Q8_0 prompt AVX2-FMA\n");
    (void)traced;
    if (!scratch) scratch.reset(new Group[256]);
    const size_t stride=lda*34, step=ldb*34;
    const int64_t first=m*p->ith/p->nth, end=m*(p->ith+1)/p->nth;
    const int grain=k<=48 ? 128 : 64;
    const int width=k<=128 ? 8 : 4;
    for (int64_t row=first; row<end; row+=grain) {
        const int rows=int(std::min<int64_t>(grain,end-row));
        const auto * w=static_cast<const char *>(a)+row*stride;
        for (int64_t j=0; j<n;) {
            const auto * x=static_cast<const char *>(b)+j*step;
            auto * y=static_cast<float *>(c)+j*ldc+row;
            const int count=int(std::min<int64_t>(width,n-j));
            // Avoid computing a four-position panel for a one- or
            // two-position tail. Preserve the original signed dot.
            if (count<=2) {
                for (int t=0; t<count; ++t) for (int i=0; i<rows; ++i)
                    stock_q8(int(k)*32,y+t*ldc+i,0,w+i*stride,0,x+t*step,0,1);
                break;
            }
            const int cols=count==5 || count==6 ? 4 : count;
            auto fn=cols>4 ? strip<2> : strip<1>;
            fn(int(k),rows,cols,w,stride,x,step,y,ldc,scratch.get());
            j+=cols;
        }
    }
    return true;
}
} // namespace q8_avx2
} // namespace llmcpu
