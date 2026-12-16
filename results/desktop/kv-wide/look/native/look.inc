// Included within kv512 beside the original score and value functions.
// Production gating precedes every call made by the grouped helper.
namespace look {
constexpr int ahead=8;
static_assert(width==128);

LLMCPU_ATTN_TARGET inline void hint(const char * row) {
    // Only form addresses inside the selected 128-half slice. No
    // assumption about cache capacity, page size or base alignment.
    for (int x=0; x<width*2; x+=64) _mm_prefetch(row+x,_MM_HINT_T0);
}

LLMCPU_ATTN_TARGET inline void key_hint(const char * keys, size_t stride, int i, int n) {
    if (i+ahead<n) hint(keys+size_t(i+ahead)*stride);
}

// Prepared directly from kv512.inc. Only the two bounded hints differ.
#include "plain_hints.inc"

// Each 256-bit half of the result is exactly halves() on a separate key.
// VSHUFF32X4 selects 128-bit quarters, without touching any FP32 bits.
LLMCPU_ATTN_TARGET inline __m512 pack_halves(__m512 row0, __m512 row1) {
    const auto lo=_mm512_shuffle_f32x4(row0,row1,_MM_SHUFFLE(1,0,1,0));
    const auto hi=_mm512_shuffle_f32x4(row0,row1,_MM_SHUFFLE(3,2,3,2));
    return _mm512_add_ps(lo,hi);
}

// Input order here is two keys for query 0, then two for query 1.
// Finish the identical 8 -> 4 -> 2 -> 1 tree in interleaved output order.
LLMCPU_ATTN_TARGET inline __m128 reduce(__m512 q0, __m512 q1) {
    const auto lo=_mm512_shuffle_f32x4(q0,q1,_MM_SHUFFLE(2,0,2,0));
    const auto hi=_mm512_shuffle_f32x4(q0,q1,_MM_SHUFFLE(3,1,3,1));
    const auto sum=_mm512_add_ps(lo,hi);
    const auto a=_mm512_castps512_ps256(sum);
    const auto b=_mm512_extractf32x8_ps(sum,1);
    // One key in each 128-bit lane, two neighboring coordinates per head.
    const auto pairs=_mm256_add_ps(
        _mm256_shuffle_ps(a,b,_MM_SHUFFLE(1,0,1,0)),
        _mm256_shuffle_ps(a,b,_MM_SHUFFLE(3,2,3,2)));
    return _mm_hadd_ps(_mm256_castps256_ps128(pairs),_mm256_extractf128_ps(pairs,1));
}

template<bool hints>
LLMCPU_ATTN_TARGET __attribute__((noinline))
void batched(int n, float * __restrict out, const char * __restrict k,
             const float * __restrict q, size_t stride) {
    int i=0;
    for (; i+1<n; i+=2) {
        if constexpr (hints) {
            key_hint(k,stride,i,n);
            key_hint(k,stride,i+1,n);
        }
        const char * row0=k+size_t(i)*stride;
        const char * row1=row0+stride;
        __m512 a0=_mm512_setzero_ps(), b0=a0, c0=a0, d0=a0;
        __m512 a1=a0, b1=a0, c1=a0, d1=a0;
        #pragma GCC unroll 4
        for (int x=0; x<width; x+=32) {
            const auto p=_mm512_loadu_ps(q+x), r=_mm512_loadu_ps(q+x+16);
            const auto s=_mm512_loadu_ps(q+width+x), t=_mm512_loadu_ps(q+width+x+16);
            const auto u=widen(row0+x*2), v=widen(row0+x*2+32);
            a0=_mm512_fmadd_ps(u,p,a0);
            b0=_mm512_fmadd_ps(v,r,b0);
            c0=_mm512_fmadd_ps(u,s,c0);
            d0=_mm512_fmadd_ps(v,t,d0);
            const auto w=widen(row1+x*2), z=widen(row1+x*2+32);
            a1=_mm512_fmadd_ps(w,p,a1);
            b1=_mm512_fmadd_ps(z,r,b1);
            c1=_mm512_fmadd_ps(w,s,c1);
            d1=_mm512_fmadd_ps(z,t,d1);
        }
        const auto first=_mm512_add_ps(pack_halves(a0,a1),pack_halves(b0,b1));
        const auto second=_mm512_add_ps(pack_halves(c0,c1),pack_halves(d0,d1));
        _mm_storeu_ps(out+2*i,reduce(first,second));
    }
    if (i<n) kv512::scores(1,out+2*i,k+size_t(i)*stride,q,stride);
}

struct Kernels {
    decltype(&kv512::scores) scores;
    decltype(&kv512::values) values;
};
constexpr Kernels table[]={
    {kv512::scores,kv512::values},
    {batched<false>,kv512::values},
    {batched<true>,values_hint},
    {scores_hint,values_hint},
};

// K and V are independent allocations. Only hint for the measured layout.
// The scalar/masked outer loop supplies runs of actually visible rows.
inline const Kernels & select(int arm, size_t key_stride, size_t value_stride) {
    if (key_stride!=2048 || value_stride!=2048) {
        if (arm==2) arm=1;
        if (arm==3) arm=0;
    }
    return table[arm];
}
} // namespace look
