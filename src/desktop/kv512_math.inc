#if defined(__clang__) && __clang_major__ >= 19
// Recent Clang headers explicitly require 512-bit EVEX for ZMM intrinsics.
#define LLMCPU_ATTN_TARGET __attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,fma,f16c,evex512")))
#else
#define LLMCPU_ATTN_TARGET __attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,fma,f16c")))
#endif

LLMCPU_ATTN_TARGET inline __m512 widen(const char * p) {
    return _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(p)));
}

// Each ZMM carries two of the original four 8-lane accumulators. Preserve
// ((s0+s1)+(s2+s3)) before the reference's final 8 -> 4 -> 2 -> 1 tree.
LLMCPU_ATTN_TARGET inline __m256 halves(__m512 x) {
    return _mm256_add_ps(_mm512_castps512_ps256(x),_mm512_extractf32x8_ps(x,1));
}
LLMCPU_ATTN_TARGET inline __m128 quarters(__m512 a, __m512 b) {
    const auto x=_mm256_add_ps(halves(a),halves(b));
    return _mm_add_ps(_mm256_castps256_ps128(x),_mm256_extractf128_ps(x,1));
}

// The grouped loop passes a single visible run of at most 48 positions.
// Keep each hint inside the intended 128-half slice of that same run.
constexpr int ahead=8;
LLMCPU_ATTN_TARGET inline void hint(const char * row) {
    for (int x=0; x<width*2; x+=64) _mm_prefetch(row+x,_MM_HINT_T0);
}

template<bool hints=false>
LLMCPU_ATTN_TARGET LLMCPU_ATTN_ENTRY
void scores(int n, float * __restrict out, const char * __restrict k,
            const float * __restrict q, size_t stride) {
    for (int i=0; i<n; ++i) {
        __m512 a=_mm512_setzero_ps(), b=a, c=a, d=a;
        if (hints && i+ahead<n) hint(k+size_t(i+ahead)*stride);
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
template<bool hints=false>
LLMCPU_ATTN_TARGET LLMCPU_ATTN_ENTRY
void values(int n, float * __restrict out, const kv_step * __restrict steps) {
    __m512 a[8],b[8];
    #pragma GCC unroll 8
    for (int r=0; r<8; ++r) {
        a[r]=_mm512_loadu_ps(out+r*16);
        b[r]=_mm512_loadu_ps(out+width+r*16);
    }
    for (int i=0; i<n; ++i) {
        if (hints && i+ahead<n) hint(steps[i+ahead].value);
        const kv_step & step=steps[i];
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
