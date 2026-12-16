// The caller supplies 1..64 rows of 64 FP32 scores after mask addition.
// Use integer comparisons so speculative work on special rows cannot
// change the floating-point status before b13171 handles those rows.
#if defined(__clang__) && __clang_major__>=19
#define LLMCPU_FA_MAX_TARGET __attribute__((target("avx512f,avx512dq,evex512")))
#else
#define LLMCPU_FA_MAX_TARGET __attribute__((target("avx512f,avx512dq")))
#endif

LLMCPU_FA_MAX_TARGET static inline __m512i ordered(__m512i x, int magnitude) {
    // Signed integer order for all nonzero normal values and infinities.
    // Positive encodings stay unchanged. Reverse magnitude for negatives.
    return _mm512_xor_si512(x,_mm512_and_si512(_mm512_srai_epi32(x,31),_mm512_set1_epi32(magnitude)));
}

#if defined(LLMCPU_FA_MAX_EXPORT)
extern "C" LLMCPU_FA512_ABI LLMCPU_FA_MAX_TARGET
uint64_t llmcpu_fa512_maxima(float * __restrict dst, const float * __restrict src, int rows, int magnitude) {
#else
LLMCPU_FA_MAX_TARGET __attribute__((noinline))
uint64_t maxima(float * __restrict dst, const float * __restrict src, int rows) {
    constexpr int magnitude=0x7fffffff;
#endif
    uint64_t valid=0;
    for (int i=0; i<rows; ++i) {
        const auto a=_mm512_loadu_si512(src+64*i);
        const auto b=_mm512_loadu_si512(src+64*i+16);
        const auto c=_mm512_loadu_si512(src+64*i+32);
        const auto d=_mm512_loadu_si512(src+64*i+48);
        // VFPCLASSPS does not raise exceptions. Reject qNaN, sNaN,
        // either zero and subnormals (including DAZ-converted zeros).
        // The original ordered MAX chooses its right operand on a tie
        // or unordered comparison, so the order matters for these rows.
        constexpr int special=0xa7;
        if (_mm512_fpclass_ps_mask(_mm512_castsi512_ps(a),special) |
            _mm512_fpclass_ps_mask(_mm512_castsi512_ps(b),special) |
            _mm512_fpclass_ps_mask(_mm512_castsi512_ps(c),special) |
            _mm512_fpclass_ps_mask(_mm512_castsi512_ps(d),special)) continue;
        const auto ab=_mm512_max_epi32(ordered(a,magnitude),ordered(b,magnitude));
        const auto cd=_mm512_max_epi32(ordered(c,magnitude),ordered(d,magnitude));
        const int key=_mm512_reduce_max_epi32(_mm512_max_epi32(ab,cd));
        const int bits=key<0 ? key^magnitude : key;
        __builtin_memcpy(dst+i,&bits,sizeof(bits));
        valid|=uint64_t(1)<<i;
    }
    return valid;
}
#undef LLMCPU_FA_MAX_TARGET
