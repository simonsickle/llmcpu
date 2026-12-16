// For a fully visible tile the original score sequence starts from +0,
// accumulates 128 FMAs, scales the result and adds a +0 mask. Only this
// product has an all-zero seed. The value product still reads its output.
bool scores_enabled() {
    static const bool requested=[] {
        const char * value=std::getenv("LLMCPU_FA512_SCORES");
        return value && !std::strcmp(value,"1");
    }();
    return requested;
}

LLMCPU_FA_TARGET inline __m512 score_finish(__m512 x, __m512 scale, __m512 zero) {
    auto scaled=_mm512_mul_ps(x,scale);
    // Make the multiply round before addition even under -ffp-contract=fast.
    __asm__("" : "+v"(scaled));
    return _mm512_add_ps(scaled,zero);
}

template<int Rows>
LLMCPU_FA_TARGET __attribute__((always_inline)) inline
void score_block(float * __restrict dst, const float * __restrict q, const float * __restrict k, float scale) {
    __m512 zero=_mm512_setzero_ps();
    // Preserve both uses of +0, including negative results that round to zero.
    __asm__("" : "+v"(zero));
    __m512 a[Rows], b[Rows], c[Rows], d[Rows];
    #pragma GCC unroll 6
    for (int i=0; i<Rows; ++i) {
        a[i]=b[i]=c[i]=d[i]=zero;
    }
    for (int j=0; j<128; ++j) {
        const auto u=_mm512_loadu_ps(k+64*j);
        const auto v=_mm512_loadu_ps(k+64*j+16);
        const auto w=_mm512_loadu_ps(k+64*j+32);
        const auto x=_mm512_loadu_ps(k+64*j+48);
        #pragma GCC unroll 6
        for (int i=0; i<Rows; ++i) {
            const auto p=_mm512_set1_ps(q[128*i+j]);
            a[i]=_mm512_fmadd_ps(u,p,a[i]);
            b[i]=_mm512_fmadd_ps(v,p,b[i]);
            c[i]=_mm512_fmadd_ps(w,p,c[i]);
            d[i]=_mm512_fmadd_ps(x,p,d[i]);
        }
    }
    const auto factor=_mm512_set1_ps(scale);
    #pragma GCC unroll 6
    for (int i=0; i<Rows; ++i) {
        _mm512_storeu_ps(dst+64*i,   score_finish(a[i],factor,zero));
        _mm512_storeu_ps(dst+64*i+16,score_finish(b[i],factor,zero));
        _mm512_storeu_ps(dst+64*i+32,score_finish(c[i],factor,zero));
        _mm512_storeu_ps(dst+64*i+48,score_finish(d[i],factor,zero));
    }
}

// Signless FP32 encodings are monotone as unsigned integers. A left
// shift discards the sign. The largest finite encoding becomes 0xfefffffe.
LLMCPU_FA_TARGET inline bool finite_scores(const float * dst, int rows) {
    __m512i a=_mm512_setzero_si512(),b=a,c=a,d=a;
    for (int i=0; i<rows; ++i) {
        const float * p=dst+64*i;
        a=_mm512_max_epu32(a,_mm512_slli_epi32(_mm512_loadu_si512(p),1));
        b=_mm512_max_epu32(b,_mm512_slli_epi32(_mm512_loadu_si512(p+16),1));
        c=_mm512_max_epu32(c,_mm512_slli_epi32(_mm512_loadu_si512(p+32),1));
        d=_mm512_max_epu32(d,_mm512_slli_epi32(_mm512_loadu_si512(p+48),1));
    }
    const auto peak=_mm512_max_epu32(_mm512_max_epu32(a,b),_mm512_max_epu32(c,d));
    return !_mm512_cmpgt_epu32_mask(peak,_mm512_set1_epi32(static_cast<int>(0xfefffffeu)));
}

// A false result leaves scratch unspecified. The caller clears the panel
// and uses the original arithmetic, including its NaN payload selection.
LLMCPU_FA_TARGET LLMCPU_FA_ENTRY
bool scores(float * __restrict dst, const float * __restrict q, const float * __restrict k, int rows, float scale) {
    const unsigned csr=_mm_getcsr();
    if ((csr&_MM_MASK_MASK)!=_MM_MASK_MASK || rows<1 || rows>64) return false;
    int i=0;
    for (; i+6<=rows; i+=6) score_block<6>(dst+64*i,q+128*i,k,scale);
    if (i+4<=rows) {
        score_block<4>(dst+64*i,q+128*i,k,scale);
        i+=4;
    }
    if (i+2<=rows) {
        score_block<2>(dst+64*i,q+128*i,k,scale);
        i+=2;
    }
    if (i<rows) score_block<1>(dst+64*i,q+128*i,k,scale);
    if (!finite_scores(dst,rows)) {
        _mm_setcsr(csr);
        return false;
    }
    trace();
    static const bool logged=[] {
        if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr,"llmcpu tiled attention scores AVX-512\n");
        return true;
    }();
    (void)logged;
    return true;
}
