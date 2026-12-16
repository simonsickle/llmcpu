// The polynomial and the tree of sums follow llama.cpp b13171,
// ggml/src/ggml-cpu/vec.h (AVX2 ggml_v_expf, adapted there from Arm's
// optimized routine) and vec.cpp (AVX2 ggml_vec_soft_max_f32).
//
// MIT License
//
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#if !defined(LLMCPU_FA_SOFTMAX_EXPORT)
bool softmax_enabled() {
    static const bool requested=[] {
        const char * value=std::getenv("LLMCPU_FA512_SOFTMAX");
        return value && !std::strcmp(value,"1");
    }();
    return requested;
}
#endif

#if defined(LLMCPU_FA512_EXTERNAL)
ggml_float softmax(float * row, float maximum) {
    uint32_t bits;
    std::memcpy(&bits,&maximum,sizeof bits);
    double sum;
    if (!llmcpu_fa512_softmax(row,bits,&sum,&llmcpu_fa512_terms))
        return ggml_vec_soft_max_f32(64,row,row,maximum);
#else
// Only the bounded branch of b13171's AVX2 exp. Its final FMA has
// a different rounding point from the upstream AVX-512 polynomial.
LLMCPU_FA_TARGET inline __attribute__((always_inline))
__m512 exp_bounded(__m512 x, const llmcpu_fa512_exp_data & t) {
    const auto r=_mm512_set1_ps(t.shift);
    const auto z=_mm512_fmadd_ps(x,_mm512_set1_ps(t.log2e),r);
    const auto n=_mm512_sub_ps(z,r);
    const auto b=_mm512_fnmadd_ps(n,_mm512_set1_ps(t.ln2_lo),
                                  _mm512_fnmadd_ps(n,_mm512_set1_ps(t.ln2_hi),x));
    const auto e=_mm512_slli_epi32(_mm512_castps_si512(z),23);
    const auto k=_mm512_castsi512_ps(_mm512_add_epi32(e,_mm512_set1_epi32(t.one)));
    const auto u=_mm512_mul_ps(b,b);
    const auto hi=_mm512_fmadd_ps(_mm512_set1_ps(t.p5),b,_mm512_set1_ps(t.p4));
    const auto lo=_mm512_fmadd_ps(_mm512_set1_ps(t.p3),b,_mm512_set1_ps(t.p2));
    const auto j=_mm512_fmadd_ps(_mm512_fmadd_ps(hi,u,lo),u,
                                 _mm512_mul_ps(_mm512_set1_ps(t.p1),b));
    return _mm512_fmadd_ps(j,k,k);
}

LLMCPU_FA_TARGET static inline __m512i magnitude(__m512 x, int mask) {
    return _mm512_and_si512(_mm512_castps_si512(x),_mm512_set1_epi32(mask));
}

// Four independent groups of eight. The first sum in each group is
// hi4 + lo4, exactly as in the AVX2 horizontal reduction.
LLMCPU_FA_TARGET static inline __m512 halve(__m512 a, __m512 b) {
    return _mm512_add_ps(_mm512_shuffle_f32x4(a,b,_MM_SHUFFLE(3,1,3,1)),
                         _mm512_shuffle_f32x4(a,b,_MM_SHUFFLE(2,0,2,0)));
}

#if defined(LLMCPU_FA_SOFTMAX_EXPORT)
extern "C" LLMCPU_FA512_ABI LLMCPU_FA_TARGET
int llmcpu_fa512_softmax(float * row, uint32_t maximum_bits, double * result,
                         const llmcpu_fa512_exp_data * terms) {
    float maximum;
    __builtin_memcpy(&maximum,&maximum_bits,sizeof maximum);
    const auto & t=*terms;
#else
LLMCPU_FA_TARGET LLMCPU_FA_ENTRY
ggml_float softmax(float * row, float maximum) {
    constexpr const auto & t=llmcpu_fa512_terms;
#endif
    // Keep all four subtractions even in a clone specialized for
    // maximum == +0. The instruction can flush a subnormal to zero.
    __asm__("" : "+x"(maximum));
    const auto m=_mm512_set1_ps(maximum);
    const auto a=_mm512_sub_ps(_mm512_loadu_ps(row),m);
    const auto b=_mm512_sub_ps(_mm512_loadu_ps(row+16),m);
    const auto c=_mm512_sub_ps(_mm512_loadu_ps(row+32),m);
    const auto d=_mm512_sub_ps(_mm512_loadu_ps(row+48),m);

    // |x| <= 86 implies |round(x * log2(e))| <= 125, even with
    // directed rounding. Reject larger values, infinities and NaNs
    // before any writes. This includes partially hidden causal rows.
    const auto largest=_mm512_max_epu32(_mm512_max_epu32(magnitude(a,t.magnitude),magnitude(b,t.magnitude)),
                                        _mm512_max_epu32(magnitude(c,t.magnitude),magnitude(d,t.magnitude)));
    if (_mm512_cmpgt_epu32_mask(largest,_mm512_castps_si512(_mm512_set1_ps(t.bound)))) {
#if defined(LLMCPU_FA_SOFTMAX_EXPORT)
        return 0;
#else
        return ggml_vec_soft_max_f32(64,row,row,maximum);
#endif
    }

    const auto ea=exp_bounded(a,t), eb=exp_bounded(b,t), ec=exp_bounded(c,t), ed=exp_bounded(d,t);
    _mm512_storeu_ps(row,ea);
    _mm512_storeu_ps(row+16,eb);
    _mm512_storeu_ps(row+32,ec);
    _mm512_storeu_ps(row+48,ed);
    const auto x=halve(ea,eb), y=halve(ec,ed);
    const auto two=_mm512_add_ps(_mm512_shuffle_ps(x,y,_MM_SHUFFLE(1,0,1,0)),
                                 _mm512_shuffle_ps(x,y,_MM_SHUFFLE(3,2,3,2)));
    const auto one=_mm512_maskz_add_ps(static_cast<__mmask16>(t.even_mask),two,_mm512_movehdup_ps(two));
    // Restore the eight consecutive groups before adding them in FP64.
    const auto order=_mm512_loadu_si512(t.order);
    float partials[8];
    _mm256_storeu_ps(partials,_mm512_castps512_ps256(_mm512_permutexvar_ps(order,one)));
    double sum=0;
    for (float v : partials) sum+=v;
#endif

#if defined(LLMCPU_FA_SOFTMAX_EXPORT)
    *result=sum;
    return 1;
#else
    static const bool logged=[] {
        if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr,"llmcpu tiled attention softmax AVX-512\n");
        return true;
    }();
    (void)logged;
    return sum;
#endif
}
