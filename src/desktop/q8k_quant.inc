// Included by dispatch.cpp. Keep the linked x86 entry
// available for stock comparisons, rare inputs and unusual FP settings.
extern "C" void quantize_row_q8_K(const float *, void *, int64_t);
extern "C" void stock_q8k_quant(const float *, void *, int64_t);
#ifndef LLMCPU_TEST_AVX2_ONLY
extern "C" int llmcpu_quant8k_512(int, block_q8_K *, const float *);
#endif

namespace llmcpu_q8k {
template<bool Signed>
static inline uint32_t horizontal_max(__m256i v) {
    const auto max = [](__m128i a, __m128i b) {
        return Signed ? _mm_max_epi32(a,b) : _mm_max_epu32(a,b);
    };
    auto h = max(_mm256_castsi256_si128(v),_mm256_extracti128_si256(v,1));
    h = max(h,_mm_shuffle_epi32(h,0x4e));
    h = max(h,_mm_shuffle_epi32(h,0xb1));
    return uint32_t(_mm_cvtsi128_si32(h));
}

static inline bool prepare(const float * x, block_q8_K & y) {
    // The signed maximum of the original bits prefers positive values,
    // the unsigned maximum prefers negative values. Within either sign,
    // magnitude increases monotonically. If only one sign occurs both
    // reductions pick the same peak. NaNs win their own sign's reduction.
    const auto load = [&](int j) { return _mm256_castps_si256(_mm256_loadu_ps(x+j)); };
    auto a=load(0), b=load(8), c=a, d=b;
    for (int j=16; j<256; j+=16) {
        const auto u=load(j), v=load(j+8);
        a=_mm256_max_epi32(a,u);
        b=_mm256_max_epi32(b,v);
        c=_mm256_max_epu32(c,u);
        d=_mm256_max_epu32(d,v);
    }
    const auto p=horizontal_max<true>(_mm256_max_epi32(a,b));
    const auto n=horizontal_max<false>(_mm256_max_epu32(c,d));
    uint32_t peak=(p&0x7fffffffu) >= (n&0x7fffffffu) ? p : n;
    const auto mag=peak&0x7fffffffu;
    if (!mag) {
        y.d=0.f;
        std::memset(y.qs,0,sizeof y.qs); // GGML leaves bsums untouched.
        return true;
    }
    // Nonfinite inputs and tiny peaks that could overflow the reciprocal.
    if (mag<0x03800000u || mag>=0x7f800000u) return false;
    if ((p^n)==0x80000000u) {
        // Opposite peaks have equal magnitude. Use the sign of the
        // first matching element, even when both signs share a vector.
        for (int i=0; i<256; i+=8) {
            const auto bits=load(i);
            const auto abs_bits=_mm256_and_si256(bits,_mm256_set1_epi32(0x7fffffff));
            const auto hit=_mm256_cmpeq_epi32(abs_bits,_mm256_set1_epi32(int(mag)));
            const int mask=_mm256_movemask_ps(_mm256_castsi256_ps(hit));
            if (mask) {
                const int signs=_mm256_movemask_ps(_mm256_castsi256_ps(bits));
                peak=(signs&(mask&-mask)) ? n : p;
                break;
            }
        }
    }
    float value;
    std::memcpy(&value,&peak,sizeof value);
    const auto factor = _mm_div_ss(_mm_set_ss(-127.f),_mm_set_ss(value));
    const auto scale = _mm256_broadcastss_ps(factor);
    _mm_store_ss(&y.d,_mm_div_ss(_mm_set_ss(1.f),factor));

    // With peak scaling the rounded product is in [-127,127], so the
    // saturating packs also preserve the reference's upper clamp.
    const auto round = [&](int j) {
        return _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x+j),scale));
    };
    const auto encode = [&](int j) {
        const auto lo=_mm256_packs_epi32(round(j),round(j+8));
        const auto hi=_mm256_packs_epi32(round(j+16),round(j+24));
        const auto packed=_mm256_packs_epi16(lo,hi);
        const auto ordered=_mm256_permutevar8x32_epi32(packed,_mm256_setr_epi32(0,4,1,5,2,6,3,7));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(y.qs+j),ordered);
        // Before permutation, four bytes of each 8-value group are in
        // each half. Sum those halves last to get contiguous 16-code sums.
        return _mm256_maddubs_epi16(_mm256_set1_epi8(1),packed);
    };
    for (int j=0; j<256; j+=128) {
        const auto ab=_mm256_hadd_epi16(encode(j),encode(j+32));
        const auto cd=_mm256_hadd_epi16(encode(j+64),encode(j+96));
        const auto all=_mm256_hadd_epi16(ab,cd);
        const auto sums=_mm_add_epi16(_mm256_castsi256_si128(all),_mm256_extracti128_si256(all,1));
        _mm_storeu_si128(reinterpret_cast<__m128i *>(y.bsums+j/16),sums);
    }
    return true;
}

static int avx2(int blocks, block_q8_K * y, const float * x) {
    for (int i=0; i<blocks; ++i)
        if (!prepare(x+size_t(i)*256,y[i])) return blocks-i;
    return 0;
}

// GGML's nearest_int adds 2^23 + 2^22 to the rounded product. A compiler
// contracting that multiply-add differs at half-way values. Check the
// linked implementation once, before trusting the separate conversions.
static bool compatible() {
    const unsigned csr = _mm_getcsr();
    alignas(32) float x[256];
    for (int i=0; i<256; ++i) x[i]=(i&1 ? -1.f : 1.f)*0x1.83060cp-7f;
    x[0]=1.f;
    block_q8_K ref{}, test{};
    stock_q8k_quant(x,&ref,256);
    const bool ok=prepare(x,test) && std::memcmp(&ref,&test,sizeof ref)==0;
    _mm_setcsr(csr);
    return ok;
}
} // namespace llmcpu_q8k

extern "C" void quantize_row_q8_K(const float * x, void * output, int64_t k) {
    // CVTPS2DQ matches nearest_int at round-to-nearest. Preserve the
    // reference operation sequence for other modes or unmasked exceptions.
    if (k<256 || k%256 || k/256>INT32_MAX ||
        (_mm_getcsr()&(_MM_ROUND_MASK|_MM_MASK_MASK))!=_MM_MASK_MASK)
        return stock_q8k_quant(x,output,k);
    static const auto kernel=[]() -> int (*)(int,block_q8_K *,const float *) {
        const auto * mode=std::getenv("LLMCPU_Q8K_QUANT");
        const auto * stock=std::getenv("LLMCPU_STOCK");
        const bool trace=std::getenv("LLMCPU_TRACE")!=nullptr;
        if ((stock && !std::strcmp(stock,"1")) ||
            (mode && std::strcmp(mode,"1") && std::strcmp(mode,"256")) || !llmcpu_q8k::compatible()) {
            if (trace) std::fprintf(stderr,"llmcpu Q8_K quantize stock\n");
            return nullptr;
        }
#ifndef LLMCPU_TEST_AVX2_ONLY
        if (llmcpu_avx512() && (!mode || std::strcmp(mode,"256"))) {
            if (trace) std::fprintf(stderr,"llmcpu Q8_K quantize AVX-512 VNNI\n");
            return llmcpu_quant8k_512;
        }
#endif
        if (trace) std::fprintf(stderr,"llmcpu Q8_K quantize AVX2\n");
        return llmcpu_q8k::avx2;
    }();
    if (!kernel) return stock_q8k_quant(x,output,k);
    auto * y=static_cast<block_q8_K *>(output);
    int blocks=int(k/256);
    while (blocks) {
        const int left=kernel(blocks,y,x);
        if (!left) return;
        const int done=blocks-left;
        stock_q8k_quant(x+size_t(done)*256,y+done,256);
        x+=size_t(done+1)*256;
        y+=done+1;
        blocks=left-1;
    }
}
