// Q4_0 and Q5_0 share grouped dot products and differ in their high bits.
// The CPU-repacked Q4_0x8 path has a separate reduction and gate.
static_assert(QK4_0==32 && sizeof(block_q4_0)==18 && offsetof(block_q4_0,qs)==2);
static_assert(QK5_0==32 && sizeof(block_q5_0)==22 && offsetof(block_q5_0,qh)==2 && offsetof(block_q5_0,qs)==6);
extern "C" {
using q40raw_fn = void(int, float *, const void *, const void *, size_t);
q40raw_fn llmcpu_q40raw_avx2, llmcpu_q50raw_avx2;
#ifndef LLMCPU_TEST_AVX2_ONLY
q40raw_fn llmcpu_q40raw_vnni, llmcpu_q40raw_512;
q40raw_fn llmcpu_q50raw_vnni;
#endif
}
extern "C" bool llmcpu_use_q40raw() {
    static const bool use=[] {
        const char * flag=std::getenv("LLMCPU_RAW_Q40");
        if (flag && !std::strcmp(flag,"0") && std::getenv("LLMCPU_TRACE"))
            std::fprintf(stderr,"llmcpu Q4_0 raw stock\n");
        return (!flag || !std::strcmp(flag,"1")) && !std::getenv("LLMCPU_NO_SGEMM") &&
            !std::getenv("LLMCPU_NO_PAIRS") && enabled("Q4_0_raw",llmcpu_vnni());
    }();
    return use;
}

extern "C" bool llmcpu_use_q50raw() {
    static const bool use=[] {
        const char * flag=std::getenv("LLMCPU_RAW_Q50");
        const char * stream=std::getenv("LLMCPU_STREAM_ROWS");
        // Keep the existing eight-row kernel on full-width AVX-512.
        return (!flag || !std::strcmp(flag,"1")) && !llmcpu_avx512() && !std::getenv("LLMCPU_NO_SGEMM") &&
            !std::getenv("LLMCPU_NO_PAIRS") && !std::getenv("LLMCPU_NO_GROUPS") &&
            !std::getenv("LLMCPU_NO_OFFSETS") && (!stream || !(std::atoi(stream)&2)) &&
            enabled("Q5_0_raw",llmcpu_vnni());
    }();
    return use;
}

// For Q4_0 and Q5_0, dot(code-z,x) = dot(code,x) - z*sum(x).
// Build the signed corrections once per GGML row strip. Reject -128
// before any output write because the stock VPSIGNB negation wraps.
template<bool Five>
static bool raw_strip(int64_t width, const char * weights, size_t stride,
                      const void * input, float * out, int64_t rows) {
    constexpr size_t bytes=Five ? sizeof(block_q5_0) : sizeof(block_q4_0);
    if (width<128 || width%32 || width>int64_t(sizeof(row_panel)/68)*32 ||
        !weights || !input || !out || rows<4 || rows>INT32_MAX ||
        stride<size_t(width/32)*bytes || size_t(rows)>SIZE_MAX/stride ||
        !(Five ? llmcpu_use_q50raw() : llmcpu_use_q40raw())) return false;
    const auto * x=static_cast<const char *>(input);
    const int blocks=int(width/32);
    __m256i bad=_mm256_setzero_si256();
    for (int i=0; i<blocks; ++i) {
        const char * p=x+i*sizeof(block_q8_0);
        const auto codes=_mm256_loadu_si256(reinterpret_cast<const __m256i *>(p+2));
        bad=_mm256_or_si256(bad,_mm256_cmpeq_epi8(codes,_mm256_set1_epi8(-128)));
        const auto pairs=_mm256_maddubs_epi16(_mm256_set1_epi8(Five ? 16 : 8),codes);
        const auto correction=_mm256_madd_epi16(pairs,_mm256_set1_epi16(-1));
        auto * dest=reinterpret_cast<__m256i *>(row_panel+64*i);
        _mm256_store_si256(dest,codes);
        _mm256_store_si256(dest+1,correction);
        uint16_t half;
        std::memcpy(&half,p,sizeof(half));
        const float scale=_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(half)));
        std::memcpy(row_panel+64*blocks+4*i,&scale,sizeof(scale));
    }
    if (_mm256_movemask_epi8(bad)) return false;
    static const auto kernel=[] {
#ifndef LLMCPU_TEST_AVX2_ONLY
        if (!Five && llmcpu_avx512()) return llmcpu_q40raw_512;
        if (llmcpu_vnni()) return Five ? llmcpu_q50raw_vnni : llmcpu_q40raw_vnni;
#endif
        return Five ? llmcpu_q50raw_avx2 : llmcpu_q40raw_avx2;
    }();
    static const bool trace=std::getenv("LLMCPU_TRACE") &&
        std::fprintf(stderr,"llmcpu Q%d_0 raw GEMV %s\n",Five ? 5 : 4,
                     llmcpu_avx512() ? "AVX-512 VNNI" : llmcpu_vnni() ? "AVX-VNNI" : "AVX2");
    (void)trace;
    const int full=int(rows)&~3;
    // Keep four sequential weight streams within the original work
    // ticket. Each result returns to its own row in that quarter.
    const int groups=full/4;
    for (int i=0; i<groups; ++i) {
        float values[4];
        kernel(blocks,values,weights+i*stride,row_panel,groups*stride);
        for (int j=0; j<4; ++j) out[i+j*groups]=values[j];
    }
    if (full<rows) {
        const auto dot=Five ? stock_q5 : ggml_get_type_traits_cpu(GGML_TYPE_Q4_0)->vec_dot;
        for (int i=full; i<rows; ++i)
            dot(int(width),out+i,0,weights+i*stride,0,input,0,1);
    }
    return true;
}

extern "C" bool llmcpu_q40raw_strip(int64_t width, const char * weights, size_t stride,
                                     const void * input, float * out, int64_t rows) {
    return raw_strip<false>(width,weights,stride,input,out,rows);
}

extern "C" bool llmcpu_q50raw_strip(int64_t width, const char * weights, size_t stride,
                                     const void * input, float * out, int64_t rows) {
    return raw_strip<true>(width,weights,stride,input,out,rows);
}
