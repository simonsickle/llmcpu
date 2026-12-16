// Mapped 176-byte GGUF Q5_K, with the same packed scales and Q8_K
// panel layout as Q4_K. The extra 32 bytes supply the high bit plane.
static_assert(sizeof(block_q5_K)==176 && offsetof(block_q5_K,scales)==4 &&
              offsetof(block_q5_K,qh)==16 && offsetof(block_q5_K,qs)==48);
extern "C" {
void stock_q5raw(int, float *, size_t, const void *, size_t, const void *, size_t, int);
q4raw_dot_fn llmcpu_q5raw_avx2_split, llmcpu_q5raw_avx2_fma;
q4raw_strip_fn llmcpu_q5raw_strip_avx2_split, llmcpu_q5raw_strip_avx2_fma;
#ifndef LLMCPU_TEST_AVX2_ONLY
q4raw_dot_fn llmcpu_q5raw_vnni_split, llmcpu_q5raw_vnni_fma;
q4raw_strip_fn llmcpu_q5raw_strip_vnni_split, llmcpu_q5raw_strip_vnni_fma;
q4raw_dot_fn llmcpu_q5raw_512_split, llmcpu_q5raw_512_fma;
q4raw_dot_fn llmcpu_q5raw_prepared_512_split, llmcpu_q5raw_prepared_512_fma;
q4raw_strip_fn llmcpu_q5raw4_512_split, llmcpu_q5raw4_512_fma;
#define LLMCPU_Q5ROWS_DECL(n) q4raw_dot_fn llmcpu_q5rows_split_##n, llmcpu_q5rows_fma_##n
LLMCPU_Q5ROWS_DECL(2);
LLMCPU_Q5ROWS_DECL(3);
LLMCPU_Q5ROWS_DECL(4);
LLMCPU_Q5ROWS_DECL(5);
LLMCPU_Q5ROWS_DECL(6);
LLMCPU_Q5ROWS_DECL(7);
LLMCPU_Q5ROWS_DECL(8);
#undef LLMCPU_Q5ROWS_DECL
#endif
}

namespace {
struct RawQ5 {
    q4raw_dot_fn * dot;
    q4raw_strip_fn * strip;
    q4raw_dot_fn * prepared;
    q4raw_dot_fn * const * panel;
    q4raw_strip_fn * four=nullptr;
};

static const char * raw_q5_isa() {
    return llmcpu_avx512() ? "AVX-512 VNNI" : llmcpu_vnni() ? "AVX-VNNI" : "AVX2";
}

static RawQ5 raw_q5_kernels() {
    const char * flag=std::getenv("LLMCPU_RAW_Q5");
    if ((flag && std::strcmp(flag,"1")) || !enabled("Q5_K_raw",llmcpu_vnni())) return {};

    // The linked x86 reference updates one scalar with a C multiply-add.
    // Probe its contraction at round-to-nearest. For -3 + 3*(1+2^-23)
    // a fused update returns 3*2^-23, a split update rounds to 4*2^-23.
    // Always restore the caller's status flags, masks and rounding mode.
    block_q5_K w[2]{};
    block_q8_K x[2]{};
    const uint16_t unit=0x3c00;
    for (int i=0; i<2; ++i) {
        std::memcpy(reinterpret_cast<char *>(w+i)+2,&unit,sizeof(unit));
        w[i].scales[4]=1;
        x[i].qs[0]=3;
        x[i].bsums[0]=3;
    }
    x[0].d=1.f;
    x[1].d=-0x1.000002p0f;
    float result;
    const unsigned saved=_mm_getcsr();
    _mm_setcsr(0x1f80);
    stock_q5raw(2*QK_K,&result,0,w,0,x,0,1);
    _mm_setcsr(saved);
    uint32_t bits;
    std::memcpy(&bits,&result,sizeof(bits));
    const bool fused=bits==0x34c00000;
    if (!fused && bits!=0x35000000) return {};
    if (std::getenv("LLMCPU_TRACE"))
        std::fprintf(stderr,"llmcpu Q5_K raw minimum %s\n",fused ? "fused" : "split");
#ifndef LLMCPU_TEST_AVX2_ONLY
    if (llmcpu_avx512()) {
        static q4raw_dot_fn * const split[] = {
            llmcpu_q5rows_split_2, llmcpu_q5rows_split_3, llmcpu_q5rows_split_4, llmcpu_q5rows_split_5,
            llmcpu_q5rows_split_6, llmcpu_q5rows_split_7, llmcpu_q5rows_split_8};
        static q4raw_dot_fn * const fma[] = {
            llmcpu_q5rows_fma_2, llmcpu_q5rows_fma_3, llmcpu_q5rows_fma_4, llmcpu_q5rows_fma_5,
            llmcpu_q5rows_fma_6, llmcpu_q5rows_fma_7, llmcpu_q5rows_fma_8};
        const char * mode=std::getenv("LLMCPU_Q5_GEMV4");
        const bool four=mode && !std::strcmp(mode,"1") && !std::getenv("LLMCPU_NO_PAIRS") &&
                        !std::getenv("LLMCPU_NO_SGEMM");
        return {fused ? llmcpu_q5raw_512_fma : llmcpu_q5raw_512_split, nullptr,
                fused ? llmcpu_q5raw_prepared_512_fma : llmcpu_q5raw_prepared_512_split,
                fused ? fma : split,
                four ? (fused ? llmcpu_q5raw4_512_fma : llmcpu_q5raw4_512_split) : nullptr};
    }
    if (llmcpu_vnni())
        return {fused ? llmcpu_q5raw_vnni_fma : llmcpu_q5raw_vnni_split,
                fused ? llmcpu_q5raw_strip_vnni_fma : llmcpu_q5raw_strip_vnni_split, nullptr, nullptr};
#endif
    return {fused ? llmcpu_q5raw_avx2_fma : llmcpu_q5raw_avx2_split,
            fused ? llmcpu_q5raw_strip_avx2_fma : llmcpu_q5raw_strip_avx2_split, nullptr, nullptr};
}

static const RawQ5 & raw_q5() {
    static const RawQ5 kernels=raw_q5_kernels();
    return kernels;
}

static bool raw_q5_rows(int64_t width, const char * weights, size_t stride, int64_t rows,
                        const llmcpu_row * vectors, int count, bool dense_one) {
    const auto & k=raw_q5();
    const int blocks=int(width/QK_K);
    if (!k.dot || rows<8 || rows>INT32_MAX || blocks<1 || size_t(blocks)>sizeof(row_panel)/288 ||
        stride<size_t(blocks)*sizeof(block_q5_K) || size_t(rows)>SIZE_MAX/stride) return false;
#ifndef LLMCPU_TEST_AVX2_ONLY
    if (k.panel && llmcpu_q4rows512(blocks,weights,stride,rows,vectors,count,row_panel,k.panel)) return true;
#else
    (void)dense_one;
#endif
    static const bool trace=std::getenv("LLMCPU_TRACE") &&
        std::fprintf(stderr,"llmcpu Q5_K raw GEMV %s\n",raw_q5_isa());
    (void)trace;
    for (int j=0; j<count; ++j) {
#ifndef LLMCPU_TEST_AVX2_ONLY
        if (k.prepared) {
            llmcpu_q4raw_prep_512(blocks,row_panel,vectors[j].input);
            // Share the prepared input across four contiguous row streams.
            // Reuse it for any remaining rows on the single-dot path.
            int64_t i=0;
            if (k.four && dense_one && count==1 && stride==size_t(blocks)*sizeof(block_q5_K)) {
                i=rows/4*4;
                k.four(blocks,vectors[j].output,weights,row_panel,int(i),stride);
                static const bool wide=std::getenv("LLMCPU_TRACE") &&
                    std::fprintf(stderr,"llmcpu Q5_K dense x4 AVX-512 VNNI\n");
                (void)wide;
            }
            for (; i<rows; ++i)
                k.prepared(blocks,vectors[j].output+i,weights+i*stride,row_panel);
            continue;
        }
#endif
        llmcpu_q4raw_prep_avx2(blocks,row_panel,vectors[j].input);
        k.strip(blocks,vectors[j].output,weights,row_panel,int(rows),stride);
    }
    return true;
}
} // namespace

extern "C" void ggml_vec_dot_q5_K_q8_K(int n, float * s, size_t bs, const void * w, size_t bx,
                                       const void * a, size_t by, int nrc) {
    if (nrc==1 && n>0 && !(n%QK_K)) {
        if (const auto dot=raw_q5().dot) {
            static const bool trace=std::getenv("LLMCPU_TRACE") &&
                std::fprintf(stderr,"llmcpu Q5_K raw dot %s\n",raw_q5_isa());
            (void)trace;
            dot(n/QK_K,s,w,a);
            return;
        }
    }
    static const bool trace=std::getenv("LLMCPU_TRACE") &&
        std::fprintf(stderr,"llmcpu Q5_K raw stock\n");
    (void)trace;
    stock_q5raw(n,s,bs,w,bx,a,by,nrc);
}
