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

// Mapped Q4_0 and Q5_0 prompt, AVX2 and 256-bit VNNI. The SGEMM build must have
// the same fused multiplier and half conversion as the kernels below.
template<bool Five>
static bool raw_prompt256_enabled() {
#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__) && defined(GGML_USE_LLAMAFILE) && GGML_USE_LLAMAFILE
    static const bool use=[] {
        const char * flag=std::getenv(Five ? "LLMCPU_Q50_PROMPT_256" : "LLMCPU_Q40_PROMPT_256");
        if constexpr (Five) {
            // Use AVX2 and checked EVEX-256 by default. A VEX-only
            // processor may explicitly opt in to the portable strip.
            const bool selected=flag ? !std::strcmp(flag,"1") : !llmcpu_vnni() || vector_width==256;
            return selected && llmcpu_use_q50raw() && !llmcpu_ordered_enabled(GGML_TYPE_Q5_0,false);
        }
        return (!flag || !std::strcmp(flag,"1")) && !llmcpu_avx512() && llmcpu_use_q40raw() &&
               !std::getenv("LLMCPU_NO_GROUPS") && !std::getenv("LLMCPU_NO_OFFSETS");
    }();
    return use;
#else
    return false;
#endif
}

extern "C" bool llmcpu_use_q40_prompt256() { return raw_prompt256_enabled<false>(); }
extern "C" bool llmcpu_use_q50_prompt256() { return raw_prompt256_enabled<true>(); }

extern "C" {
using q40n_fn = void(int, float *, const void *, const void *, int, size_t);
q40n_fn llmcpu_q40n4_avx2, llmcpu_q40n8_avx2;
q40n_fn llmcpu_q50n4_avx2, llmcpu_q50n8_avx2;
#ifndef LLMCPU_TEST_AVX2_ONLY
q40n_fn llmcpu_q40n4_vnni, llmcpu_q40n8_vnni;
q40n_fn llmcpu_q50n4_vnni, llmcpu_q50n8_vnni;
#endif
}

// Four 32-byte Q8_0 inputs, optional 4x32-byte integer corrections,
// and four FP32 scales repeated in both 128-bit halves. Duplicate only
// the final valid input for a short group. No padding is read or written.
template<bool Compact, int Groups, int Zero=8>
static bool q40n_prepare(int blocks, const llmcpu_row * v, int count) {
    constexpr int size=Compact ? 160 : 288;
    static_assert(sizeof(row_panel)>=2*(Compact ? 448 : 256)*size);
    const char * src[4*Groups];
    for (int j=0; j<4*Groups; ++j) src[j]=v[std::min(j,count-1)].input;
    auto bad=_mm256_setzero_si256();
    for (int i=0; i<blocks; ++i) for (int g=0; g<Groups; ++g) {
        auto * dst=row_panel+size*(i*Groups+g);
        uint16_t halves[4];
        for (int t=0; t<4; ++t) {
            const char * p=src[4*g+t]+i*sizeof(block_q8_0);
            std::memcpy(halves+t,p,2);
            const auto x=_mm256_loadu_si256(reinterpret_cast<const __m256i *>(p+2));
            bad=_mm256_min_epi8(bad,x);
            const auto codes=Compact ? _mm256_xor_si256(x,_mm256_set1_epi8(-128)) : x;
            _mm256_store_si256(reinterpret_cast<__m256i *>(dst+32*t),codes);
            if constexpr (!Compact) {
                const auto pair=_mm256_maddubs_epi16(_mm256_set1_epi8(Zero),x);
                const auto correction=_mm256_madd_epi16(pair,_mm256_set1_epi16(-1));
                _mm256_store_si256(reinterpret_cast<__m256i *>(dst+128+32*t),correction);
            }
        }
        const auto d=_mm_cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(halves)));
        _mm256_store_ps(reinterpret_cast<float *>(dst+size-32),_mm256_set_m128(d,d));
    }
    // SGEMM's PSIGNB negation wraps on -128. Decline before any store.
    return !_mm256_movemask_epi8(_mm256_cmpeq_epi8(bad,_mm256_set1_epi8(-128)));
}

template<bool Five, int Groups>
static bool q40n_strip(int blocks, const char * w, size_t stride, int rows, const llmcpu_row * v, int count) {
    auto kernel=Five ? (Groups==2 ? llmcpu_q50n8_avx2 : llmcpu_q50n4_avx2) :
                     Groups==2 ? llmcpu_q40n8_avx2 : llmcpu_q40n4_avx2;
#ifndef LLMCPU_TEST_AVX2_ONLY
    if (llmcpu_vnni()) {
        if (!q40n_prepare<true,Groups>(blocks,v,count)) return false;
        kernel=Five ? (Groups==2 ? llmcpu_q50n8_vnni : llmcpu_q50n4_vnni) :
                    Groups==2 ? llmcpu_q40n8_vnni : llmcpu_q40n4_vnni;
    } else
#endif
    if (!q40n_prepare<false,Groups,Five ? 16 : 8>(blocks,v,count)) return false;
    constexpr int width=4*Groups;
    alignas(32) float scores[32*width];
    for (int r=0; r<rows; r+=32) {
        const int n=std::min(rows-r,32);
        kernel(blocks,scores,w+r*stride,row_panel,n,stride);
        for (int j=0; j<count; ++j)
            for (int i=0; i<n; ++i) v[j].output[r+i]=scores[i*width+j];
    }
    return true;
}

#ifndef LLMCPU_TEST_AVX2_ONLY
extern "C" void llmcpu_q40n_3x8_vl(int,float *,const void *,const void *,int,size_t);

// Each YMM contains the same four activation positions from eight tokens.
// The signed-byte offset is removed independently in every such quartet.
static bool q40n_transpose8(int blocks, unsigned char * dst, const llmcpu_row * v) {
    auto bad=_mm256_setzero_si256();
    auto flip=_mm256_set1_epi8(-128);
    for (int i=0; i<blocks; ++i,dst+=288) {
        __m256i q[8];
        uint16_t d[8];
        for (int t=0; t<8; ++t) {
            const auto * p=v[t].input+34*i;
            std::memcpy(d+t,p,2);
            auto x=_mm256_loadu_si256(reinterpret_cast<const __m256i *>(p+2));
            bad=_mm256_min_epi8(bad,x);
            q[t]=_mm256_xor_si256(x,flip);
        }
        for (int t=0; t<8; t+=4) {
            auto a=_mm256_unpacklo_epi32(q[t],q[t+1]);
            auto b=_mm256_unpackhi_epi32(q[t],q[t+1]);
            auto c=_mm256_unpacklo_epi32(q[t+2],q[t+3]);
            auto e=_mm256_unpackhi_epi32(q[t+2],q[t+3]);
            q[t]=_mm256_unpacklo_epi64(a,c);
            q[t+1]=_mm256_unpackhi_epi64(a,c);
            q[t+2]=_mm256_unpacklo_epi64(b,e);
            q[t+3]=_mm256_unpackhi_epi64(b,e);
        }
        for (int t=0; t<4; ++t) {
            auto * p=reinterpret_cast<__m256i *>(dst+32*t);
            _mm256_store_si256(p,_mm256_permute2x128_si256(q[t],q[t+4],0x20));
            _mm256_store_si256(p+4,_mm256_permute2x128_si256(q[t],q[t+4],0x31));
        }
        auto scales=_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(d)));
        _mm256_store_ps(reinterpret_cast<float *>(dst+256),scales);
    }
    return !_mm256_movemask_epi8(_mm256_cmpeq_epi8(bad,flip));
}

// Keep three complete decoded rows in the remaining worker-local storage.
// Each quartet starts with -128*sum(W). VCVTDQ2PS is exact including +0.
template<bool Five>
static void q40n_pack3(int blocks, unsigned char * dst, const char * w, size_t stride) {
    for (int i=0; i<blocks; ++i,dst+=208) {
        uint16_t d[4]={};
        for (int r=0; r<3; ++r) {
            constexpr int size=Five ? sizeof(block_q5_0) : sizeof(block_q4_0);
            const auto * p=w+stride*r+size*i;
            std::memcpy(d+r,p,2);
            auto u=_mm_loadu_si128(reinterpret_cast<const __m128i *>(p+size-16));
            auto codes=_mm256_set_m128i(_mm_srli_epi16(u,4),u);
            codes=_mm256_and_si256(codes,_mm256_set1_epi8(15));
            if constexpr (Five) {
                // A clear fifth bit sign-extends the corresponding nibble.
                int32_t high;
                std::memcpy(&high,p+2,4);
                const auto index=_mm256_setr_epi64x(0,0x0101010101010101,0x0202020202020202,0x0303030303030303);
                const auto bits=_mm256_set1_epi64x(int64_t(0x8040201008040201ull));
                const auto qh=_mm256_shuffle_epi8(_mm256_set1_epi32(high),index);
                const auto neg=_mm256_cmpeq_epi8(_mm256_and_si256(qh,bits),_mm256_setzero_si256());
                codes=_mm256_or_si256(codes,_mm256_and_si256(neg,_mm256_set1_epi8(-16)));
            } else {
                codes=_mm256_sub_epi8(codes,_mm256_set1_epi8(8));
            }
            auto pairs=_mm256_maddubs_epi16(_mm256_set1_epi8(-128),codes);
            auto correction=_mm256_madd_epi16(pairs,_mm256_set1_epi16(-1));
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst+32*r),codes);
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst+96+32*r),correction);
        }
        auto scales=_mm_cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(d)));
        _mm_store_ps(reinterpret_cast<float *>(dst+192),scales);
    }
}

template<bool Five>
static int q40n_bulk(int blocks, const char * w, size_t stride, int rows, const llmcpu_row * v, int groups) {
    auto * scores=reinterpret_cast<float *>(row_panel+groups*blocks*288);
    auto * packed=row_panel+groups*(288*blocks+32*rows);
    for (int g=0; g<groups; ++g)
        if (!q40n_transpose8(blocks,row_panel+g*blocks*288,v+8*g)) return 0;
    for (int r=0; r<rows; r+=3) {
        // At most two repeated rows, without reading beyond the tensor.
        const int first=std::min(r,rows-3);
        q40n_pack3<Five>(blocks,packed,w+first*stride,stride);
        llmcpu_q40n_3x8_vl(blocks,scores+first*8,packed,row_panel,groups,32*rows);
    }
    for (int g=0; g<groups; ++g) {
        auto * from=scores+g*8*rows;
        for (int j=0; j<8; ++j)
            for (int r=0; r<rows; ++r) v[g*8+j].output[r]=from[r*8+j];
    }
    static const bool trace=std::getenv("LLMCPU_TRACE") &&
        std::fprintf(stderr,"llmcpu Q%d_0 3x8 mapped prompt AVX-512VL\n",Five ? 5 : 4);
    (void)trace;
    return 8*groups;
}
#endif

// Consume a prefix of up to 64 columns, or decline before any output.
// Width is in 32-code blocks, with the original GGUF weight byte pitch.
template<bool Five>
static int raw_prompt256(int blocks, const char * w, size_t stride, int rows, const llmcpu_row * v, int count) {
    constexpr size_t size=Five ? sizeof(block_q5_0) : sizeof(block_q4_0);
    if (blocks<8 || blocks>512 || rows<4 || rows>256 || count<3 || count>64 ||
        !w || !v || stride<size_t(blocks)*size || size_t(rows)>SIZE_MAX/stride ||
        !raw_prompt256_enabled<Five>()) return 0;
    for (int j=0; j<count; ++j) if (!v[j].input || !v[j].output) return 0;
#ifndef LLMCPU_TEST_AVX2_ONLY
    // The 3x8 tile needs 24 EVEX accumulators even on dual-ISA CPUs
    // where ordinary 256-bit VNNI uses VEX. Use the checked width from
    // dispatch.cpp, respecting CPU, OS and process settings.
    if (vector_width==256 && count>=16 && blocks<=256 && rows>=16 && rows<=128) {
        const int groups=std::min(count/8,int((sizeof(row_panel)-208*blocks)/(288*blocks+32*rows)));
        if (groups>=2) return q40n_bulk<Five>(blocks,w,stride,rows,v,groups);
    }
#endif
    const int n=std::min(count,blocks>(llmcpu_vnni() ? 448 : 256) ? 4 : 8);
    const auto strip=n>4 ? q40n_strip<Five,2> : q40n_strip<Five,1>;
    if (!strip(blocks,w,stride,rows,v,n)) return 0;
    static const bool trace=std::getenv("LLMCPU_TRACE") &&
        std::fprintf(stderr,"llmcpu Q%d_0 raw prompt %s\n",Five ? 5 : 4,llmcpu_vnni() ? "AVX-VNNI" : "AVX2-FMA");
    (void)trace;
    return n;
}

extern "C" int llmcpu_q40_prompt256(int blocks, const char * w, size_t stride, int rows,
                                    const llmcpu_row * v, int count) {
    return raw_prompt256<false>(blocks,w,stride,rows,v,count);
}

extern "C" int llmcpu_q50_prompt256(int blocks, const char * w, size_t stride, int rows,
                                    const llmcpu_row * v, int count) {
    return raw_prompt256<true>(blocks,w,stride,rows,v,count);
}
