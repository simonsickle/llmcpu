// Included after grouped_attention.inc in the private b13171 CPU operator.
// Tiled prompt attention multiplies packed FP32 panels. Widen independent
// outputs and preserve the order of every dot product, including its seed.
namespace {
namespace fa512 {
#if defined(__linux__) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && \
    defined(__AVX2__) && defined(__FMA__) && defined(__F16C__) && !defined(__AVX512F__) && \
    !defined(__FAST_MATH__) && !defined(LLMCPU_TEST_AVX2_ONLY) && !defined(LLMCPU_KV512_EXTERNAL)

bool eligible(const ggml_compute_params * params, const ggml_tensor * dst) {
    static const bool active=[] {
        const char * value=std::getenv("LLMCPU_FA512");
        return value && !std::strcmp(value,"1") && llmcpu_avx512() && llmcpu_use_f32();
    }();
    if (!active || params->use_ref || params->nth<1 || params->nth>4 ||
            ggml_fa_tile_config::Q!=64 || ggml_fa_tile_config::KV!=64) return false;
    const auto * q=dst->src[0], * k=dst->src[1], * v=dst->src[2], * mask=dst->src[3];
    if (dst->src[4] || dst->src[5] || dst->src[6] || dst->src[7] ||
            dst->type!=GGML_TYPE_F32 || q->type!=GGML_TYPE_F32 ||
            k->type!=GGML_TYPE_F16 || v->type!=GGML_TYPE_F16 ||
            q->ne[0]!=128 || k->ne[0]!=128 || v->ne[0]!=128 ||
            q->ne[1]<64 || q->ne[1]>k->ne[1] || k->ne[1]>8192 ||
            k->ne[1]%64 || k->ne[1]!=v->ne[1] ||
            (q->ne[2]!=16 && q->ne[2]!=32) || k->ne[2]!=8 || v->ne[2]!=8 ||
            q->ne[3]!=1 || k->ne[3]!=1 || v->ne[3]!=1 ||
            !mask || !mask->data || mask->type!=GGML_TYPE_F16 || mask->nb[0]!=2 ||
            mask->ne[0]<k->ne[1] || mask->ne[1]<q->ne[1] || mask->ne[2]!=1 || mask->ne[3]!=1)
        return false;
    float options[3];
    std::memcpy(options,dst->op_params,sizeof(options));
    return std::isfinite(options[0]) && options[0]>0 && options[1]==0 && options[2]==0;
}

bool packing() {
    static const bool requested=[] {
        const char * value=std::getenv("LLMCPU_FA512_PACK");
        return value && !std::strcmp(value,"1");
    }();
    return requested;
}

void trace() {
    static const bool logged=[] {
        if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr,"llmcpu tiled attention AVX-512\n");
        return true;
    }();
    (void)logged;
}

#if defined(__clang__) && __clang_major__>=19
#define LLMCPU_FA_TARGET __attribute__((target("avx512f,fma,evex512")))
#else
#define LLMCPU_FA_TARGET __attribute__((target("avx512f,fma")))
#endif

LLMCPU_FA_TARGET inline __m512 widen(const char * p) {
    // b13171 uses a lookup table here. Match its exception-free reads
    // even for signaling NaNs and preserve the sign of both zeros.
    const auto h=_mm256_loadu_si256(reinterpret_cast<const __m256i *>(p));
    return _mm512_cvt_roundph_ps(h,_MM_FROUND_NO_EXC);
}

// Write the original K_f32[128][64] panel in 16 by 16 squares. The
// original mask check runs first, so empty tiles still skip the load.
LLMCPU_FA_TARGET __attribute__((noinline))
void pack(float * __restrict dst, const char * __restrict src, size_t stride) {
    for (int t=0; t<64; t+=16) {
        for (int k=0; k<128; k+=16) {
            __m512 group[16];
            // Transpose four rows within each 128-bit lane. group[i+j]
            // contains coordinates j, j+4, j+8 and j+12 of rows i..i+3.
            #pragma GCC unroll 4
            for (int i=0; i<16; i+=4) {
                const char * p=src+(t+i)*stride+2*k;
                const auto a=widen(p), b=widen(p+stride);
                const auto c=widen(p+2*stride), d=widen(p+3*stride);
                const auto ab0=_mm512_unpacklo_ps(a,b), ab1=_mm512_unpackhi_ps(a,b);
                const auto cd0=_mm512_unpacklo_ps(c,d), cd1=_mm512_unpackhi_ps(c,d);
                group[i  ]=_mm512_shuffle_ps(ab0,cd0,0x44);
                group[i+1]=_mm512_shuffle_ps(ab0,cd0,0xee);
                group[i+2]=_mm512_shuffle_ps(ab1,cd1,0x44);
                group[i+3]=_mm512_shuffle_ps(ab1,cd1,0xee);
            }
            // Exchange whole lanes, first across pairs of four-row
            // groups and then across both halves of the square.
            #pragma GCC unroll 4
            for (int j=0; j<4; ++j) {
                const auto a=_mm512_shuffle_f32x4(group[j],group[j+4],0x88);
                const auto b=_mm512_shuffle_f32x4(group[j],group[j+4],0xdd);
                const auto c=_mm512_shuffle_f32x4(group[j+8],group[j+12],0x88);
                const auto d=_mm512_shuffle_f32x4(group[j+8],group[j+12],0xdd);
                float * out=dst+(k+j)*64+t;
                _mm512_storeu_ps(out,      _mm512_shuffle_f32x4(a,c,0x88));
                _mm512_storeu_ps(out+4*64, _mm512_shuffle_f32x4(b,d,0x88));
                _mm512_storeu_ps(out+8*64, _mm512_shuffle_f32x4(a,c,0xdd));
                _mm512_storeu_ps(out+12*64,_mm512_shuffle_f32x4(b,d,0xdd));
            }
        }
    }
    static const bool logged=[] {
        if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr,"llmcpu tiled attention K pack AVX-512\n");
        return true;
    }();
    (void)logged;
}

// Six rows use 24 accumulators. Each of the four right-hand vectors is
// shared across the rows. The b13171 AVX2 kernel also performs one FMA
// per input coordinate, in ascending order with no horizontal sum.
template<int Rows, int K, int N>
LLMCPU_FA_TARGET __attribute__((always_inline)) inline
void block(float * __restrict dst, const float * __restrict left, const float * __restrict right) {
    __m512 a[Rows], b[Rows], c[Rows], d[Rows];
    #pragma GCC unroll 6
    for (int i=0; i<Rows; ++i) {
        a[i]=_mm512_loadu_ps(dst+i*N);
        b[i]=_mm512_loadu_ps(dst+i*N+16);
        c[i]=_mm512_loadu_ps(dst+i*N+32);
        d[i]=_mm512_loadu_ps(dst+i*N+48);
    }
    for (int k=0; k<K; ++k) {
        const auto u=_mm512_loadu_ps(right+k*N);
        const auto v=_mm512_loadu_ps(right+k*N+16);
        const auto w=_mm512_loadu_ps(right+k*N+32);
        const auto x=_mm512_loadu_ps(right+k*N+48);
        #pragma GCC unroll 6
        for (int i=0; i<Rows; ++i) {
            const auto p=_mm512_set1_ps(left[i*K+k]);
            a[i]=_mm512_fmadd_ps(u,p,a[i]);
            b[i]=_mm512_fmadd_ps(v,p,b[i]);
            c[i]=_mm512_fmadd_ps(w,p,c[i]);
            d[i]=_mm512_fmadd_ps(x,p,d[i]);
        }
    }
    #pragma GCC unroll 6
    for (int i=0; i<Rows; ++i) {
        _mm512_storeu_ps(dst+i*N,a[i]);
        _mm512_storeu_ps(dst+i*N+16,b[i]);
        _mm512_storeu_ps(dst+i*N+32,c[i]);
        _mm512_storeu_ps(dst+i*N+48,d[i]);
    }
}

template<int K, int N>
LLMCPU_FA_TARGET __attribute__((noinline))
void gemm(float * __restrict dst, const float * __restrict left, const float * __restrict right, int rows) {
    static_assert((K==128 && N==64) || (K==64 && N==128),"Unexpected attention layout");
    trace();
    // Head and worker boundaries can split a tile. Padded query rows
    // never contribute to a valid row, even in the softmax step.
    for (int j=0; j<N; j+=64) {
        int i=0;
        for (; i+6<=rows; i+=6) block<6,K,N>(dst+i*N+j,left+i*K,right+j);
        if (i+4<=rows) {
            block<4,K,N>(dst+i*N+j,left+i*K,right+j);
            i+=4;
        }
        if (i+2<=rows) {
            block<2,K,N>(dst+i*N+j,left+i*K,right+j);
            i+=2;
        }
        if (i<rows) block<1,K,N>(dst+i*N+j,left+i*K,right+j);
    }
}
#undef LLMCPU_FA_TARGET
#else
bool eligible(const ggml_compute_params *, const ggml_tensor *) { return false; }
bool packing() { return false; }
void pack(float *, const char *, size_t) { GGML_ABORT("Unavailable attention kernel"); }
template<int K, int N>
void gemm(float *, const float *, const float *, int) { GGML_ABORT("Unavailable attention kernel"); }
#endif
} // namespace fa512
} // namespace
