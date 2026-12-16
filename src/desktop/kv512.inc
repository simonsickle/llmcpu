// Included beside the grouped attention kernels. b13171 dot products in
// this build use four eight-lane FP32 accumulators and mixed FP16/FP32 FMA.
namespace kv512 {
constexpr int width=128;

#if (defined(__GNUC__) || defined(__clang__)) && defined(__AVX2__) && defined(__F16C__) && \
    defined(__FMA__) && !defined(__AVX512F__) && !defined(LLMCPU_TEST_AVX2_ONLY)
bool eligible(const ggml_compute_params * params, const ggml_tensor * dst) {
    static const bool active=[] {
        const char * value=std::getenv("LLMCPU_KV512");
        return value && !std::strcmp(value,"1") && llmcpu_avx512() && llmcpu_use_f32();
    }();
    if (!active || params->use_ref || params->nth<1 || params->nth>4) return false;
    const auto * q=dst->src[0], * k=dst->src[1], * v=dst->src[2], * mask=dst->src[3];
    if (dst->src[4] || dst->src[5] || dst->src[6] || dst->src[7] ||
            q->ne[0]!=width || q->ne[1]!=1 || q->ne[2]!=16 || q->ne[3]!=1 ||
            k->ne[0]!=width || k->ne[2]!=8 || k->ne[1]<=2048 || k->ne[1]>8192 ||
            v->ne[1]!=k->ne[1] || dst->type!=GGML_TYPE_F32 ||
            !mask || !mask->data || mask->type!=GGML_TYPE_F16 || mask->nb[0]!=2 ||
            mask->ne[0]<k->ne[1] || mask->ne[1]<1 || mask->ne[2]!=1 || mask->ne[3]!=1)
        return false;
    // Tensor lengths can include padded cells. Require a visible key after
    // the first 2048 positions and an ordinary, uncapped attention score.
    float cap;
    std::memcpy(&cap,dst->op_params+2,sizeof(cap));
    const auto * positions=static_cast<const ggml_fp16_t *>(mask->data);
    if (cap!=0.f || positions[2048]!=0) return false;
    if (k->ne[1]<=4096) return true;

    // Padding alone must not activate the extended range. Use the same
    // positive-zero visibility check at the second boundary as at the first.
    static const bool extended=[] {
        const char * value=std::getenv("LLMCPU_KV512_LONG");
        return value && !std::strcmp(value,"1");
    }();
    return extended && positions[4096]==0;
}

// Called only for an otherwise eligible split. K and V are separate views.
bool prefetch(const ggml_tensor * dst) {
    static const bool requested=[] {
        const char * value=std::getenv("LLMCPU_KV512_PREFETCH");
        return value && !std::strcmp(value,"1");
    }();
    return requested && dst->src[1]->nb[1]==2048 && dst->src[2]->nb[1]==2048;
}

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
LLMCPU_ATTN_TARGET __attribute__((noinline))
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
LLMCPU_ATTN_TARGET __attribute__((noinline))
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
#undef LLMCPU_ATTN_TARGET
#else
bool eligible(const ggml_compute_params *, const ggml_tensor *) { return false; }
bool prefetch(const ggml_tensor *) { return false; }
template<bool hints=false>
void scores(int, float *, const char *, const float *, size_t) { GGML_ABORT("Unavailable KV kernel"); }
template<bool hints=false>
void values(int, float *, const kv_step *) { GGML_ABORT("Unavailable KV kernel"); }
#endif
} // namespace kv512
