// Included after grouped_attention.inc in the private b13171 CPU operator.
// Tiled prompt attention multiplies packed FP32 panels. Widen independent
// outputs and preserve the order of every dot product, including its seed.
#include "fa512_external.h"

namespace {
namespace fa512 {
using mask_kind=llmcpu_fa512_mask_kind;

// ggml-cpu-impl.h derives FMA and F16C from /arch:AVX2 on MSVC.
// Keep the same reference accumulation as the portable x64 build.
#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__) && !defined(__AVX512F__) && \
    !defined(__FAST_MATH__) && !defined(_M_FP_FAST) && !defined(LLMCPU_TEST_AVX2_ONLY) && \
    (defined(LLMCPU_FA512_EXTERNAL) || (defined(__linux__) && defined(__x86_64__) && \
    (defined(__GNUC__) || defined(__clang__)) && !defined(LLMCPU_KV512_EXTERNAL)))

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

bool masking() {
    static const bool requested=[] {
        const char * value=std::getenv("LLMCPU_FA512_MASK");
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

void trace_mask() {
    static const bool logged=[] {
        if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr,"llmcpu tiled attention mask AVX-512\n");
        return true;
    }();
    (void)logged;
}

void trace_pack() {
    static const bool logged=[] {
        if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr,"llmcpu tiled attention K pack AVX-512\n");
        return true;
    }();
    (void)logged;
}

#if defined(LLMCPU_FA512_EXTERNAL)
bool max_requested() { return false; }
uint64_t max_rows(float *, const float *, int) { return 0; }

inline mask_kind classify(const char * src, size_t stride, int rows) {
    const auto kind=static_cast<mask_kind>(
        llmcpu_fa512_classify(src,stride,rows,static_cast<int>(0xfc00fc00u)));
    if (kind!=mask_kind::mixed) trace_mask();
    return kind;
}

inline void pack(float * dst, const char * src, size_t stride) {
    llmcpu_fa512_pack(dst,src,stride);
    trace_pack();
}

bool softmax_enabled() { return false; }
ggml_float softmax(float *, float) { GGML_ABORT("Unavailable attention kernel"); }

template<int K, int N>
inline void gemm(float * dst, const float * left, const float * right, int rows) {
    static_assert((K==128 && N==64) || (K==64 && N==128),"Unexpected attention layout");
    trace();
    if constexpr (K==128) llmcpu_fa512_scores(dst,left,right,rows);
    else llmcpu_fa512_values(dst,left,right,rows);
}
#else
#define LLMCPU_FA_ENTRY __attribute__((noinline))
#include "fa512_math.inc"
#include "fa512_softmax.inc"
#undef LLMCPU_FA_ENTRY
#undef LLMCPU_FA_TARGET

#include "fa512_max.inc"

bool max_requested() {
    static const bool requested=[] {
        const char * value=std::getenv("LLMCPU_FA512_MAX");
        return value && !std::strcmp(value,"1");
    }();
    return requested;
}

uint64_t max_rows(float * dst, const float * src, int rows) {
    const auto valid=maxima(dst,src,rows);
    if (valid) {
        static const bool logged=[] {
            if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr,"llmcpu tiled attention max AVX-512\n");
            return true;
        }();
        (void)logged;
    }
    return valid;
}
#endif
#else
bool eligible(const ggml_compute_params *, const ggml_tensor *) { return false; }
bool packing() { return false; }
bool masking() { return false; }
mask_kind classify(const char *, size_t, int) { return mask_kind::mixed; }
bool max_requested() { return false; }
uint64_t max_rows(float *, const float *, int) { return 0; }
void pack(float *, const char *, size_t) { GGML_ABORT("Unavailable attention kernel"); }
template<int K, int N>
void gemm(float *, const float *, const float *, int) { GGML_ABORT("Unavailable attention kernel"); }
bool softmax_enabled() { return false; }
ggml_float softmax(float *, float) { GGML_ABORT("Unavailable attention kernel"); }
#endif
} // namespace fa512
} // namespace
