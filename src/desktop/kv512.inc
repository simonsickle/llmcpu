// Included beside the grouped attention kernels. b13171 dot products in
// this build use four eight-lane FP32 accumulators and mixed FP16/FP32 FMA.
namespace kv512 {
constexpr int width=128;

#if !defined(LLMCPU_TEST_AVX2_ONLY) && defined(__AVX2__) && defined(__F16C__) && \
    defined(__FMA__) && !defined(__AVX512F__) && \
    (defined(LLMCPU_KV512_EXTERNAL) || defined(__GNUC__) || defined(__clang__))
bool eligible(const ggml_compute_params * params, const ggml_tensor * dst) {
    static const bool active=[] {
        const char * value=std::getenv("LLMCPU_KV512");
        return value && !std::strcmp(value,"1") && llmcpu_avx512() && llmcpu_use_f32();
    }();
    if (!active || params->use_ref || params->nth<1 || params->nth>4) return false;
    const auto * q=dst->src[0], * k=dst->src[1], * v=dst->src[2], * mask=dst->src[3];
    // With four queries per KV head the two consecutive pairs visit
    // the same cache rows. Keep the tested three-way split for that layout.
    // Both head layouts share the length and visibility checks below.
    const bool four=q->ne[2]==32 && params->nth==3;
    if (dst->src[4] || dst->src[5] || dst->src[6] || dst->src[7] ||
            q->ne[0]!=width || q->ne[1]!=1 || (q->ne[2]!=16 && !four) || q->ne[3]!=1 ||
            k->ne[0]!=width || k->ne[2]!=8 || k->ne[1]<=1024 || k->ne[1]>8192 ||
            v->ne[1]!=k->ne[1] || dst->type!=GGML_TYPE_F32 ||
            !mask || !mask->data || mask->type!=GGML_TYPE_F16 || mask->nb[0]!=2 ||
            mask->ne[0]<k->ne[1] || mask->ne[1]<1 || mask->ne[2]!=1 || mask->ne[3]!=1)
        return false;
    // Padded cells alone cannot enable a range. Require positive zero
    // at its first mask position and ordinary, uncapped attention.
    float cap;
    std::memcpy(&cap,dst->op_params+2,sizeof(cap));
    const auto * positions=static_cast<const ggml_fp16_t *>(mask->data);
    if (k->ne[1]<=2048) {
        static const bool medium=[] {
            const char * value=std::getenv("LLMCPU_KV512_MID");
            return value && !std::strcmp(value,"1");
        }();
        float bias;
        std::memcpy(&bias,dst->op_params+1,sizeof(bias));
        return medium && params->nth==3 && q->ne[2]==16 && bias==0.f && cap==0.f &&
               q->type==GGML_TYPE_F32 && k->type==GGML_TYPE_F16 && v->type==GGML_TYPE_F16 &&
               q->nb[0]==4 && k->nb[0]==2 && v->nb[0]==2 && k->ne[3]==1 && v->ne[3]==1 &&
               v->ne[0]==width && v->ne[2]==8 && positions[1024]==0;
    }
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

#if defined(LLMCPU_KV512_EXTERNAL)
template<bool hints=false>
inline void scores(int n, float * out, const char * k, const float * q, size_t stride) {
    (hints ? llmcpu_kv512_scores_hint : llmcpu_kv512_scores)(n,out,k,q,stride);
}

template<bool hints=false>
inline void values(int n, float * out, const kv_step * steps) {
    (hints ? llmcpu_kv512_values_hint : llmcpu_kv512_values)(n,out,steps);
}
#else
#define LLMCPU_ATTN_ENTRY __attribute__((noinline))
#include "kv512_math.inc"
#undef LLMCPU_ATTN_ENTRY
#undef LLMCPU_ATTN_TARGET
#endif
#else
bool eligible(const ggml_compute_params *, const ggml_tensor *) { return false; }
bool prefetch(const ggml_tensor *) { return false; }
template<bool hints=false>
void scores(int, float *, const char *, const float *, size_t) { GGML_ABORT("Unavailable KV kernel"); }
template<bool hints=false>
void values(int, float *, const kv_step *) { GGML_ABORT("Unavailable KV kernel"); }
#endif
} // namespace kv512
