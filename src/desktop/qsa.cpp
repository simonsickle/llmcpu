#include "qsa.hpp"
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>

extern "C" {
bool llmcpu_use_f32();
int llmcpu_qsa_safe(int, const float *);
void llmcpu_qsa_ids(int, int32_t *);
void llmcpu_qsa_mask(int, float *, const ggml_fp16_t *);
}

namespace llmcpu::qsa {
int mode() {
    static const int active=[] {
        const char * flag=std::getenv("LLMCPU_QSA");
        const char * stock=std::getenv("LLMCPU_STOCK");
        if (!flag || flag[0]<'1' || flag[0]>'3' || flag[1] ||
                !stock || std::strcmp(stock,"0") || !llmcpu_use_f32()) return 0;
        return flag[0]-'0';
    }();
    return active;
}

int64_t compact(int64_t original, int64_t pools, int64_t top, int64_t block,
                int64_t group, int64_t tail) {
    const auto tight=extent(pools,top,block,group,tail);
    if (tight>=original) return original;
    static const bool traced=[] {
        if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr,"llmcpu QSA compact pool union\n");
        return true;
    }();
    (void)traced;
    return tight;
}

// In b13171 these operators have no parameters. Both tags are private
// to this build. A callback, training, other models and ordinary top-k
// selections never receive them.
void tag(ggml_tensor * indices, ggml_tensor * scores, int level) {
    if (level < 2 || indices->op!=GGML_OP_TOP_K || scores->op!=GGML_OP_LIGHTNING_INDEXER ||
            indices->src[0]!=scores || indices->ne[0]!=scores->ne[0] ||
            scores->ne[0]<1 || scores->ne[0]>INT_MAX || indices->op_params[0] || scores->op_params[0])
        return;
    indices->op_params[0]=full_set;
    if (level>=3) scores->op_params[0]=mask_only;
}

void natural(int32_t * dst, int count) {
    if (count>=8) llmcpu_qsa_ids(count/8,dst);
    std::iota(dst+(count&~7),dst+count,count&~7);
    static const bool traced=[] {
        if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr,"llmcpu QSA full pool set\n");
        return true;
    }();
    (void)traced;
}

namespace {
bool bounded(const float * x, int n) {
    if (n>=8 && !llmcpu_qsa_safe(n/8,x)) return false;
    for (int i=n&~7; i<n; ++i) {
        uint32_t bits;
        std::memcpy(&bits,x+i,sizeof bits);
        if ((bits&0x7fffffff)>0x4e800000) return false; // 2^30
    }
    return true;
}
} // namespace

// When every pool fits, the two consumers use a score only as
// (score > -infinity). Widening the original mask gives the same test
// provided the pre-mask scores are finite. For 4 heads of 128 values,
// |q|, |k| and |w| <= 2^30 keep the dot products below 2^68 and the
// weighted sum below 2^101, including roundoff. A finite half mask
// cannot overflow that addition. Nonfinite mask values retain their
// classification. Check the worker's complete slice before writing it.
bool support(ggml_tensor * dst, int first, int end) {
    const auto * q=dst->src[0], * k=dst->src[1], * w=dst->src[2], * m=dst->src[3];
    if (dst->op!=GGML_OP_LIGHTNING_INDEXER || dst->op_params[0]!=mask_only ||
            !q || !k || !w || !m || dst->type!=GGML_TYPE_F32 || q->type!=GGML_TYPE_F32 ||
            k->type!=GGML_TYPE_F32 || w->type!=GGML_TYPE_F32 || m->type!=GGML_TYPE_F16 ||
            first<0 || end<=first || end>dst->ne[0] || dst->ne[3]!=1 || dst->ne[2]!=1 ||
            dst->ne[1]<1 || dst->ne[1]>INT_MAX/512 || dst->ne[0]>INT_MAX/128 ||
            !ggml_is_contiguous(q) || !ggml_is_contiguous(k) || !ggml_is_contiguous(w) ||
            !ggml_is_contiguous(m) || !ggml_is_contiguous(dst) ||
            q->ne[0]!=128 || q->ne[1]!=4 || q->ne[2]!=dst->ne[1] || q->ne[3]!=1 ||
            k->ne[0]!=128 || k->ne[1]!=1 || k->ne[2]!=dst->ne[0] || k->ne[3]!=1 ||
            !ggml_are_same_shape(m,dst) || w->ne[0]!=4 || w->ne[1]!=dst->ne[1] ||
            w->ne[2]!=1 || w->ne[3]!=1) return false;

    const int tokens=int(dst->ne[1]), n=end-first;
    if (!bounded(static_cast<const float *>(k->data)+128*first,128*n) ||
        !bounded(static_cast<const float *>(q->data),512*tokens) ||
        !bounded(static_cast<const float *>(w->data),4*tokens)) return false;
    for (int t=0; t<tokens; ++t) {
        const auto offset=int64_t(t)*dst->ne[0]+first;
        const auto * in=static_cast<const ggml_fp16_t *>(m->data)+offset;
        auto * out=static_cast<float *>(dst->data)+offset;
        if (n>=8) llmcpu_qsa_mask(n/8,out,in);
        for (int i=n&~7; i<n; ++i) out[i]=ggml_fp16_to_fp32(in[i]);
    }
    static const bool traced=[] {
        if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr,"llmcpu QSA bounded mask F16C\n");
        return true;
    }();
    (void)traced;
    return true;
}
} // namespace llmcpu::qsa
