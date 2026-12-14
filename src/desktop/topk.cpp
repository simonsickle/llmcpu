// Top-k for the two gated MoE targets and the CPU prediction heads.
// Selecting from a subset is valid only when every needed comparison
// is strict. Ties can carry a library-specific order into later FMAs.
#include "topk.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>

extern "C" bool llmcpu_use_f32();
extern "C" int llmcpu_top_candidates(int, const float *, int32_t *, int);

namespace {
struct Higher {
    const float * scores;
    bool operator()(int32_t a, int32_t b) const { return scores[a] > scores[b]; }
};

bool enabled() {
    static const bool use = [] {
        const auto * flag = std::getenv("LLMCPU_TOP_K");
        return flag && !std::strcmp(flag,"1") && llmcpu_use_f32();
    }();
    return use;
}

void choose_experts(ggml_tensor * dst, int ith, int nth, void *) {
    const ggml_tensor * scores = dst->src[0];
    const int n = int(scores->ne[0]);
    const int k = int(dst->ne[0]);
    for (int64_t i=ith; i<ggml_nrows(scores); i+=nth) {
        const auto * x = static_cast<const float *>(scores->data)+i*n;
        auto * out = static_cast<int32_t *>(dst->data)+i*k;
        if (llmcpu_top_unique(x,n,k,out)) {
            static const bool log = [] {
                if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr,"llmcpu expert selection AVX2\n");
                return true;
            }();
            (void) log;
        } else {
            int32_t tmp[256];
            std::iota(tmp,tmp+n,0);
            std::sort(tmp,tmp+n,Higher{x});
            std::copy_n(tmp,k,out);
        }
    }
}
} // namespace

bool llmcpu_top_unique(const float * scores, int n, int k, int32_t * output) {
    if (n<32 || k<1 || k>16) return false;
    // A vocabulary can end inside the last four vectors (DSpark has
    // 200,058 entries). The bound from complete groups still works.
    // There are already k finite rows in the body, so drop only masks.
    const int body=n&~31;
    int32_t ids[128+31];
    int used = llmcpu_top_candidates(body,scores,ids,k);
    if (used<k) return false;
    for (int j=0; j<used; ++j) if (!std::isfinite(scores[ids[j]])) return false;
    for (int j=body; j<n; ++j) {
        if (scores[j]==-INFINITY) continue;
        if (!std::isfinite(scores[j])) return false;
        ids[used++]=j;
    }
    const int needed = std::min(k+1,used);
    std::partial_sort(ids,ids+needed,ids+used,Higher{scores});
    // A tie anywhere in the selected prefix or across its boundary
    // takes the original algorithm with the full sequence of indices.
    for (int j=1; j<needed; ++j) if (scores[ids[j-1]]==scores[ids[j]]) return false;
    std::copy_n(ids,k,output);
    return true;
}

bool llmcpu_top_backend(const float * scores, int64_t n, int k, int32_t * output) {
    if (k!=10 || n<4096 || n>1048576 || !enabled() ||
        !llmcpu_top_unique(scores,int(n),k,output)) return false;
    // b13171 deliberately transposes the first two for unordered TOP_K.
    std::swap(output[0],output[1]);
    static const bool log = [] {
        if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr,"llmcpu draft selection AVX2\n");
        return true;
    }();
    (void) log;
    return true;
}

ggml_tensor * llmcpu_expert_ids(ggml_context * ctx, ggml_tensor * x, int k) {
    if (k!=8 || (x->ne[0]!=128 && x->ne[0]!=256) || x->type!=GGML_TYPE_F32 ||
        !ggml_is_matrix(x) || !ggml_is_contiguous(x) || !enabled())
        return ggml_argsort_top_k(ctx,x,k);
    // The caller takes the first k entries, and never consumes the other
    // scores' order. Keep a view to preserve the graph's naming callback.
    ggml_tensor * inputs[] = {x};
    auto * ids = ggml_custom_4d(ctx,GGML_TYPE_I32,k,x->ne[1],1,1,inputs,1,choose_experts,
                                x->ne[1] == 1 ? 1 : GGML_N_TASKS_MAX,nullptr);
    return ggml_view_2d(ctx,ids,k,x->ne[1],ids->nb[1],0);
}
