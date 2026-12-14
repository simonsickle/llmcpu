#pragma once
#include "llama-graph.h"
#include "screen.hpp"
#include "llama-kv-cache.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

ggml_tensor * llmcpu_projection(ggml_context *, ggml_tensor *, ggml_tensor *);

// Only narrow a speculative head. The target continues to produce and
// verify full logits at every position. Preserve actual token IDs and
// keep a high-ID tail for control tokens. Restrict views to supported CPU
// layouts, aligned to whole repacked row groups.
static ggml_tensor * llmcpu_mtp_head(ggml_context * ctx, const llama_cparams & params,
                                    ggml_tensor * weight, ggml_tensor * input) {
    if (params.ctx_type != LLAMA_CONTEXT_TYPE_MTP || params.training) return nullptr;
    if (auto * result = llmcpu_projection(ctx, weight, input)) return result;
    static const int limit = [] {
        const auto * value = std::getenv("LLMCPU_MTP_VOCAB");
        return value ? std::atoi(value) : 0;
    }();
    const int64_t n = weight->ne[1], tail = 512;
    if (limit < 256 || limit%256 || n%256 || limit >= n-tail || !weight->buffer ||
        (weight->type != GGML_TYPE_Q4_0 && weight->type != GGML_TYPE_Q6_K) ||
        !ggml_is_matrix(weight) || !ggml_is_contiguous(weight) ||
        !ggml_is_matrix(input) || input->ne[1] < 1) return nullptr;
    const auto * buffer = ggml_backend_buffer_name(weight->buffer);
    if (std::strncmp(buffer, "CPU", 3)) return nullptr;
    static const bool traced = [&] {
        if (std::getenv("LLMCPU_TRACE"))
            std::fprintf(stderr, "llmcpu MTP shortlist %d + %d of %d (%s)\n",
                         limit, int(tail), int(n), buffer);
        return true;
    }();
    (void) traced;
    auto project = [&](int64_t start, int64_t rows) {
        auto * view = ggml_view_2d(ctx, weight, weight->ne[0], rows,
                                  weight->nb[1], size_t(start)*weight->nb[1]);
        return ggml_mul_mat(ctx, view, input);
    };
    auto * masked = ggml_fill(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n-limit-tail, input->ne[1]),
                             -INFINITY);
    auto * first = ggml_concat(ctx, project(0, limit), masked, 0);
    return ggml_concat(ctx, first, project(n-tail, tail), 0);
}

// The verified tokens sent back to a one-layer prediction head ask for
// zero output rows. Future proposals need the head's K and V for them,
// while the next input hidden state comes directly from the target.
static bool llmcpu_mtp_catchup(int64_t outputs, const llama_cparams & params) {
    static const bool use = [] {
        const auto * flag = std::getenv("LLMCPU_MTP_KV");
        return flag && flag[0] == '1' && !flag[1];
    }();
    return use && !outputs && params.embeddings_nextn_masked && !params.training &&
           params.ctx_type == LLAMA_CONTEXT_TYPE_MTP;
}

static bool llmcpu_mtp_store(ggml_context * ctx, ggml_cgraph * graph, llm_graph_input_attn_kv * inp,
                            ggml_tensor * k, ggml_tensor * v, int il) {
    const auto * cache = inp->mctx;
    // Qwen4 builds the raw and pooled indexer writes before this point.
    // Cache transforms still need the ordinary attention path.
    if (inp->self_k_rot[il] || inp->self_v_rot[il] || cache->get_k_scale(il) || cache->get_v_scale(il))
        return false;
    ggml_build_forward_expand(graph, cache->cpy_k(ctx, k, inp->get_k_idxs(), il));
    ggml_build_forward_expand(graph, cache->cpy_v(ctx, v, inp->get_v_idxs(), il));
    static const bool traced = [] {
        if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr, "llmcpu MTP KV catch-up\n");
        return true;
    }();
    (void) traced;
    return true;
}
