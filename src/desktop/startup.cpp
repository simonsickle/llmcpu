#include "common.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>

void llmcpu_prepare_series(llama_context * ctx);

// The pinned server normally runs a two-token graph to determine whether
// a sequence can be rolled back. An independent, non-speculative request
// has no prior context. Skip the graph only for known cache types, and
// clear the same memory the original check would leave empty.
common_context_seq_rm_type llmcpu_can_seq_rm(llama_context * ctx) {
    llmcpu_prepare_series(ctx);
    const char * skip = std::getenv("LLMCPU_INDEPENDENT");
    const auto * model = llama_get_model(ctx);
    char arch[32]{};
    if (!skip || !llama_get_memory(ctx) || llama_n_rs_seq(ctx) ||
        llama_model_meta_val_str(model, "general.architecture", arch, sizeof arch) <= 0)
        return common_context_can_seq_rm(ctx);
    // b13171's ordinary llama_kv_cache::seq_rm always returns true.
    // GPT-OSS's interleaved sliding window calls it for both caches.
    // Do not infer this from model filenames, which users can change.
    if (!std::strcmp(skip,"kv") && !llama_model_is_hybrid(model) && !llama_model_is_recurrent(model) &&
        !llama_model_has_encoder(model) &&
        (!std::strcmp(arch,"qwen2") || !std::strcmp(arch,"qwen3") ||
         !std::strcmp(arch,"granitemoe") || !std::strcmp(arch,"gpt-oss"))) {
        llama_memory_clear(llama_get_memory(ctx),true);
        if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr,"llmcpu %s partial rollback, no probe\n",arch);
        return COMMON_CONTEXT_SEQ_RM_TYPE_PART;
    }
    if (std::strcmp(skip,"1") || !llama_model_is_hybrid(model) ||
        (std::strcmp(arch, "qwen35") && std::strcmp(arch, "qwen4exp") && std::strcmp(arch, "inkling2_loop")))
        return common_context_can_seq_rm(ctx);
    llama_memory_clear(llama_get_memory(ctx), true);
    if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr, "llmcpu hybrid full rollback, no probe\n");
    return COMMON_CONTEXT_SEQ_RM_TYPE_FULL;
}
