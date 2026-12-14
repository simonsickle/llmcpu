#include "common.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>

void llmcpu_prepare_series(llama_context * ctx);

// The pinned server normally runs a two-token graph to determine whether
// a sequence can be rolled back. These hybrid models have full rollback
// only unless a recurrent rollback window is configured. Detect them by
// metadata, keeping the original probe for other models and draft modes.
common_context_seq_rm_type llmcpu_can_seq_rm(llama_context * ctx) {
    llmcpu_prepare_series(ctx);
    const char * skip = std::getenv("LLMCPU_INDEPENDENT");
    const auto * model = llama_get_model(ctx);
    char arch[32]{};
    if (!skip || std::strcmp(skip, "1") || !llama_get_memory(ctx) || llama_n_rs_seq(ctx) ||
        !llama_model_is_hybrid(model) ||
        llama_model_meta_val_str(model, "general.architecture", arch, sizeof arch) <= 0 ||
        (std::strcmp(arch, "qwen35") && std::strcmp(arch, "qwen4exp") && std::strcmp(arch, "inkling2_loop")))
        return common_context_can_seq_rm(ctx);
    llama_memory_clear(llama_get_memory(ctx), true);
    if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr, "llmcpu hybrid full rollback, no probe\n");
    return COMMON_CONTEXT_SEQ_RM_TYPE_FULL;
}
