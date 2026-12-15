#pragma once
#include <cstdint>
#include <cstdlib>
#include <cstring>

struct llama_context;
struct llama_batch_ext;

namespace llmcpu_slots {
enum policy { native, serial, exact };

inline bool option(const char * key, const char * expected) {
    const auto * value=std::getenv(key);
    return value && !std::strcmp(value,expected);
}
inline bool trace() {
    static const bool enabled=option("LLMCPU_TEST_IDS","1") && option("LLMCPU_TEST_SLOT_LOGITS","1");
    return enabled;
}
// The smallest Qwen3 Q8_0 projection has 1024 output rows and needs
// four per worker. The 32-row Granite F32 router is stricter: the paired
// and single ordered paths both need two output rows per worker.
inline bool worker_layout(int workers, int prompt_workers, bool granite, bool no_f32) {
    if (workers<1 || workers>256 || workers!=prompt_workers) return false;
    return !granite || (workers<=16 && !no_f32);
}
policy supported(const llama_context * ctx);
int32_t process(llama_context * ctx, llama_batch_ext * batch, int count);

template<class Params>
policy configured(const llama_context * ctx, const Params & p, bool auxiliary) {
    if (!option("LLMCPU_STOCK","0") || !ctx || auxiliary || p.ctx_shift || p.cache_prompt ||
        p.n_ctx_checkpoints || p.cache_ram_mib || p.kv_unified || !p.cont_batching ||
        p.n_gpu_layers!=0 || (p.n_parallel!=2 && p.n_parallel!=4)) return native;
    return supported(ctx);
}

// Keep the upstream render and post_decode indices. Each prompt is a
// separate decode. Only adjacent, independent generation rows share a
// graph. Each sequence gets a singleton at the 512-column KV crossover.
template<class Batch>
int window(const Batch & batch, int off, int limit, policy mode) {
    if (mode==native || limit<=1) return limit;
    const auto & first=batch.tokens[off];
    int n=1;
    if (first.is_prompt) {
        for (; n<limit; ++n) {
            const auto & row=batch.tokens[off+n];
            if (!row.is_prompt || row.id_slot!=first.id_slot) break;
        }
        return n;
    }
    auto early=[](const auto & row) {
        return !row.is_prompt && row.output && row.pos[0]>0 && row.pos[0]<256;
    };
    if (mode==serial || !early(first)) return 1;
    for (; n<limit; ++n) {
        const auto & row=batch.tokens[off+n];
        if (!early(row) || row.id_slot!=first.id_slot+n) break;
    }
    return n;
}
} // namespace llmcpu_slots
