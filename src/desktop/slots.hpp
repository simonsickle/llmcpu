#pragma once
#include <cstdint>
#include "gap_plan.hpp"
#include <cstdlib>
#include <cstring>

struct llama_context;
struct llama_batch_ext;

namespace llmcpu_slots {
enum policy { native, serial, exact, pool8=8 };

inline bool pool_layout(policy mode, uint32_t count, uint32_t ctx) {
    if (mode==pool8) return count==8 && ctx==256;
    return (count==2 || count==4) && (mode==serial || mode==exact) && (ctx==256 || ctx==512);
}

inline bool option(const char * key, const char * expected) {
    const auto * value=std::getenv(key);
    return value && !std::strcmp(value,expected);
}
inline bool allow_gaps() {
    static const bool enabled=option("LLMCPU_SLOT_GAPS","1");
    return enabled;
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
bool prefix_dense(const llama_context * ctx);
bool prefix_oss(const llama_context * ctx);
bool prefix_oss_rewind(const llama_context * ctx, int cut, int total);
bool prefix_oss_extended(const llama_context * ctx, int cut, int total, int prior);
bool partial_qwen(const llama_context * ctx);
bool prefix_slots(const llama_context * ctx);

// A slot is a retained document, not an extra generation worker. Reject
// concurrent tasks and implicit or wrapped IDs before the server selects
// a slot. The JSON Lines client reserves two additional context positions.
template<class Slots, class Task>
bool prefix_request(const Slots & slots, const Task & task) {
    if (slots.size()!=4 || task.id_slot<0 || task.id_slot>=4 || task.is_parent() ||
        task.is_child() || task.n_tokens_shared || task.params.n_cache_reuse ||
        task.params.n_cmpl!=1 || task.params.sampling.temp!=0 ||
        task.params.sampling.backend_sampling || task.params.n_predict<1 ||
        task.n_tokens()<1 || task.n_tokens()>2046-task.params.n_predict) return false;
    for (int i=0; i<4; ++i) {
        const auto & slot=slots[i];
        if (!slot.llmcpu_prefix_slots || slot.id!=i || slot.is_processing()) return false;
    }
    return true;
}

policy supported(const llama_context * ctx);
int32_t process(llama_context * ctx, llama_batch_ext * batch, int count);

template<class Params>
policy configured(const llama_context * ctx, const Params & p, bool auxiliary) {
    if (!option("LLMCPU_STOCK","0") || !ctx || auxiliary || p.ctx_shift || p.cache_prompt ||
        p.n_ctx_checkpoints || p.cache_ram_mib || p.kv_unified || !p.cont_batching ||
        p.n_gpu_layers!=0 || (p.n_parallel!=2 && p.n_parallel!=4 && p.n_parallel!=8)) return native;
    const auto mode=supported(ctx);
    if ((mode==pool8)!=(p.n_parallel==8)) return native;
    return mode;
}

// Keep the upstream render and post_decode indices. Each prompt is a
// separate decode. Only the optional eight-slot path can share a graph
// across gaps. At the 512-column KV crossover each sequence runs alone.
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
    if (mode==pool8 && limit>8) limit=8;
    for (; n<limit; ++n) {
        const auto & row=batch.tokens[off+n];
        if (!early(row)) break;
        if (mode==pool8 && allow_gaps()) {
            if (first.id_slot<0 || row.id_slot>=8 || row.id_slot<=batch.tokens[off+n-1].id_slot) break;
        } else if (row.id_slot!=first.id_slot+n) break;
    }
    return n;
}
} // namespace llmcpu_slots
