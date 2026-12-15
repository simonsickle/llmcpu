#include "slots.hpp"
#include "llama-kv-cache.h"
namespace llmcpu_slots {
// Only the requested Q4_K_M model can opt in. Check the actual projections
// once at slot creation. A file type alone does not describe every matrix.
static bool dense_qwen(const llama_context * ctx) {
    const auto & m=ctx->get_model();
    const auto & h=m.hparams;
    const bool q25=m.arch==LLM_ARCH_QWEN2 && option("LLMCPU_SLOT_DENSE","qwen2.5-1.5b") &&
                   h.n_layer()==28 && h.n_embd==1536;
    const bool q3=m.arch==LLM_ARCH_QWEN3 && option("LLMCPU_SLOT_DENSE","qwen3-4b") &&
                  h.n_layer()==36 && h.n_embd==2560;
    if (!(q25 || q3) || h.n_expert || m.ftype()!=LLAMA_FTYPE_MOSTLY_Q4_K_M ||
        m.layers.size()!=h.n_layer() || m.vocab.n_tokens()!=151936 || m.output_b ||
        !m.output || m.output->type!=GGML_TYPE_Q6_K) return false;
    const auto & p=ctx->get_cparams();
    const auto * kv=dynamic_cast<const llama_kv_cache *>(ctx->get_memory());
    if (!p.flash_attn || !kv || kv->type_k()!=GGML_TYPE_F16 || kv->type_v()!=GGML_TYPE_F16 ||
        kv->get_n_stream()!=p.n_seq_max || kv->get_size()!=p.n_ctx_seq ||
        option("LLMCPU_GROUPED_KV","1")) return false;
    for (uint32_t i=0; i<h.n_layer(); ++i) {
        const auto & l=m.layers[i];
        if (h.n_head(i)!=(q25 ? 12u : 32u) || h.n_head_kv(i)!=(q25 ? 2u : 8u) ||
            h.n_embd_head_k(i)!=128 || h.n_embd_head_v(i)!=128 ||
            h.n_ff(i)!=(q25 ? 8960u : 9728u) || l.wqkv) return false;
        // Keep four output rows per worker even at the narrower K/V heads.
        for (const auto * w : {l.wq,l.wk,l.wv,l.wo,l.ffn_gate,l.ffn_up,l.ffn_down})
            if (!w || (w->type!=GGML_TYPE_Q4_K && w->type!=GGML_TYPE_Q6_K) ||
                w->ne[1]<4LL*p.n_threads) return false;
    }
    return true;
}

policy supported(const llama_context * ctx) {
    const policy requested=option("LLMCPU_SLOT_POLICY","exact") ? exact :
                           option("LLMCPU_SLOT_POLICY","serial") ? serial : native;
    if (requested==native) return native;
    const auto & p=ctx->get_cparams();
    const auto & m=ctx->get_model();
    if (m.n_gpu_layers() || p.ctx_type!=LLAMA_CONTEXT_TYPE_DEFAULT || p.training ||
        p.embeddings || p.embeddings_nextn || !p.causal_attn || p.kv_unified || p.kv_quantized ||
        (p.n_seq_max!=2 && p.n_seq_max!=4) || (p.n_ctx_seq!=256 && p.n_ctx_seq!=512) ||
        p.n_outputs_max_per_seq!=1 || p.n_ubatch!=p.n_ctx_seq || p.n_batch<p.n_seq_max*p.n_ctx_seq ||
        p.moe_random_routing) return native;
    const bool qwen=m.arch==LLM_ARCH_QWEN3 && m.hparams.n_layer()==28 && m.hparams.n_embd==1024 &&
                    m.hparams.n_expert==0 && m.ftype()==LLAMA_FTYPE_MOSTLY_Q8_0;
    const bool granite=m.arch==LLM_ARCH_GRANITE_MOE && m.hparams.n_layer()==24 &&
                       m.hparams.n_embd==1024 && m.hparams.n_expert==32 &&
                       m.ftype()==LLAMA_FTYPE_MOSTLY_Q4_K_M;
    if (!(qwen || granite || dense_qwen(ctx)) || !worker_layout(p.n_threads,p.n_threads_batch,granite,
            std::getenv("LLMCPU_NO_F32")!=nullptr)) return native;
    return requested;
}

// The server owns eligibility. Bind the explicitly-rendered window only
// while llama_process is executing, including if unwinding after failure.
struct active_rows {
    const llama_context * owner=nullptr;
    int count=0;
};
static thread_local active_rows active;
int32_t process(llama_context * ctx, llama_batch_ext * batch, int count) {
    struct restore {
        active_rows previous;
        ~restore() { active=previous; }
    } guard{active};
    active={ctx,count};
    return llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch);
}
} // namespace llmcpu_slots
