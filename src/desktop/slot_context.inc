#include "slots.hpp"
namespace llmcpu_slots {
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
    if (!(qwen || granite) || !worker_layout(p.n_threads,p.n_threads_batch,granite,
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
