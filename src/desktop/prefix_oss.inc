#include "llama-kv-cache-iswa.h"

namespace llmcpu_slots {
// Only the single mapped GPT-OSS 20B layout, with its original attention ring.
bool prefix_oss(const llama_context * ctx) {
    const auto & m=ctx->get_model();
    const auto & h=m.hparams;
    const auto & p=ctx->get_cparams();
    if (!option("LLMCPU_PREFIX_OSS","gpt-oss-20b") || !option("LLMCPU_INDEPENDENT","kv") ||
        std::getenv("LLMCPU_PREFIX_DENSE") || std::getenv("LLMCPU_PREFIX_BANKS") ||
        std::getenv("LLMCPU_SLOT_POLICY") || std::getenv("LLMCPU_SLOT_DENSE") ||
        std::getenv("LLMCPU_SLOT_OSS") || std::getenv("LLMCPU_GROUPED_KV") ||
        m.arch!=LLM_ARCH_OPENAI_MOE || m.ftype()!=LLAMA_FTYPE_MOSTLY_MXFP4_MOE ||
        m.n_gpu_layers() || m.load_mode()!=LLAMA_LOAD_MODE_MMAP ||
        h.n_layer()!=24 || m.layers.size()!=24 || h.n_embd!=2880 || h.n_expert!=32 ||
        m.vocab.n_tokens()!=201088 || h.n_swa!=128 || h.swa_type!=LLAMA_SWA_TYPE_STANDARD ||
        h.attn_soft_cap || h.f_max_alibi_bias!=0 || m.output_b ||
        p.ctx_type!=LLAMA_CONTEXT_TYPE_DEFAULT || p.training || p.embeddings || p.embeddings_nextn ||
        !p.flash_attn || !p.causal_attn || p.kv_unified || p.kv_quantized || p.moe_random_routing ||
        p.n_seq_max!=1 || p.n_ctx_seq!=2048 || p.n_ubatch!=256 || p.n_batch!=2048 ||
        p.n_outputs_max_per_seq!=1 ||
        !worker_layout(p.n_threads,p.n_threads_batch,true,std::getenv("LLMCPU_NO_F32")!=nullptr)) return false;

    const auto * caches=dynamic_cast<const llama_kv_cache_iswa *>(ctx->get_memory());
    if (!caches) return false;
    const auto * base=caches->get_base();
    const auto * ring=caches->get_swa();
    if (!base || !ring || base->get_size()!=2048 || ring->get_size()!=512) return false;
    for (const auto * kv : {base,ring})
        if (kv->get_n_stream()!=1 || kv->type_k()!=GGML_TYPE_F16 || kv->type_v()!=GGML_TYPE_F16)
            return false;

    const auto files=m.get_mappings();
    if (files.size()!=1 || !files[0].addr || files[0].size!=12109566624ULL) return false;
    const auto & path=files[0].path;
    const auto slash=path.find_last_of("/\\");
    if (path.compare(slash==std::string::npos ? 0 : slash+1,std::string::npos,
                     "gpt-oss-20b-MXFP4.gguf")) return false;
    const auto mapped=[&](const ggml_tensor * t, ggml_type type, int n0, int n1, int n2=1) {
        if (!t || !t->data || t->view_src || t->type!=type || !ggml_is_contiguous(t) ||
            t->ne[0]!=n0 || t->ne[1]!=n1 || t->ne[2]!=n2 || t->ne[3]!=1) return false;
        const uintptr_t start=reinterpret_cast<uintptr_t>(files[0].addr);
        const uintptr_t addr=reinterpret_cast<uintptr_t>(t->data);
        return addr>=start && addr-start<files[0].size && ggml_nbytes(t)<=files[0].size-(addr-start);
    };
    if (!mapped(m.output,GGML_TYPE_Q8_0,2880,201088) ||
        !mapped(m.tok_embd,GGML_TYPE_Q8_0,2880,201088)) return false;
    for (uint32_t i=0; i<24; ++i) {
        const auto & l=m.layers[i];
        if (h.n_head(i)!=64 || h.n_head_kv(i)!=8 || h.n_embd_head_k(i)!=64 ||
            h.n_embd_head_v(i)!=64 || h.n_rot(i)!=64 || h.is_swa(i)!=(i%2==0) ||
            h.n_ff_exp(i)!=2880 || h.n_expert_used(i)!=4 || l.wqkv || l.wqkv_b ||
            !mapped(l.wq,GGML_TYPE_Q8_0,2880,4096) || !mapped(l.wk,GGML_TYPE_Q8_0,2880,512) ||
            !mapped(l.wv,GGML_TYPE_Q8_0,2880,512) || !mapped(l.wo,GGML_TYPE_Q8_0,4096,2880) ||
            !mapped(l.ffn_gate_inp,GGML_TYPE_F32,2880,32)) return false;
        for (const auto * w : {l.ffn_gate_exps,l.ffn_up_exps,l.ffn_down_exps})
            if (!mapped(w,GGML_TYPE_MXFP4,2880,2880,32)) return false;
    }
    return true;
}

// Check both stores in physical order. A valid rewind must leave at
// least 'keep' consecutive positions at the end of the retained ring.
static bool oss_rewind_layout(const llama_context * ctx, int cut, int total, int keep) {
    if (!ctx || cut<256 || cut%256 || total<=cut || total>2048 || total-cut>512-keep) return false;
    const auto * caches=dynamic_cast<const llama_kv_cache_iswa *>(ctx->get_memory());
    if (!caches) return false;
    for (const auto * kv : {caches->get_base(),caches->get_swa()}) {
        const auto & cells=kv->get_cells(0);
        const int first=cells.seq_pos_min(0);
        const int size=kv->get_size();
        if (first<0 || first>(size==512 ? cut-keep : 0) || cells.seq_pos_max(0)!=total-1 ||
            cells.get_used()!=uint32_t(total-first)) return false;
        // Verify the actual batch layout, including prior generated tokens.
        for (int pos=first; pos<total; ++pos)
            if (!cells.seq_has(pos%size,0) || cells.pos_get(pos%size)!=pos) return false;
    }
    return true;
}

// Half a ring from either 256 boundary cannot straddle physical cell
// zero. The surviving half prevents find_slot from resetting a nonzero head.
bool prefix_oss_rewind(const llama_context * ctx, int cut, int total) {
    return oss_rewind_layout(ctx,cut,total,256);
}

bool prefix_oss_extended(const llama_context * ctx, int cut, int total, int prior) {
    if (prior<=cut || prior>total || cut<256 || prior-cut>256) return false;
    // At a multiple of 512, seq_rm frees column zero and the next write
    // must start there. Only the 128-position attention window is needed.
    // Keeping the old prompt's final chunk outside the prefix ensures its
    // own reuse could not have started beyond this cut on an earlier turn.
    return oss_rewind_layout(ctx,cut,total,cut%512==0 ? 128 : 256);
}
} // namespace llmcpu_slots
