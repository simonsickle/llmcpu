// The pinned Linux x86-64 reader exposes the original GGUF as CPU_Mapped.
// Never mix the packed expert arithmetic with this one-slot reference.
static bool mapped_gpt_oss(const llama_context * ctx) {
#if defined(__linux__) && defined(__x86_64__)
    const auto & m=ctx->get_model();
    const auto & h=m.hparams;
    const auto & p=ctx->get_cparams();
    if (!option("LLMCPU_SLOT_OSS","1") || !option("LLMCPU_DEMAND","1") ||
        !option("LLMCPU_INDEPENDENT","kv") || std::getenv("LLMCPU_PREFETCH") ||
        std::getenv("LLMCPU_SLOT_DENSE") || std::getenv("LLMCPU_NO_MXFP4") ||
        std::getenv("LLMCPU_NO_PAIRS") || std::getenv("LLMCPU_NO_SGEMM") ||
        std::getenv("LLMCPU_VNNI") || std::getenv("LLMCPU_AVX512") ||
        !__builtin_cpu_supports("avx512vnni") || !__builtin_cpu_supports("avx512bw") ||
        m.arch!=LLM_ARCH_OPENAI_MOE || m.ftype()!=LLAMA_FTYPE_MOSTLY_MXFP4_MOE ||
        m.load_mode()!=LLAMA_LOAD_MODE_MMAP || h.n_layer()!=24 || m.layers.size()!=24 ||
        h.n_embd!=2880 || h.n_expert!=32 || m.vocab.n_tokens()!=201088 ||
        h.n_swa!=128 || h.swa_type!=LLAMA_SWA_TYPE_STANDARD || h.attn_soft_cap ||
        h.f_max_alibi_bias!=0 || m.output_b || p.n_ctx_seq!=256 || !p.flash_attn ||
        option("LLMCPU_GROUPED_KV","1")) return false;

    // Both caches must give each slot its own 256-column stream. Below
    // the split-KV threshold, singletons and shared queries use one chunk.
    const auto * caches=dynamic_cast<const llama_kv_cache_iswa *>(ctx->get_memory());
    if (!caches) return false;
    for (const auto * kv : {caches->get_base(),caches->get_swa()})
        if (!kv || kv->type_k()!=GGML_TYPE_F16 || kv->type_v()!=GGML_TYPE_F16 ||
            kv->get_n_stream()!=p.n_seq_max || kv->get_size()!=256) return false;

    auto original=[](const ggml_tensor * t, ggml_type type, int n0, int n1=1, int n2=1) {
        return t && t->type==type && t->buffer && !t->view_src && ggml_is_contiguous(t) &&
               !std::strcmp(ggml_backend_buffer_name(t->buffer),"CPU_Mapped") &&
               t->ne[0]==n0 && t->ne[1]==n1 && t->ne[2]==n2 && t->ne[3]==1;
    };
    if (!original(m.output,GGML_TYPE_Q8_0,2880,201088) ||
        !original(m.tok_embd,GGML_TYPE_Q8_0,2880,201088)) return false;
    for (uint32_t i=0; i<24; ++i) {
        const auto & l=m.layers[i];
        if (h.n_head(i)!=64 || h.n_head_kv(i)!=8 || h.n_embd_head_k(i)!=64 ||
            h.n_embd_head_v(i)!=64 || h.n_rot(i)!=64 || h.is_swa(i)!=(i%2==0) ||
            h.n_ff_exp(i)!=2880 || h.n_expert_used(i)!=4 || l.wqkv || l.wqkv_b ||
            !original(l.wq,GGML_TYPE_Q8_0,2880,4096) || !original(l.wq_b,GGML_TYPE_F32,4096) ||
            !original(l.wk,GGML_TYPE_Q8_0,2880,512) || !original(l.wk_b,GGML_TYPE_F32,512) ||
            !original(l.wv,GGML_TYPE_Q8_0,2880,512) || !original(l.wv_b,GGML_TYPE_F32,512) ||
            !original(l.wo,GGML_TYPE_Q8_0,4096,2880) || !original(l.wo_b,GGML_TYPE_F32,2880) ||
            !original(l.attn_sinks,GGML_TYPE_F32,64) ||
            !original(l.ffn_gate_inp,GGML_TYPE_F32,2880,32) ||
            !original(l.ffn_gate_inp_b,GGML_TYPE_F32,32)) return false;
        for (const auto * w : {l.ffn_gate_exps,l.ffn_up_exps,l.ffn_down_exps})
            if (!original(w,GGML_TYPE_MXFP4,2880,2880,32)) return false;
        for (const auto * b : {l.ffn_gate_exps_b,l.ffn_up_exps_b,l.ffn_down_exps_b})
            if (!original(b,GGML_TYPE_F32,2880,32)) return false;
    }
    return true;
#else
    (void)ctx;
    return false;
#endif
}
