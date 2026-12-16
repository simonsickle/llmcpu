# Optional draft-simple prefix reuse for single-sequence text. These
# replacements apply only to the private copy of the pinned server.
string(PREPEND SERVER_TEXT "#include \"${CMAKE_CURRENT_SOURCE_DIR}/simple_kv.hpp\"\n#include \"${LLAMA}/src/llama-vocab.h\"\n")
replace_once(SERVER_TEXT "    bool spec_is_replay = false;" [=[
    bool spec_is_replay = false;
    bool allow_simple_kv = false;
    llmcpu::SimpleKV simple_kv;
]=])
replace_once(SERVER_TEXT "        spec_is_replay = false;" [=[
        spec_is_replay = false;
        simple_kv = {};
]=])
replace_once(SERVER_TEXT "            slot.spec    = spec.get();" [=[
            slot.spec    = spec.get();
            const auto & cfg=params_base.speculative;
            const auto & dr=cfg.draft;
            const auto flag=[](const char * name,const char * value) {
                const char * opt=std::getenv(name);
                return opt && std::strcmp(opt,value)==0;
            };
            if (flag("LLMCPU_SIMPLE_KV","1") && flag("LLMCPU_STOCK","0") && flag("LLMCPU_STABLE","15") &&
                params_base.n_parallel==1 && !params_base.ctx_shift && !params_base.cache_prompt &&
                !params_base.n_ctx_checkpoints && params_base.n_gpu_layers==0 && dr.n_gpu_layers==0 &&
                !mctx && spec && ctx_dft && ctx_dft!=ctx_tgt && model_dft && !cfg.has_synth() &&
                ctx_tgt_seq_rm_type==COMMON_CONTEXT_SEQ_RM_TYPE_PART &&
                ctx_dft_seq_rm_type==COMMON_CONTEXT_SEQ_RM_TYPE_PART &&
                !dr.probabilistic && !dr.backend_sampling && dr.p_min==0 && dr.n_min==1 &&
                dr.n_max>=1 && dr.n_max<=llmcpu::SimpleKV::limit &&
                std::count(cfg.types.begin(),cfg.types.end(),COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE)==1 &&
                std::all_of(cfg.types.begin(),cfg.types.end(),[](auto t) {
                    return t==COMMON_SPECULATIVE_TYPE_NONE || t==COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE;
                })) {
                char tgt[24]{}, dft[24]{};
                slot.allow_simple_kv =
                    llama_model_meta_val_str(model_tgt,"general.architecture",tgt,sizeof tgt)>0 &&
                    llama_model_meta_val_str(model_dft,"general.architecture",dft,sizeof dft)>0 &&
                    !std::strcmp(tgt,dft) && (!std::strcmp(tgt,"qwen2") || !std::strcmp(tgt,"qwen3"));
            }
            if (flag("LLMCPU_SIMPLE_REQUIRED","1")) {
                if (!slot.allow_simple_kv || llama_model_n_params(model_dft)>=llama_model_n_params(model_tgt) ||
                    !llmcpu::simple_vocab(*llama_model_get_vocab(model_tgt),*llama_model_get_vocab(model_dft))) {
                    SRV_ERR("%s", "--draft-model requires a smaller model from the same Qwen2 or Qwen3 family with matching tokenizer and CPU KV support\n");
                    return false;
                }
                std::fprintf(stderr,"llmcpu simple tokenizer verified\n");
            }
]=])
replace_once(SERVER_TEXT "        const auto & ptask = task ? task : task_prev;" [=[
        if (allow_simple_kv && std::getenv("LLMCPU_SIMPLE_REQUIRED")) res["llmcpu_simple_kv"]=true;
        const auto & ptask = task ? task : task_prev;
]=])
replace_once(SERVER_TEXT "                        slot.spec_prompt = slot.prompt.tokens.get_text_tokens();" [=[
                        slot.spec_prompt = slot.prompt.tokens.get_text_tokens();
                        if (slot.allow_simple_kv && slot.id==0 && slot.task->params.sampling.temp==0 &&
                            !slot.task->params.cache_prompt && slot.inp_embd.empty() && slot.lora.empty() &&
                            !slot.spec_is_replay && slot.spec_ckpt.pos_min==0 &&
                            slot.spec_ckpt.pos_max==slot.prompt.tokens.pos_next()-1 &&
                            llama_memory_seq_pos_min(llama_get_memory(ctx_dft),slot.id)==0) {
                            slot.simple_kv.begin(slot.prompt.tokens.pos_next(),
                                llama_memory_seq_pos_max(llama_get_memory(ctx_dft),slot.id),slot.sampled,
                                std::min(n_draft_max,params_base.speculative.draft.n_max));
                        }
]=])
replace_once(SERVER_TEXT [=[            if (ctx_dft) {
                if (use_ckpt_dft) {]=] [=[            const bool retain = slot.simple_kv.width && slot.simple_kv.stage(
                draft,llama_memory_seq_pos_max(llama_get_memory(ctx_dft),slot.id));
            if (ctx_dft && !retain) {
                if (use_ckpt_dft) {]=])
replace_once(SERVER_TEXT "                ok = common_speculative_process(spec.get(), batch.view);" [=[
                if (slots.size()==1 && slots.front().simple_kv.staged) {
                    auto & saved=slots.front().simple_kv;
                    if (saved.matches(batch.view.tokens)) return;
                    // A split or unexpected batch must use ordinary replay.
                    ok=llama_memory_seq_rm(llama_get_memory(ctx_dft),0,saved.base,-1);
                    saved={};
                    if (!ok) return;
                }
                ok = common_speculative_process(spec.get(), batch.view);
]=])
replace_once(SERVER_TEXT "                common_speculative_accept(spec.get(), slot.id, accepted.size() - 1);" [=[
                if (slot.simple_kv.staged) {
                    auto & saved=slot.simple_kv;
                    const bool early_eog=accepted.size()<size_t(saved.width) && !accepted.empty() &&
                        accepted.back()==saved.expected[accepted.size()] && llama_vocab_is_eog(vocab,accepted.back());
                    const int fill=saved.missing(accepted,early_eog);
                    if (fill==0 && early_eog && std::getenv("LLMCPU_TRACE_DRAFT"))
                        std::fprintf(stderr,"llmcpu simple matched EOG %zu %d\n",accepted.size(),saved.width);
                    if (fill<0 || slot.spec_is_replay || use_ckpt_tgt)
                        throw std::runtime_error("Invalid simple draft acceptance");
                    if (fill) {
                        // process() copies these rows to its own draft batch.
                        common_batch final_row;
                        final_row.add(saved.expected[saved.width],saved.base+saved.width,slot.id,true);
                        if (!common_speculative_process(spec.get(),final_row))
                            throw std::runtime_error("Could not update the simple draft KV");
                    }
                    if (std::getenv("LLMCPU_TRACE_DRAFT"))
                        std::fprintf(stderr,"llmcpu simple reused %zu %d\n",accepted.size()-fill,fill);
                    // The ordinary slot.mem.seq_rm below still truncates
                    // both the target and draft at the confirmed position.
                    saved={};
                }
                common_speculative_accept(spec.get(), slot.id, accepted.size() - 1);
]=])
