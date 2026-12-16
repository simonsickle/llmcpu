# b13171 CPU text completions with fixed-size, complete prompt chunks.
function(llmcpu_prefix_blocks)
    string(PREPEND SERVER_TEXT "#include \"${CMAKE_CURRENT_FUNCTION_LIST_DIR}/prefix_blocks.hpp\"\n")
    replace_once(SERVER_TEXT "struct server_slot {" [=[struct server_slot {
    bool llmcpu_blocks = false;
    bool llmcpu_prefix_slots = false;
    bool llmcpu_partial = false;
    bool llmcpu_oss = false;
    bool llmcpu_oss_reads = false;
    bool llmcpu_extend_rewind = false;
    std::string llmcpu_dense;
    int llmcpu_prefilled = 0;
    bool llmcpu_plain() const {
        return task && task->type == SERVER_TASK_TYPE_COMPLETION && !task->is_parent() &&
            !task->is_child() && !task->n_tokens_shared && !task->params.n_cache_reuse &&
            task->params.n_cmpl == 1 && task->params.sampling.temp == 0 &&
            !task->params.sampling.backend_sampling && lora.empty() && alora_invocation_start < 0 &&
            inp_embd.empty() && !audio_stream && !rt && !prompt.tokens.has_mtmd;
    }]=])
    replace_once(SERVER_TEXT "    void prompt_clear() {" [=[    void prompt_clear() {
        llmcpu_prefilled = 0;]=])
    replace_once(SERVER_TEXT "            callback_on_reset(*this);" [=[
            if (llmcpu_blocks) {
                // Track only prompt tokens. Reject partial or truncated work.
                llmcpu_prefilled = llmcpu_plain() && !truncated && stats.n_gen > 0 &&
                    task->n_tokens() > 0 && stats.n_prompt_processed + stats.n_prompt_cached ==
                        uint64_t(task->n_tokens())
                    ? task->n_tokens() : 0;
            }
            callback_on_reset(*this);
]=])
    replace_once(SERVER_TEXT "            slot.n_ctx   = n_ctx_slot();" [=[
            slot.n_ctx   = n_ctx_slot();
            // Only the selected-expert policy may add read hints to a prefix slot.
            // The original mapped tensors and both attention caches stay in place.
#ifdef __linux__
            const bool layer_reads = llmcpu_slots::option("LLMCPU_PREFETCH","gguf") &&
                llmcpu_slots::option("LLMCPU_PREFIX_OSS","gpt-oss-20b") &&
                llmcpu_slots::option("LLMCPU_RAW_DEMAND","1") &&
                llmcpu_slots::option("LLMCPU_RAW_META","0") && llmcpu_slots::option("LLMCPU_RAW_NEXT","0") &&
                !std::getenv("LLMCPU_PREFIX_DENSE") && !std::getenv("LLMCPU_PREFIX_PARTIAL") &&
                !std::getenv("LLMCPU_PACK_CREATE") && !std::getenv("LLMCPU_PACK_SOURCE") &&
                ctx_tgt && llama_n_threads(ctx_tgt) == 3 && llama_n_threads_batch(ctx_tgt) == 3;
#else
            constexpr bool layer_reads = false;
#endif
            // Independent histories share the mapped weights. The server
            // must otherwise satisfy all the one-slot block constraints.
            const bool four_prefixes = params_base.n_parallel == 4 && params_base.cont_batching &&
                params_base.no_extra_bufts && params_base.load_mode == LLAMA_LOAD_MODE_MMAP &&
                slot.n_ctx == 2048 && llmcpu_slots::prefix_slots(ctx_tgt);
            const bool one_prefix = params_base.n_parallel == 1 && !std::getenv("LLMCPU_PREFIX_SLOTS");
            if (llmcpu_slots::option("LLMCPU_PREFIX_BLOCKS","1") &&
                llmcpu_slots::option("LLMCPU_STOCK","0") && ctx_tgt &&
                llmcpu_slots::option("LLMCPU_DEMAND","1") && (!std::getenv("LLMCPU_PREFETCH") || layer_reads) &&
                !std::getenv("LLMCPU_PACK_DIR") && params_base.slot_save_path.empty() &&
                (one_prefix || four_prefixes) && params_base.n_gpu_layers == 0 &&
                !params_base.kv_unified && !params_base.ctx_shift && !params_base.cache_prompt &&
                !params_base.n_cache_reuse && !params_base.n_ctx_checkpoints &&
                !params_base.cache_ram_mib && !mctx && !spec && !ctx_dft &&
                llama_n_seq_max(ctx_tgt) == uint32_t(params_base.n_parallel) &&
                llama_n_ubatch(ctx_tgt) == llmcpu_prefix::block &&
                llama_n_batch(ctx_tgt) >= uint32_t(slot.n_ctx)) {
                const auto * m = llama_get_model(ctx_tgt);
                char arch[32]{};
                const auto n = llama_model_meta_val_str(m, "general.architecture", arch, sizeof arch);
                const bool qwen = !std::strcmp(arch,"qwen3") && llama_model_n_layer(m) == 28 &&
                    llama_vocab_n_tokens(llama_model_get_vocab(m)) == 151936;
                const bool granite = !std::strcmp(arch,"granitemoe") && llama_model_n_layer(m) == 24 &&
                    llama_vocab_n_tokens(llama_model_get_vocab(m)) == 49155;
                const bool plain = n > 0 && size_t(n) < sizeof arch && llama_get_memory(ctx_tgt) &&
                    !llama_model_has_encoder(m) && !llama_model_is_hybrid(m) && !llama_model_is_recurrent(m);
                const bool mapped = params_base.no_extra_bufts && params_base.load_mode == LLAMA_LOAD_MODE_MMAP;
                if (const auto * dense = std::getenv("LLMCPU_PREFIX_DENSE")) {
                    slot.llmcpu_blocks = plain && mapped && (slot.n_ctx == 2048 || slot.n_ctx == 4096) &&
                        llama_n_ctx_seq(ctx_tgt) == uint32_t(slot.n_ctx) && !llama_model_n_swa(m) &&
                        llama_model_n_ctx_train(m) >= slot.n_ctx &&
                        (four_prefixes || llmcpu_slots::prefix_dense(ctx_tgt));
                    if (slot.llmcpu_blocks) slot.llmcpu_dense = dense;
                } else if (std::getenv("LLMCPU_PREFIX_OSS")) {
                    slot.llmcpu_oss = plain && mapped && slot.n_ctx == 2048 && !params_base.swa_full &&
                        !std::strcmp(arch,"gpt-oss") && llama_model_n_swa(m) == 128 &&
                        llmcpu_slots::prefix_oss(ctx_tgt);
                    slot.llmcpu_blocks = slot.llmcpu_oss;
                    slot.llmcpu_oss_reads = slot.llmcpu_oss && layer_reads;
                    slot.llmcpu_extend_rewind = slot.llmcpu_oss &&
                        llmcpu_slots::option("LLMCPU_PREFIX_REWIND","384");
                } else {
                    slot.llmcpu_blocks = plain && !llama_model_n_swa(m) && llama_model_n_embd(m) == 1024 &&
                        llmcpu_prefix::supported(slot.n_ctx, llama_n_ctx_seq(ctx_tgt),
                                                 llama_model_n_ctx_train(m), qwen, granite);
                }
                slot.llmcpu_prefix_slots = four_prefixes && slot.llmcpu_blocks;
                slot.llmcpu_partial = slot.llmcpu_blocks && mapped && (
                    (qwen && llmcpu_slots::partial_qwen(ctx_tgt)) ||
                    (!slot.llmcpu_dense.empty() && std::getenv("LLMCPU_PREFIX_PARTIAL")));
            }
]=])
    replace_once(SERVER_TEXT "        const auto & ptask = task ? task : task_prev;" [=[
        if (llmcpu_blocks) res["llmcpu_prefix_block"] = llmcpu_prefix::block;
        if (llmcpu_prefix_slots) res["llmcpu_prefix_slots"] = 4;
        if (llmcpu_partial) res["llmcpu_prefix_partial"] = llmcpu_dense.empty()
            ? llmcpu_prefix::partial_step : llmcpu_prefix::dense_step;
        if (llmcpu_oss) res["llmcpu_prefix_oss"] = "gpt-oss-20b";
        if (llmcpu_oss_reads) res["llmcpu_prefix_reads"] = "layer";
        if (llmcpu_extend_rewind) res["llmcpu_prefix_rewind"] = "even-384";
        if (!llmcpu_dense.empty()) res["llmcpu_prefix_dense"] = llmcpu_dense;
        const auto & ptask = task ? task : task_prev;
]=])
    replace_once(SERVER_TEXT "                                n_past = slot.prompt.tokens.get_common_prefix(input_tokens);" [=[
                                n_past = slot.prompt.tokens.get_common_prefix(input_tokens);
                                if (slot.llmcpu_blocks) {
                                    const int common = n_past;
                                    const int prior = slot.llmcpu_prefilled;
                                    n_past = 0;
                                    if (slot.llmcpu_plain() && n_decision_first < 0) {
                                        const int current = slot.task->n_tokens();
                                        if (!slot.llmcpu_partial) {
                                            n_past = llmcpu_prefix::reusable(common, prior, current);
                                        } else if (!slot.llmcpu_dense.empty()) {
                                            n_past = llmcpu_prefix::dense_partial(common, prior, current);
                                        } else {
                                            n_past = llmcpu_prefix::partial(common, prior, current);
                                        }
                                    }
                                    if (slot.llmcpu_oss && n_past > 0) {
                                        const int total = slot.prompt.n_tokens();
                                        const bool safe = slot.llmcpu_extend_rewind
                                            ? llmcpu_slots::prefix_oss_extended(ctx_tgt, n_past, total, prior)
                                            : llmcpu_slots::prefix_oss_rewind(ctx_tgt, n_past, total);
                                        if (!safe) n_past = 0;
                                    }
                                    if (llmcpu_slots::option("LLMCPU_TRACE","1"))
                                        std::fprintf(stderr, "llmcpu prefix blocks %d %d %d %d\n",
                                            common, prior, slot.task->n_tokens(), n_past);
                                }
]=])
    replace_once(SERVER_TEXT "const auto n_cache_reuse = slot.task->params.n_cache_reuse;"
        "const auto n_cache_reuse = slot.llmcpu_blocks ? 0 : slot.task->params.n_cache_reuse;")
    # Begin every fresh GPT-OSS prefill at physical column zero, including a
    # guarded miss after wrap. No other sequence can share this context.
    replace_once(SERVER_TEXT "                    slot.mem.seq_rm(slot.id, p0, -1);" [=[
                    if (slot.llmcpu_oss && p0 == 0)
                        llama_memory_clear(llama_get_memory(ctx_tgt), false);
                    slot.mem.seq_rm(slot.id, p0, -1);
]=])
    # The ordinary scheduler permits wrapping out-of-range IDs and mixing
    # requests. Keep one document active and reject incompatible tasks.
    replace_once(SERVER_TEXT "                    const auto plan = slot_sched.select(get_slot_infos(), task, get_task_lora(task), prompt_cache.get());" [=[
                    if (!slots.empty() && slots.front().llmcpu_prefix_slots &&
                            (task.type != SERVER_TASK_TYPE_COMPLETION || !get_task_lora(task).empty() ||
                             !llmcpu_slots::prefix_request(slots,task))) {
                        send_error(task, "Expected one explicit CPU prefix slot", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    const auto plan = slot_sched.select(get_slot_infos(), task, get_task_lora(task), prompt_cache.get());
]=])
    # Do not retry a prefix with a smaller batch. The normal error path
    # clears the slot, including its prior prompt length.
    replace_once(SERVER_TEXT "                if (n_batch == 1 && ret == 1) {" [=[
                if (!slots.empty() && slots.front().llmcpu_blocks) {
                    err = "Unable to evaluate complete prompt blocks.";
                }

                if (n_batch == 1 && ret == 1) {
]=])
    set(SERVER_TEXT "${SERVER_TEXT}" PARENT_SCOPE)
endfunction()
