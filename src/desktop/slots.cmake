# Private b13171 independent text slots. Apply after the existing server
# and single-sequence verification patches so the default paths stay intact.
function(llmcpu_slots_server)
    set(here "${CMAKE_CURRENT_FUNCTION_LIST_DIR}")
    string(PREPEND SERVER_TEXT "#include \"${here}/slot_proof.hpp\"\n")
    replace_once(SERVER_TEXT "struct server_slot {" [=[struct server_slot {
    llmcpu_slots::policy llmcpu_mode = llmcpu_slots::native;]=])
    replace_once(SERVER_TEXT "            slot.n_ctx   = n_ctx_slot();" [=[            slot.n_ctx   = n_ctx_slot();
            slot.llmcpu_mode = llmcpu_slots::configured(ctx_tgt,params_base,spec || mctx || ctx_dft);
            if (slot.llmcpu_mode==llmcpu_slots::pool8 &&
                (params_base.no_extra_bufts || params_base.cache_type_k!=GGML_TYPE_F16 ||
                 params_base.cache_type_v!=GGML_TYPE_F16 || !params_base.slot_save_path.empty() ||
                 params_base.n_cache_reuse))
                slot.llmcpu_mode=llmcpu_slots::native;]=])
    replace_once(SERVER_TEXT "        const auto & ptask = task ? task : task_prev;" [=[        if (llmcpu_mode!=llmcpu_slots::native)
            res["llmcpu_slot_policy"]=llmcpu_mode==llmcpu_slots::pool8 ? "pool8" :
                llmcpu_mode==llmcpu_slots::exact ? "exact" : "serial";
        if (llmcpu_mode==llmcpu_slots::pool8 && llmcpu_slots::allow_gaps())
            res["llmcpu_slot_gaps"]="rows-v3";
        const auto & ptask = task ? task : task_prev;]=])
    replace_once(SERVER_TEXT "    void update_slots() {"
        "#include \"${here}/slot_server.inc\"\n    void update_slots() {")
    replace_once(SERVER_TEXT [=[        for (int32_t off = 0; off < batch.size(); off = off_next) {
            const int32_t n_tokens = std::min(n_batch, batch.size() - off);]=] [=[        const auto llmcpu_mode=slot_policy();
        for (int32_t off = 0; off < batch.size(); off = off_next) {
            const int32_t n_tokens=llmcpu_slots::window(batch,off,std::min(n_batch,batch.size()-off),llmcpu_mode);]=])
    replace_once(SERVER_TEXT [=[                batch.render(off, n_tokens);
                bool ok = decode(n_batch, off);]=] [=[                const auto & first=batch.tokens[off];
                if (llmcpu_mode!=llmcpu_slots::native && first.is_prompt && off+n_tokens<batch.size() &&
                    batch.tokens[off+n_tokens].id_slot==first.id_slot && batch.tokens[off+n_tokens].is_prompt)
                    throw std::runtime_error("Insufficient KV space for a whole prompt");
                batch.render(off,n_tokens);
                if (llmcpu_slots::trace()) llmcpu_slots::view(batch,off,llmcpu_mode);
                const bool ordered=(llmcpu_mode==llmcpu_slots::exact || llmcpu_mode==llmcpu_slots::pool8) &&
                                   n_tokens>1 && !first.is_prompt;
                bool ok=decode(n_batch,off,ordered);]=])
    replace_once(SERVER_TEXT "bool decode(int32_t & n_batch, int32_t off) {"
        "bool decode(int32_t & n_batch, int32_t off, bool ordered) {")
    replace_once(SERVER_TEXT "ret = llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.view.get());"
        [=[ret = ordered ? llmcpu_slots::process(ctx_tgt,batch.view.get(),batch.view.size()) :
                            llama_process(ctx_tgt,LLAMA_PROCESS_TYPE_DECODE,batch.view.get());]=])
    replace_once(SERVER_TEXT [=[            if (ret == 0 && has_output) {
                llama_synchronize(ctx_tgt);]=] [=[            if (ret == 0 && has_output) {
                llama_synchronize(ctx_tgt);
                if (llmcpu_slots::trace()) llmcpu_slots::scores(ctx_tgt,batch,off);]=])
    set(SERVER_TEXT "${SERVER_TEXT}" PARENT_SCOPE)
endfunction()

function(llmcpu_slots_context)
    set(here "${CMAKE_CURRENT_FUNCTION_LIST_DIR}")
    set(def "llm_graph_result * llama_context::process_ubatch(")
    replace_once(CONTEXT_TEXT "${def}" "#include \"${here}/slot_context.inc\"\n#include \"${here}/prefix_oss.inc\"\n${def}")
    set(binding "    const auto gparams = graph_params(res, ubatch, mctx, gtype);")
    replace_once(CONTEXT_TEXT "${binding}"
        "    llmcpu_slots::execution_scope live_graph(this,ubatch);\n${binding}")
    set(order "    if (verify.flags == 15 && llmcpu_verify_pool(")
    replace_once(CONTEXT_TEXT "${order}" "#include \"${here}/slot_order.inc\"\n${order}")
    set(CONTEXT_TEXT "${CONTEXT_TEXT}" PARENT_SCOPE)
endfunction()
