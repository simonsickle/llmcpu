# The DSpark prediction model borrows the Inkling head and adds
# a smaller recurrent correction with the same logical vocabulary.
# Neither patch modifies a target model graph.
string(PREPEND DRAFT_TEXT "#include \"${CMAKE_CURRENT_SOURCE_DIR}/spark_chain.hpp\"\n")
replace_once(DRAFT_TEXT [=[                    llmcpu::window().done(*cur_p, int(result.size()), params.n_min, dp.n_max)) break;
            }]=] [=[                    llmcpu::window().done(*cur_p, int(result.size()), params.n_min, dp.n_max)) break;
            }
            if (n_seq==1 && !dp.result_q && !params.probabilistic && llmcpu::window().block)
                result.resize(llmcpu::window().trim_block(int(result.size()),params.n_min));]=])
replace_once(DRAFT_TEXT "        block_state.clear();" [=[
        llmcpu::SparkScope greedy_chain(n_seq==1 && has_markov_context && !params.probabilistic);
        block_state.clear();]=])
replace_once(DRAFT_TEXT "    // the markov context draws: reseed per request rather than per round, or two identical requests differ" [=[
        if (n_seq == 1 && std::getenv("LLMCPU_DSPARK_RECENT")) llmcpu_recent_begin(params.ctx_tgt);
        // the markov context draws: reseed per request rather than per round, or two identical requests differ
]=])
replace_once(DRAFT_TEXT "    common_speculative_impl_draft_dspark(const common_params_speculative & params, uint32_t n_seq)" [=[
    ~common_speculative_impl_draft_dspark() override {
        if (std::getenv("LLMCPU_DSPARK_RECENT")) llmcpu_recent_begin(nullptr);
    }
    common_speculative_impl_draft_dspark(const common_params_speculative & params, uint32_t n_seq)
]=])
replace_once(DRAFT_TEXT "if (impl->type == COMMON_SPECULATIVE_TYPE_DRAFT_MTP && dparams.size() == 1) {" [=[
            if (neural && dparams.size() == 1) {
]=])

foreach(arch dflash dspark)
    set(SOURCE "${LLAMA}/src/models/${arch}.cpp")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${SOURCE}")
    file(READ "${SOURCE}" HEAD_TEXT)
    if(arch STREQUAL "dflash")
        replace_once(HEAD_TEXT [=[    auto * output = get_lm_head(*this, model);
    cur = build_lora_mm(output, cur);]=] [=[    auto * output = get_lm_head(*this, model);
    auto * selected = model.dspark_markov_w2 && !model.d2t && !cparams.training && (!loras || loras->empty()) ?
        llmcpu_dspark_projection(ctx0,output,cur) : nullptr;
    cur = selected ? selected : build_lora_mm(output, cur);]=])
    else()
        string(PREPEND HEAD_TEXT "#include \"${CMAKE_CURRENT_SOURCE_DIR}/spark_chain.hpp\"\n")
        # A greedy draft takes the argmax of this exact column. Skip
        # the sampled top-64 distribution and the draw output tensor.
        replace_once(HEAD_TEXT "    ggml_tensor * cat_draw = nullptr;" [=[    ggml_tensor * cat_draw = nullptr;
    const int chain_mode=rnn_state && n_blocks==1 && n_vocab==200058 && !has_conf &&
        !sample_from_anchor && !g.cparams.training ? llmcpu::spark_chain : 0;]=])
        replace_once(HEAD_TEXT [=[        if (rnn_state) {
            cat_draw = ggml_fill]=] [=[        if (rnn_state && chain_mode!=1) {
            cat_draw = ggml_fill]=])
        replace_once(HEAD_TEXT [=[        if (rnn_state) {
            ggml_tensor * packed = draw(col, i, prev);]=] [=[        if (rnn_state && chain_mode!=1) {
            ggml_tensor * packed = draw(col, i, prev);]=])
        replace_once(HEAD_TEXT [=[        } else if (i + 1 < block_drafts) {
            prev = ggml_argmax(ctx0, col);
        }]=] [=[        } else if (!chain_mode && i + 1 < block_drafts) {
            prev = ggml_argmax(ctx0, col);
        }
        if (chain_mode && i+1<block_drafts)
            prev=llmcpu::spark_next(ctx0,col,chain_mode==2 ? prev : nullptr);]=])
        replace_once(HEAD_TEXT [=[ggml_tensor * bias = g.build_lora_mm(w2, markov);]=] [=[ggml_tensor * bias = !model.d2t && !g.cparams.training && (!g.loras || g.loras->empty()) ?
            llmcpu_dspark_projection(ctx0,w2,markov) : nullptr;
        if (!bias) bias = g.build_lora_mm(w2, markov);]=])
    endif()
    set(PRIVATE_HEAD "${CMAKE_CURRENT_BINARY_DIR}/desktop-${arch}.cpp")
    file(CONFIGURE OUTPUT "${PRIVATE_HEAD}"
        CONTENT "#include \"llama-adapter.h\"\nggml_tensor * llmcpu_dspark_projection(ggml_context *,ggml_tensor *,ggml_tensor *);\n@HEAD_TEXT@" @ONLY)
    set_source_files_properties("${SOURCE}" TARGET_DIRECTORY llama PROPERTIES HEADER_FILE_ONLY TRUE)
    set_source_files_properties("${PRIVATE_HEAD}" TARGET_DIRECTORY llama
        PROPERTIES INCLUDE_DIRECTORIES "${LLAMA}/src/models")
    target_sources(llama PRIVATE "${PRIVATE_HEAD}")
endforeach()
