# The DSpark prediction model borrows the Inkling head and adds
# a smaller recurrent correction with the same logical vocabulary.
# Neither patch modifies a target model graph.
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
