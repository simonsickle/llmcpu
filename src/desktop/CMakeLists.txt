cmake_minimum_required(VERSION 3.24)
project(llmcpu_desktop LANGUAGES C CXX)

# Build an isolated offline runtime. Do not change the user's LM Studio DLLs
# or the source tree of the upstream project.
get_filename_component(ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
set(LLAMA "${ROOT}/.deps/llama.cpp" CACHE PATH "Pinned llama.cpp checkout")
find_package(Git REQUIRED)
execute_process(COMMAND "${GIT_EXECUTABLE}" -C "${LLAMA}" rev-parse HEAD
    OUTPUT_VARIABLE upstream OUTPUT_STRIP_TRAILING_WHITESPACE RESULT_VARIABLE status)
if(NOT status EQUAL 0 OR NOT upstream STREQUAL "88405c1afe4557e6e90e078650d94d61a3a568aa")
    message(FATAL_ERROR "llmcpu needs a llama.cpp b13171 checkout at ${LLAMA}. See DESKTOP.md.")
endif()
set(LLAMA_BUILD_NUMBER 13171)
string(SUBSTRING "${upstream}" 0 9 LLAMA_BUILD_COMMIT)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(BUILD_SHARED_LIBS OFF CACHE BOOL "")
set(LLAMA_BUILD_COMMON ON CACHE BOOL "")
set(LLAMA_BUILD_TOOLS ON CACHE BOOL "")
set(LLAMA_BUILD_SERVER ON CACHE BOOL "")
set(LLAMA_USE_PREBUILT_UI OFF CACHE BOOL "")
set(LLAMA_OPENSSL OFF CACHE BOOL "")
set(GGML_NATIVE OFF CACHE BOOL "")
set(GGML_AVX2 ON CACHE BOOL "")
set(GGML_FMA ON CACHE BOOL "")
set(GGML_F16C ON CACHE BOOL "")
set(GGML_OPENMP OFF CACHE BOOL "")
set(GGML_CPU_REPACK ON CACHE BOOL "")
set(GGML_LLAMAFILE ON CACHE BOOL "")
add_subdirectory("${LLAMA}" llama EXCLUDE_FROM_ALL)

add_executable(check-desktop-logits "${ROOT}/tests/desktop_logits.cpp")
target_include_directories(check-desktop-logits PRIVATE "${LLAMA}/src")
target_link_libraries(check-desktop-logits PRIVATE llama ggml)
target_compile_features(check-desktop-logits PRIVATE cxx_std_17)

# Use an independent build tree to run the same inputs against b13171
# without registering any llmcpu sources, assembly or generated hooks.
option(LLMCPU_REFERENCE_ONLY "Link the logit checker against unmodified llama.cpp" OFF)
if(LLMCPU_REFERENCE_ONLY)
    target_compile_definitions(check-desktop-logits PRIVATE LLMCPU_REFERENCE_ONLY)
    return()
endif()

# Fail closed if a future change would silently disable a hook or apply
# it to two loops. All replacements target private build-tree copies.
function(replace_once var marker replacement)
    string(FIND "${${var}}" "${marker}" first)
    string(FIND "${${var}}" "${marker}" last REVERSE)
    if(first EQUAL -1 OR NOT first EQUAL last)
        message(FATAL_ERROR "Expected one '${marker}' in ${var}. Check the pinned llama.cpp revision.")
    endif()
    string(REPLACE "${marker}" "${replacement}" value "${${var}}")
    set(${var} "${value}" PARENT_SCOPE)
endfunction()

# An input can be populated even without a consuming operation. During
# Qwen4 MTP KV catch-up the unused half-precision pool mask grows with
# history while the token count can shrink. b13171 checks graph nodes and
# sources only. Check the other allocations before reusing their offsets.
set(ALLOC "${LLAMA}/ggml/src/ggml-alloc.c")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${ALLOC}")
file(READ "${ALLOC}" ALLOC_TEXT)
replace_once(ALLOC_TEXT [=[    return false;
}

bool ggml_gallocr_alloc_graph(]=] [=[    for (int i = 0; i < graph->n_leafs; ++i) {
        if (!ggml_gallocr_node_needs_realloc(galloc, graph->leafs[i], &galloc->leaf_allocs[i].leaf)) {
            return true;
        }
    }
    return false;
}

bool ggml_gallocr_alloc_graph(]=])
set(PRIVATE_ALLOC "${CMAKE_CURRENT_BINARY_DIR}/desktop-alloc.c")
file(CONFIGURE OUTPUT "${PRIVATE_ALLOC}" CONTENT "@ALLOC_TEXT@" @ONLY)
set_source_files_properties("${ALLOC}" TARGET_DIRECTORY ggml-base PROPERTIES HEADER_FILE_ONLY TRUE)
target_sources(ggml-base PRIVATE "${PRIVATE_ALLOC}")

# Use the pinned tensor allocator and change only the backing storage of
# selected KV buffers. Keep upstream files and multi-backend builds intact.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$"
   AND GGML_AVAILABLE_BACKENDS STREQUAL "ggml-cpu" AND NOT GGML_BACKEND_DL)
    set(MEMORY_SOURCE "${LLAMA}/src/llama-memory.cpp")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${MEMORY_SOURCE}")
    file(READ "${MEMORY_SOURCE}" MEMORY_TEXT)
    replace_once(MEMORY_TEXT
        "buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft)); // real buffer"
        "buf.reset(llmcpu_kv_pages::allocate(ctx, buft, name)); // real buffer")
    set(PRIVATE_MEMORY "${CMAKE_CURRENT_BINARY_DIR}/desktop-memory.cpp")
    file(CONFIGURE OUTPUT "${PRIVATE_MEMORY}"
        CONTENT "#include \"${CMAKE_CURRENT_SOURCE_DIR}/kv_pages.hpp\"\n@MEMORY_TEXT@" @ONLY)
    set_source_files_properties("${MEMORY_SOURCE}" TARGET_DIRECTORY llama PROPERTIES HEADER_FILE_ONLY TRUE)
    set_source_files_properties("${PRIVATE_MEMORY}" TARGET_DIRECTORY llama PROPERTIES
        SKIP_UNITY_BUILD_INCLUSION TRUE INCLUDE_DIRECTORIES "${LLAMA}/ggml/src")
    target_sources(llama PRIVATE "${PRIVATE_MEMORY}")
endif()

# Rename definitions only in their original translation units, leaving all
# callers and upstream files untouched. These kernels have C linkage.
set(CPU "${LLAMA}/ggml/src/ggml-cpu")
set_source_files_properties("${CPU}/arch/x86/repack.cpp" TARGET_DIRECTORY ggml-cpu
    PROPERTIES COMPILE_DEFINITIONS "ggml_gemv_q4_0_8x8_q8_0=stock_q40;ggml_gemv_q4_K_8x8_q8_K=stock_q4k;ggml_gemm_q4_K_8x8_q8_K=stock_q4k_batch;ggml_gemv_mxfp4_8x8_q8_0=stock_mxfp4")
set_source_files_properties("${CPU}/arch/x86/quants.c" TARGET_DIRECTORY ggml-cpu
    PROPERTIES COMPILE_DEFINITIONS "ggml_vec_dot_q4_K_q8_K=stock_q4raw;ggml_vec_dot_q5_K_q8_K=stock_q5raw;quantize_row_q8_K=stock_q8k_quant;ggml_vec_dot_q6_K_q8_K=stock_q6k;ggml_vec_dot_q5_0_q8_0=stock_q5;ggml_vec_dot_q8_0_q8_0=stock_q8")
set(ASM_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/kquants.S")
option(LLMCPU_TEST_AVX2_ONLY "Exercise AVX2 fallback even on a VNNI host" OFF)
if(LLMCPU_TEST_AVX2_ONLY)
    # Make an accidental call fail even when the test machine does have
    # VNNI. Only the generated copy changes. A normal build keeps dispatch.
    set(FOLD4_ASM "${CMAKE_CURRENT_SOURCE_DIR}/fold4_256.inc")
    set(Q4RAW_ASM "${CMAKE_CURRENT_SOURCE_DIR}/q4raw_256.inc")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${ASM_SOURCE}" "${FOLD4_ASM}" "${Q4RAW_ASM}")
    file(READ "${ASM_SOURCE}" ASM_TEXT)
    file(READ "${FOLD4_ASM}" FOLD4_TEXT)
    replace_once(ASM_TEXT "#include \"fold4_256.inc\"" "${FOLD4_TEXT}")
    file(READ "${Q4RAW_ASM}" Q4RAW_TEXT)
    replace_once(ASM_TEXT "#include \"q4raw_256.inc\"" "${Q4RAW_TEXT}")
    string(REGEX REPLACE "[{]vex[}][ \t]+vpdp(busd|wssd)[ \t]+[^\n]*" "ud2" AVX2_TEXT "${ASM_TEXT}")
    if(AVX2_TEXT STREQUAL ASM_TEXT OR AVX2_TEXT MATCHES "[{]vex[}][ \t]+vpdp")
        message(FATAL_ERROR "Unexpected AVX-VNNI assembly in kquants.S")
    endif()
    set(ASM_SOURCE "${CMAKE_CURRENT_BINARY_DIR}/avx2-only.S")
    file(CONFIGURE OUTPUT "${ASM_SOURCE}" CONTENT "#define LLMCPU_TEST_AVX2_ONLY\n@AVX2_TEXT@" @ONLY)
    set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/dispatch.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/fold4.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/fold6.cpp" TARGET_DIRECTORY ggml-cpu
        PROPERTIES COMPILE_DEFINITIONS LLMCPU_TEST_AVX2_ONLY)
else()
    # Isolate EVEX encodings. Never change the ISA or rounding of the stock
    # ggml objects (the numerical reference and the fallback share them).
    set(ASM_VL "${CMAKE_CURRENT_SOURCE_DIR}/kquants_vl.S")
endif()
if(WIN32)
    # Use Zig for COFF assembly and the isolated AVX-512 attention objects.
    find_program(ZIG zig HINTS "${ROOT}/.venv-win/Lib/site-packages/ziglang" REQUIRED)
    function(assemble name source)
        set(obj "${CMAKE_CURRENT_BINARY_DIR}/${name}.obj")
        add_custom_command(OUTPUT "${obj}"
            COMMAND "${ZIG}" cc -target x86_64-windows-msvc -c "${source}" -o "${obj}"
            DEPENDS "${source}" "${ASM_SOURCE}" ${ARGN} VERBATIM)
        set_source_files_properties("${obj}" TARGET_DIRECTORY ggml-cpu
            PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
        target_sources(ggml-cpu PRIVATE "${obj}")
        set(asm_objects ${asm_objects} "${obj}" PARENT_SCOPE)
    endfunction()
    assemble(kquants "${ASM_SOURCE}" "${CMAKE_CURRENT_SOURCE_DIR}/q4_avx2.inc"
        "${CMAKE_CURRENT_SOURCE_DIR}/fold4_256.inc"
        "${CMAKE_CURRENT_SOURCE_DIR}/q4raw_256.inc")
    if(ASM_VL)
        assemble(kquants_vl "${ASM_VL}" "${CMAKE_CURRENT_SOURCE_DIR}/fold6_512.inc"
            "${CMAKE_CURRENT_SOURCE_DIR}/fold4_512.inc"
            "${CMAKE_CURRENT_SOURCE_DIR}/fold4_256.inc"
            "${CMAKE_CURRENT_SOURCE_DIR}/q4raw_256.inc"
            "${CMAKE_CURRENT_SOURCE_DIR}/rows_512.inc"
            "${CMAKE_CURRENT_SOURCE_DIR}/q8tile_512.inc"
            "${CMAKE_CURRENT_SOURCE_DIR}/q8k_quant_512.inc"
            "${CMAKE_CURRENT_SOURCE_DIR}/q40raw_512.inc"
            "${CMAKE_CURRENT_SOURCE_DIR}/q4packed_512.inc"
            "${CMAKE_CURRENT_SOURCE_DIR}/q4raw_512.inc"
            "${CMAKE_CURRENT_SOURCE_DIR}/q4rows_512.inc"
            "${CMAKE_CURRENT_SOURCE_DIR}/read_router_512.inc"
            "${CMAKE_CURRENT_SOURCE_DIR}/mxfp4_512.inc"
            "${CMAKE_CURRENT_SOURCE_DIR}/mxrows_512.inc"
            "${CMAKE_CURRENT_SOURCE_DIR}/mxtriple_512.inc")
    endif()
    if(NOT LLMCPU_TEST_AVX2_ONLY)
        # Keep the generated ggml operator at the normal MSVC ISA baseline.
        foreach(attn IN ITEMS kv512 fa512)
            set(leaf "${CMAKE_CURRENT_SOURCE_DIR}/${attn}")
            set(obj "${CMAKE_CURRENT_BINARY_DIR}/${attn}_external.obj")
            set(attn_deps "${leaf}_external.cpp" "${leaf}_external.h" "${leaf}_math.inc")
            if(attn STREQUAL "fa512")
                list(APPEND attn_deps "${leaf}_max.inc" "${leaf}_softmax.inc")
            endif()
            add_custom_command(OUTPUT "${obj}"
                COMMAND "${ZIG}" cc -target x86_64-windows-msvc -std=c++17 -ffreestanding
                    -fno-exceptions -fno-rtti -fno-stack-protector -fno-function-sections
                    -fno-data-sections -ffp-contract=off -Wno-unused-command-line-argument -g0 -O3
                    -c "${leaf}_external.cpp" -o "${obj}"
                DEPENDS ${attn_deps} VERBATIM)
            set_source_files_properties("${obj}" TARGET_DIRECTORY ggml-cpu
                PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
            target_sources(ggml-cpu PRIVATE "${obj}")
            list(APPEND asm_objects "${obj}")
        endforeach()
    endif()
    add_custom_target(kquants DEPENDS ${asm_objects})
    add_dependencies(ggml-cpu kquants)
else()
    enable_language(ASM)
    target_sources(ggml-cpu PRIVATE "${ASM_SOURCE}" ${ASM_VL})
endif()
target_sources(ggml-cpu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/dispatch.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/matrix.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/hyper.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/topk.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/qsa.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/expert_pipe.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/delta.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/upper.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/depth.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/conv.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/structured_rows.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/gate.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/rms.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/controller.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/dense_layout.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/fold4.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/fold6.cpp")

# Use the same eligibility checks, activation quantizer, barrier and
# per-worker temporary storage as the upstream tiled prompt driver.
set(TILED "${CPU}/tiled/tiled.cpp")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${TILED}")
file(READ "${TILED}" TILED_TEXT)
replace_once(TILED_TEXT "while (current_chunk < nchunk0 * nchunk1) {" [=[
    if ((src0->type == GGML_TYPE_Q4_K && llmcpu_tiled4(params, dst, ws, sizeof(*ws))) ||
        (src0->type == GGML_TYPE_Q5_K && llmcpu_tiled5(params, dst, ws, sizeof(*ws))) ||
        (src0->type == GGML_TYPE_Q6_K && llmcpu_tiled6(params, dst, ws, sizeof(*ws)))) {
        // A later unmodified tile may reuse this worker's scratch slot.
        ::new (static_cast<void *>(ws)) tiled_ws;
        return;
    }
    while (current_chunk < nchunk0 * nchunk1) {
]=])
# Keep the tiled expert decision and the original worker ranges.
replace_once(TILED_TEXT "for (int64_t g = g0; g < g1; g++) {"
    "#include \"${CMAKE_CURRENT_SOURCE_DIR}/fold_routes.inc\"\n        for (int64_t g = g0; g < g1; g++) {")
# A sparse projection must use the rounding order of the complete
# product. Ask the same compiled tiled driver about its shape and flags.
string(APPEND TILED_TEXT [=[
extern "C" bool llmcpu_tiled_eligible(const ggml_tensor * w, const ggml_tensor * x) {
    return ggml_tiled_supported(w,x) && ggml_tiled_min_batch(x->ne[1]);
}
]=])
set(PRIVATE_TILED "${CMAKE_CURRENT_BINARY_DIR}/desktop-tiled.cpp")
file(CONFIGURE OUTPUT "${PRIVATE_TILED}" CONTENT "#include <new>\n#include \"${CMAKE_CURRENT_SOURCE_DIR}/rows.h\"\n@TILED_TEXT@" @ONLY)
set_source_files_properties("${TILED}" TARGET_DIRECTORY ggml-cpu PROPERTIES HEADER_FILE_ONLY TRUE)
set_source_files_properties("${PRIVATE_TILED}" TARGET_DIRECTORY ggml-cpu
    PROPERTIES INCLUDE_DIRECTORIES "${CPU}/tiled")
target_sources(ggml-cpu PRIVATE "${PRIVATE_TILED}")

# A single very wide activation row otherwise runs on one worker, even
# for a vocabulary of 200k entries. Keep the original scalar operations
# and divide contiguous FP32 spans on cache-line boundaries.
set(UNARY "${CPU}/unary-ops.cpp")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${UNARY}")
file(READ "${UNARY}" UNARY_TEXT)
replace_once(UNARY_TEXT "static void apply_unary_op(const ggml_compute_params * params, ggml_tensor * dst) {" [=[
static void apply_unary_op(const ggml_compute_params * params, ggml_tensor * dst) {
    if constexpr (op == op_tanh || op == op_sigmoid || op == op_exp || op == op_softplus || op == op_log) {
        const auto * input = dst->src[0];
        const int64_t count = ggml_nelements(input);
        if (params->nth > 1 && count >= 1024 && count <= INT32_MAX && ggml_nrows(input) < params->nth*4 &&
            input->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
            ggml_are_same_shape(input, dst) && ggml_is_contiguous(input) && ggml_is_contiguous(dst) &&
            llmcpu_parallel_unary(count)) {
            const int64_t chunk = (count + 16*params->nth - 1)/(16*params->nth)*16;
            const int64_t begin = params->ith*chunk;
            if (begin < count) {
                vec_unary_op<op>(std::min(chunk, count-begin), static_cast<float *>(dst->data)+begin,
                                 static_cast<const float *>(input->data)+begin);
            }
            return;
        }
    }
]=])
set(PRIVATE_UNARY "${CMAKE_CURRENT_BINARY_DIR}/desktop-unary.cpp")
file(CONFIGURE OUTPUT "${PRIVATE_UNARY}" CONTENT "#include <algorithm>\n#include <cstdint>\nextern \"C\" bool llmcpu_parallel_unary(int64_t);\n@UNARY_TEXT@" @ONLY)
set_source_files_properties("${UNARY}" TARGET_DIRECTORY ggml-cpu PROPERTIES HEADER_FILE_ONLY TRUE)
target_sources(ggml-cpu PRIVATE "${PRIVATE_UNARY}")

# The matmul path can preserve single-vector rounding while still
# reusing each weight. Attention must preserve its reduction tree too.
set(OPS "${CPU}/ops.cpp")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${OPS}")
file(READ "${OPS}" OPS_TEXT)
replace_once(OPS_TEXT [=[        for (int64_t j = 0; j < ne00; j++) {
            tmp[j] = j;
        }

        std::partial_sort(tmp, tmp + top_k, tmp + ne00, cmp_top_k{src_data});]=] [=[        if (!params->use_ref && dst->op_params[0] == llmcpu::qsa::full_set &&
                ne00 == top_k && ne00 <= INT32_MAX) {
            llmcpu::qsa::natural((int32_t *)((char *) dst->data + i*nb1),top_k);
            continue;
        }
        if (!params->use_ref && nb00 == sizeof(float) &&
                llmcpu_top_backend(src_data,ne00,top_k,(int32_t *)((char *) dst->data + i*nb1))) continue;

        for (int64_t j = 0; j < ne00; j++) {
            tmp[j] = j;
        }

        std::partial_sort(tmp, tmp + top_k, tmp + ne00, cmp_top_k{src_data});]=])
replace_once(OPS_TEXT [=[    memcpy(&eps, dst_rms_norm->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    // TODO: optimize
    for (int64_t i03 = 0; i03 < ne03; i03++) {]=] [=[    memcpy(&eps, dst_rms_norm->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);
    if (llmcpu_rms(params, src0, src1, dst, eps)) return;

    for (int64_t i03 = 0; i03 < ne03; i03++) {]=])
replace_once(OPS_TEXT [=[    for (int s = 0; s < n_stream; ++s) {
        for (int t = 0; t < n_tokens; ++t) {
            const float       *   w_row =]=] [=[    if (!params->use_ref && dst->op_params[0]==llmcpu::qsa::mask_only &&
            llmcpu::qsa::support(dst,ir0,ir1)) return;
    for (int s = 0; s < n_stream; ++s) {
        for (int t = 0; t < n_tokens; ++t) {
            const float       *   w_row =]=])
replace_once(OPS_TEXT "static void ggml_compute_forward_flash_attn_ext_tiled("
    "#include \"${CMAKE_CURRENT_SOURCE_DIR}/grouped_attention.inc\"\n#include \"${CMAKE_CURRENT_SOURCE_DIR}/fa512.inc\"\nstatic void ggml_compute_forward_flash_attn_ext_tiled(")
# Keep b13171's prompt tile layout, mask, softmax and reduction order.
# The two matrix products can use wider output vectors. The additional
# FP16 conversion and transpose require full, directly addressed K tiles.
replace_once(OPS_TEXT [=[    int ir = ir0;
    while (ir < ir1) {]=] [=[    const bool use_fa512 = fa512::eligible(params, dst);
    const bool use_fa512_softmax = use_fa512 && fa512::softmax_enabled();
    const bool use_fa512_pack = use_fa512 && fa512::packing();
    const bool use_fa512_mask = use_fa512 && fa512::masking();
    const bool use_fa512_max = use_fa512 && fa512::max_requested();
    int ir = ir0;
    while (ir < ir1) {]=])
# Both wide products stop at the same worker and head boundary. Only
# their valid rows need scaling, softmax and the masked-row clear.
replace_once(OPS_TEXT [=[        GGML_ASSERT(tile_rows > 0);]=]
[=[        GGML_ASSERT(tile_rows > 0);
        const int processed_rows = use_fa512 ? tile_rows : Q_TILE_SZ;]=])
replace_once(OPS_TEXT [=[ggml_vec_scale_f32(Q_TILE_SZ * KV_TILE_SZ, KQ, scale);]=]
    [=[ggml_vec_scale_f32(processed_rows * KV_TILE_SZ, KQ, scale);]=])
replace_once(OPS_TEXT [=[                S[tq] += ggml_vec_soft_max_f32(KV_TILE_SZ, kq_row, kq_row, Mnew);]=]
[=[                S[tq] += use_fa512_softmax ? fa512::softmax(kq_row, Mnew)
                                         : ggml_vec_soft_max_f32(KV_TILE_SZ, kq_row, kq_row, Mnew);]=])
replace_once(OPS_TEXT [=[            for (int tq = 0; tq < Q_TILE_SZ; tq++) {
                float * kq_row = KQ + tq * KV_TILE_SZ;]=]
[=[            for (int tq = 0; tq < processed_rows; tq++) {
                float * kq_row = KQ + tq * KV_TILE_SZ;]=])
replace_once(OPS_TEXT [=[            for (int tq = 0; tq < Q_TILE_SZ; tq++) {
                if (skip[tq]) {]=]
[=[            for (int tq = 0; tq < processed_rows; tq++) {
                if (skip[tq]) {]=])
# Wide eligibility requires unindexed full KV tiles. Every non-skipped
# tile fills both panels completely before its respective product.
replace_once(OPS_TEXT [=[        memset(K_f32, 0, DK * KV_TILE_SZ * sizeof(float));
        memset(V32,   0, KV_TILE_SZ * DV * sizeof(float));]=]
[=[        if (!use_fa512) {
            memset(K_f32, 0, DK * KV_TILE_SZ * sizeof(float));
            memset(V32,   0, KV_TILE_SZ * DV * sizeof(float));
        }]=])
# Mixed masks write every valid row. Uniform masks never read mask32.
replace_once(OPS_TEXT [=[        memset(mask32, 0, Q_TILE_SZ * KV_TILE_SZ * sizeof(float));]=]
[=[        if (!use_fa512_mask) memset(mask32, 0, Q_TILE_SZ * KV_TILE_SZ * sizeof(float));]=])
replace_once(OPS_TEXT [=[            if (mask) {
                bool can_skip = true;]=]
[=[            auto kind = fa512::mask_kind::mixed;
            if (use_fa512_mask && kv_tile == 64) {
                const char * first = (const char *)mask->data + iq1*mask->nb[1] + ic*mask->nb[0];
                kind = fa512::classify(first, mask->nb[1], tile_rows);
                if (kind == fa512::mask_kind::hidden) continue;
            }
            if (mask && kind == fa512::mask_kind::mixed) {
                bool can_skip = true;]=])
replace_once(OPS_TEXT [=[            if (mask) {
                ggml_vec_add_f32(tile_rows * KV_TILE_SZ, KQ, KQ, mask32);]=]
[=[            if (kind == fa512::mask_kind::visible) {
                // Preserve the original addition, including its effect on signed zeros.
                alignas(64) static constexpr float zero[KV_TILE_SZ] = {};
                for (int tq = 0; tq < tile_rows; ++tq) {
                    float * row = KQ + tq * KV_TILE_SZ;
                    ggml_vec_add_f32(KV_TILE_SZ, row, row, zero);
                }
            } else if (mask) {
                ggml_vec_add_f32(tile_rows * KV_TILE_SZ, KQ, KQ, mask32);]=])
# Precompute maxima from the final masked scores. Exceptional rows
# use b13171's ordered comparisons, and softmax keeps its original order.
replace_once(OPS_TEXT [=[            bool skip[Q_TILE_SZ] = {};]=]
[=[            float row_max[Q_TILE_SZ];
            const uint64_t ready = use_fa512_max ? fa512::max_rows(row_max, KQ, tile_rows) : 0;
            bool skip[Q_TILE_SZ] = {};]=])
replace_once(OPS_TEXT [=[                ggml_vec_max_f32(KV_TILE_SZ, &tile_max, kq_row);]=]
[=[                if (ready && (ready & (uint64_t(1) << tq))) {
                    tile_max = row_max[tq];
                } else {
                    ggml_vec_max_f32(KV_TILE_SZ, &tile_max, kq_row);
                }]=])
replace_once(OPS_TEXT [=[            for (int tk = 0; tk < kv_tile; tk++) {
                const char * k_data = (const char *)k->data + kv_row(ic + tk)*nbk1 + ik2*nbk2 + ik3*nbk3;]=]
[=[            if (use_fa512_pack && kv_tile == 64) {
                const char * first = (const char *)k->data + ic*nbk1 + ik2*nbk2 + ik3*nbk3;
                fa512::pack(K_f32, first, nbk1);
            } else for (int tk = 0; tk < kv_tile; tk++) {
                const char * k_data = (const char *)k->data + kv_row(ic + tk)*nbk1 + ik2*nbk2 + ik3*nbk3;]=])
replace_once(OPS_TEXT [=[            simd_gemm(KQ, (const float *)Q_q, K_f32, Q_TILE_SZ, DK, KV_TILE_SZ);]=]
[=[            if (use_fa512) {
                fa512::gemm<128,64>(KQ, (const float *)Q_q, K_f32, tile_rows);
            } else {
                simd_gemm(KQ, (const float *)Q_q, K_f32, Q_TILE_SZ, DK, KV_TILE_SZ);
            }]=])
replace_once(OPS_TEXT [=[            simd_gemm(VKQ32, KQ, V32, Q_TILE_SZ, KV_TILE_SZ, DV);]=]
[=[            if (use_fa512) {
                fa512::gemm<64,128>(VKQ32, KQ, V32, tile_rows);
            } else {
                simd_gemm(VKQ32, KQ, V32, Q_TILE_SZ, KV_TILE_SZ, DV);
            }]=])
replace_once(OPS_TEXT [=[            for (int64_t q_head = 0; q_head < neq2; q_head++) {
                ggml_compute_forward_flash_attn_ext_f16_one_chunk(
                    params, dst, q_head, q_head + 1, ic_start, ic_end,
                    chunk_partials, partial_stride);
            }]=] [=[            llmcpu_kv_chunk(params, dst, ic_start, ic_end, chunk_partials, partial_stride,
                             llmcpu_grouped_kv_requested());]=])
replace_once(OPS_TEXT "if (use_split_kv_path) {"
    "#include \"${CMAKE_CURRENT_SOURCE_DIR}/attention.inc\"\n    if (use_split_kv_path) {")
replace_once(OPS_TEXT "bool use_tiled = !use_ref &&"
    "bool use_tiled = !use_ref && !llmcpu_stable(neq1, 8) &&")
set(PRIVATE_OPS "${CMAKE_CURRENT_BINARY_DIR}/desktop-ops.cpp")
file(CONFIGURE OUTPUT "${PRIVATE_OPS}" CONTENT "#include \"${CMAKE_CURRENT_SOURCE_DIR}/rows.h\"\n#include \"${CMAKE_CURRENT_SOURCE_DIR}/rms.hpp\"\n#include \"${CMAKE_CURRENT_SOURCE_DIR}/topk.hpp\"\n#include \"${CMAKE_CURRENT_SOURCE_DIR}/qsa.hpp\"\n@OPS_TEXT@" @ONLY)
set_source_files_properties("${OPS}" TARGET_DIRECTORY ggml-cpu PROPERTIES HEADER_FILE_ONLY TRUE)
target_sources(ggml-cpu PRIVATE "${PRIVATE_OPS}")
if(LLMCPU_TEST_AVX2_ONLY)
    # The generated attention unit includes the AVX-512 attention functions.
    # Suppress their definitions in the isolated AVX2 build.
    set_source_files_properties("${PRIVATE_OPS}" TARGET_DIRECTORY ggml-cpu
        PROPERTIES COMPILE_DEFINITIONS LLMCPU_TEST_AVX2_ONLY)
elseif(WIN32)
    set_source_files_properties("${PRIVATE_OPS}" TARGET_DIRECTORY ggml-cpu
        PROPERTIES COMPILE_DEFINITIONS "LLMCPU_KV512_EXTERNAL;LLMCPU_FA512_EXTERNAL")
endif()

# Reuse the upstream expert router, activation quantizer and row mapping.
# The x86 Q4_K path currently visits every token with a separate GEMV.
set(REPACK "${CPU}/repack.cpp")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${REPACK}")
file(READ "${REPACK}" REPACK_TEXT)
# Verification can reuse a tile while keeping each vector's individual
# quantization and GEMV reduction order. Address the original output rows.
replace_once(REPACK_TEXT "for (int64_t i11 = ith * 4; i11 < ne11 - ne11 % 4; i11 += nth * 4) {" [=[
            const bool by_row = NB_COLS == 8 && INTER_SIZE == 8 &&
                                src0->type == GGML_TYPE_Q4_K && llmcpu_stable(ne11, 1);
            for (int64_t i11 = ith * 4; !by_row && i11 < ne11 - ne11 % 4; i11 += nth * 4) {
]=])
replace_once(REPACK_TEXT "const int64_t i11_processed = ne11 - ne11 % 4;"
    "const int64_t i11_processed = by_row ? 0 : ne11 - ne11 % 4;")
replace_once(REPACK_TEXT "if (nrows > 3) {" [=[
        const bool by_row = NB_COLS == 8 && INTER_SIZE == 8 &&
                            src0->type == GGML_TYPE_Q4_K && llmcpu_stable(ne11, 1);
        int done = int(nrows - nrows % 4);
        if (by_row) {
            struct Row { int i1, i2; } inputs[LLMCPU_VERIFY_LIMIT];
            GGML_ASSERT(nrows <= LLMCPU_VERIFY_LIMIT);
            for (int i=0; i<nrows; ++i) inputs[i] = {0, i};
            done = llmcpu_routed(inputs, nrows, ne00, src0_start, src0_end, src0_ptr, nb01, src1_ptr,
                                  1, 0, src1_col_stride, dst_ptr, 0, nb1);
        } else if (nrows > 3) {
]=])
replace_once(REPACK_TEXT "for (int iter = nrows - (nrows % 4); iter < nrows; iter++) {"
    "for (int iter = done; iter < nrows; iter++) {")
replace_once(REPACK_TEXT "for (int64_t i12 = 0; i12 < ne12; ++i12) {" [=[
        if (ne12 == 1 && NB_COLS == 8 && INTER_SIZE == 8 && !params->use_ref &&
                llmcpu_direct_experts(dst, ith, nth, true)) return;
        const int q4_grain = NB_COLS == 8 && INTER_SIZE == 8 && src0->type == GGML_TYPE_Q4_K &&
                             ne01 <= INT32_MAX && ne01*n_as <= INT32_MAX ? llmcpu_route_size(ne12) : 0;
        const auto mx = NB_COLS == 8 && INTER_SIZE == 8 && src0->type == GGML_TYPE_MXFP4 &&
                        !params->use_ref && params->threadpool && ne00 > 0 && ne00 <= INT32_MAX && ne00%32 == 0 &&
                        nb01 == size_t(ne00/32)*sizeof(block_mxfp4) ?
                        llmcpu_mx_prefill(ne12,ne11,ne01,n_as,nth) : llmcpu_mx_schedule{};
        const int llmcpu_grain = q4_grain ? q4_grain : mx.grain;
        if (llmcpu_grain && ith == 0) ggml_threadpool_chunk_set(params->threadpool, nth);
        // A gate/up projection has just one activation slot. Give each
        // worker a contiguous run of tokens before the existing barrier.
        if (ne11 == 1 && (q4_grain || mx.quantize_tokens)) {
            const int64_t first = mx.quantize_tokens ? ne12*ith/nth : ith;
            const int64_t end = mx.quantize_tokens ? ne12*(ith+1)/nth : ne12;
            const int step = mx.quantize_tokens ? 1 : nth;
            for (int64_t token = first; token < end; token += step)
                from_float((float *)((char *)src1->data + token*nb12), wdata + token*nbw2, ne10);
        } else for (int64_t i12 = 0; i12 < ne12; ++i12) {
]=])
replace_once(REPACK_TEXT "// compute each matrix multiplication in sequence"
    "#include \"${CMAKE_CURRENT_SOURCE_DIR}/route_tasks.inc\"")
replace_once(REPACK_TEXT "matrix_row_counts[i02] += 1;\n                }\n            }\n        }"
    "matrix_row_counts[i02] += 1;\n                }\n            }\n            llmcpu_hint(src0, matrix_row_counts, n_as, src1);\n        }")
replace_once(REPACK_TEXT "for (int ir1 = 0; ir1 < nr1; ir1++) {" [=[
            int ir1 = 0;
            if (NB_COLS == 8 && INTER_SIZE == 8 && src0->type == GGML_TYPE_Q4_K && nr1 >= 2) {
                ir1 = llmcpu_routed(&MMID_MATRIX_ROW(cur_a, 0), nr1, ne00, src0_cur_start, src0_cur_end,
                                    src0_cur, nb01, wdata, ne11, nbw1, nbw2, dst->data, nb1, nb2);
            } else if (NB_COLS==8 && INTER_SIZE==8 && src0->type==GGML_TYPE_MXFP4 && nr1>=2) {
                ir1 = llmcpu_mx_routed(&MMID_MATRIX_ROW(cur_a, 0), nr1, ne00, src0_cur_start, src0_cur_end,
                                       src0_cur, nb01, wdata, ne11, nbw1, nbw2, dst->data, nb1, nb2);
            }
            for (; ir1 < nr1; ++ir1) {
]=])
# Long Q4_K prompts can overrun L2 just rereading the quantized inputs.
# Tile both dimensions after the quantizer's original barrier. Do not cut a
# four-token interleaved input group or use this path on batched experts.
replace_once(REPACK_TEXT "while (current_chunk < nchunk0 * nchunk1) {" [=[
        if (NB_COLS == 8 && INTER_SIZE == 8 && !disable_chunking && ne12 == 1 &&
                src0->type == GGML_TYPE_Q4_K && ne00 <= 1048576 && ne01 <= 1048576 &&
                ne11 <= 32768 && ne01 % 8 == 0 && !llmcpu_stable(ne11, 1)) {
            if (const auto * config = llmcpu::q4_schedule(int(ne00),int(ne01),int(ne11))) {
                const llmcpu::MatrixPlan plan(int(ne01),int(ne11),8,config->rows,config->tokens,nth,config->tail);
                while (current_chunk < plan.jobs) {
                    const auto r = plan[current_chunk];
                    forward_mul_mat_one_chunk(params, dst, r.row, r.row+r.rows, r.col, r.col+r.cols);
                    current_chunk = ggml_threadpool_chunk_add(params->threadpool,1);
                }
                return;
            }
        }
        while (current_chunk < nchunk0 * nchunk1) {
]=])
set(PRIVATE_REPACK "${CMAKE_CURRENT_BINARY_DIR}/desktop-repack.cpp")
file(CONFIGURE OUTPUT "${PRIVATE_REPACK}" CONTENT "#include \"@CMAKE_CURRENT_SOURCE_DIR@/rows.h\"\n#include \"@CMAKE_CURRENT_SOURCE_DIR@/routes.hpp\"\n#include \"@CMAKE_CURRENT_SOURCE_DIR@/tiles.hpp\"\n@REPACK_TEXT@" @ONLY)
set_source_files_properties("${REPACK}" TARGET_DIRECTORY ggml-cpu PROPERTIES HEADER_FILE_ONLY TRUE)
target_sources(ggml-cpu PRIVATE "${PRIVATE_REPACK}")

set(MATMUL "${CPU}/ggml-cpu.c")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${MATMUL}")
file(READ "${MATMUL}" MATMUL_TEXT)
replace_once(MATMUL_TEXT "    const int64_t nr0_split = (ir0_end - ir0_start) / num_rows_per_vec_dot;" [=[
    // Keep ordinary singleton GGML tickets and the original output scale pass.
    if (!params->use_ref && type==GGML_TYPE_Q4_0 && vec_dot_type==GGML_TYPE_Q8_0 &&
        !src0->extra && num_rows_per_vec_dot==1 && dst->type==GGML_TYPE_F32 &&
        ne11==1 && ne12==1 && ne13==1 && ne02==1 && ne03==1 &&
        ir1_start==0 && ir1_end==1 &&
        llmcpu_q40raw_strip(ne00,(const char *)src0->data+ir0_start*nb01,nb01,
                            wdata,(float *)dst->data+ir0_start,ir0_end-ir0_start)) return;

    const int64_t nr0_split = (ir0_end - ir0_start) / num_rows_per_vec_dot;]=])
# The generic Q6_K tiled kernel takes over at eight inputs and changes
# the sum order. Keep normal tiling for prompts, but let verification
# share the same row-major integer dot products as one-token decoding.
replace_once(MATMUL_TEXT "if (ggml_compute_forward_mul_mat_tiled(params, dst))"
    "if (!llmcpu_stable(src1->ne[1], 1) && ggml_compute_forward_mul_mat_tiled(params, dst))")
replace_once(MATMUL_TEXT "if (ggml_compute_forward_mul_mat_id_tiled(params, dst,"
    "if (!llmcpu_stable(ne12, 1) && ggml_compute_forward_mul_mat_id_tiled(params, dst,")
replace_once(MATMUL_TEXT "ggml_compute_forward_mul_mat(params, tensor);" [=[
                if (tensor->ne[0] < 65536 || tensor->ne[1] > 16 ||
                    !llmcpu_structured_rows(params, tensor))
                    ggml_compute_forward_mul_mat(params, tensor);
]=])
replace_once(MATMUL_TEXT "float tmp[16];"
    "#include \"${CMAKE_CURRENT_SOURCE_DIR}/experts.inc\"\n    float tmp[16];")
# Raw (non-repacked) projections, e.g. Inkling's Q5_0 and Q8_0 down
# projections. Their expert rows are complete just before chunk reset.
replace_once(MATMUL_TEXT "void * wdata_cur = params->wdata;\n\n    if (src1->type != vec_dot_type) {" [=[
    if (ne12 == 1 && !params->use_ref && llmcpu_direct_experts(dst, ith, nth, false)) {
        ggml_compute_forward_mul_mat_id_scale(params, dst);
        return;
    }
    void * wdata_cur = params->wdata;

    if (src1->type != vec_dot_type) {
]=])
replace_once(MATMUL_TEXT "matrix_row_counts[i02] += 1;\n            }\n        }\n    }\n\n    // reset current_chunk"
    "matrix_row_counts[i02] += 1;\n            }\n        }\n        llmcpu_hint(src0, matrix_row_counts, n_as, src1);\n    }\n\n    // reset current_chunk")
set(RAW_MARKER "for (int cur_a = 0; cur_a < n_as; ++cur_a) {\n        const int64_t cne1 = matrix_row_counts[cur_a];")
replace_once(MATMUL_TEXT "${RAW_MARKER}"
    "#include \"${CMAKE_CURRENT_SOURCE_DIR}/raw_tasks.inc\"\n    ${RAW_MARKER}")
replace_once(MATMUL_TEXT "ggml_compute_forward_dsv4_hc_pre(params, tensor);"
    "if (!llmcpu_hc_pre(params, tensor)) ggml_compute_forward_dsv4_hc_pre(params, tensor);")
replace_once(MATMUL_TEXT "ggml_compute_forward_dsv4_hc_post(params, tensor);"
    "if (!llmcpu_hc_post(params, tensor)) ggml_compute_forward_dsv4_hc_post(params, tensor);")
replace_once(MATMUL_TEXT "ggml_compute_forward_gated_delta_net(params, tensor);"
    "if (!llmcpu_delta(params, tensor)) ggml_compute_forward_gated_delta_net(params, tensor);")
# Single-vector FP32 input is already in the required layout. The custom
# path partitions output pairs statically, before ggml's conversion barrier.
replace_once(MATMUL_TEXT "if (!params->use_ref && src1_cont) {" [=[
    if (!params->use_ref && src1_cont && (ne11 == 1 || llmcpu_stable(ne11, 2)) && ne12 == 1 && ne13 == 1 &&
        src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 &&
        nb01 % sizeof(float) == 0 && nb1 % sizeof(float) == 0 &&
        ((ne11 == 1 && src0->extra && llmcpu_upper_decode(params, src0, src1->data, dst->data)) ||
        llmcpu_dense(params, ne01, ne11, ne00, src0->data, nb01/sizeof(float),
                     src1->data, ne00, dst->data, nb1/sizeof(float),
                     src0->type, src1->type, dst->type))) {
        ggml_compute_forward_mul_mat_scale(params, dst);
        return;
    }
    if (!params->use_ref && src1_cont) {
]=])

# MSVC's fallback for relaxed loads in this ggml revision uses a locked
# compare/exchange even when polling. Select the read-only path per pool.
replace_once(MATMUL_TEXT "struct ggml_threadpool {"
    "struct ggml_threadpool {\n    struct llmcpu_verify_range llmcpu_verify;\n    int llmcpu_sync;\n#ifdef __linux__\n    unsigned llmcpu_spins;\n#endif")
replace_once(MATMUL_TEXT "bool disposable_threadpool = false;" [=[
    const struct llmcpu_verify_range verification = llmcpu_get_verify();
    bool disposable_threadpool = false;
]=])
replace_once(MATMUL_TEXT "#ifdef GGML_USE_OPENMP\n    if (n_threads > 1) {\n        #pragma omp parallel num_threads(n_threads)" [=[
    threadpool->llmcpu_verify = verification;
#ifdef GGML_USE_OPENMP
    if (n_threads > 1) {
        #pragma omp parallel num_threads(n_threads)
]=])
replace_once(MATMUL_TEXT "const struct ggml_cgraph * cgraph = tp->cgraph;" [=[
    llmcpu_set_verify(tp->llmcpu_verify);
    const struct ggml_cgraph * cgraph = tp->cgraph;
]=])
replace_once(MATMUL_TEXT "threadpool->n_barrier        = 0;" [=[
        threadpool->n_barrier        = 0;
#ifdef LLMCPU_LINUX_FUTEX
        threadpool->llmcpu_sync = llmcpu_pool_sync(tpp->cpumask, GGML_MAX_N_THREADS, tpp->n_threads,
                                                    tpp->strict_cpu, &threadpool->llmcpu_spins);
#else
        threadpool->llmcpu_sync = llmcpu_sync_mode();
#endif
]=])
# A shared CPU mask may replace taskset or be clipped by a cpuset. Ask
# the first secondary worker after ggml binds it, before publishing the
# pool. This works even when worker zero starts paused with another mask.
set(BIND_WORKER [=[    if (ggml_thread_cpumask_is_valid(state->cpumask)) {
        ggml_thread_apply_affinity(state->cpumask);
    }]=])
replace_once(MATMUL_TEXT "${BIND_WORKER}" "
#ifdef LLMCPU_LINUX_FUTEX
    const bool bound = ggml_thread_cpumask_is_valid(state->cpumask) &&
                       ggml_thread_apply_affinity(state->cpumask);
    if (state->ith == 1) llmcpu_worker_bound(threadpool, bound);
#else
${BIND_WORKER}
#endif")
set(FIRST_WORKER [=[        int32_t rc = ggml_thread_create(&workers[j].thrd, NULL, ggml_graph_compute_secondary_thread, &workers[j]);
        GGML_ASSERT(rc == 0);]=])
replace_once(MATMUL_TEXT "${FIRST_WORKER}" "
#ifdef LLMCPU_LINUX_FUTEX
        const bool check_mask = j == 1 && threadpool->llmcpu_sync == LLMCPU_SYNC_ON_BIND;
#endif
${FIRST_WORKER}
#ifdef LLMCPU_LINUX_FUTEX
        if (check_mask) llmcpu_wait_for_binding(threadpool);
#endif")
replace_once(MATMUL_TEXT "void ggml_barrier(struct ggml_threadpool * tp) {" [=[
#include "@LLMCPU_SYNC_SOURCE@"
void ggml_barrier(struct ggml_threadpool * tp) {
#ifdef LLMCPU_LINUX_FUTEX
    if (tp->llmcpu_sync == 4) {
        llmcpu_linux_barrier(&tp->n_graph, &tp->n_barrier, &tp->n_barrier_passed,
                             GGML_THREADPOOL_N_THREADS_MASK, tp->llmcpu_spins);
        return;
    }
#endif
    if (tp->llmcpu_sync & 1) {
        llmcpu_barrier(&tp->n_graph, &tp->n_barrier, &tp->n_barrier_passed, GGML_THREADPOOL_N_THREADS_MASK);
        return;
    }
]=])
string(REPLACE "@LLMCPU_SYNC_SOURCE@" "${CMAKE_CURRENT_SOURCE_DIR}/sync.inc" MATMUL_TEXT "${MATMUL_TEXT}")
replace_once(MATMUL_TEXT "atomic_load_explicit(&tp->abort, memory_order_relaxed) != node_n"
    "llmcpu_read_word(tp, &tp->abort) != node_n")
replace_once(MATMUL_TEXT "int n_graph   = atomic_load_explicit(&threadpool->n_graph, memory_order_relaxed);"
    "int n_graph   = llmcpu_read_word(threadpool, &threadpool->n_graph);")

# Optional cooperation between CPU-only processes on the same Windows
# desktop. Acquire outside the worker team and release after the final
# barrier, even when graph execution returned an error.
if(WIN32)
    replace_once(MATMUL_TEXT "    int llmcpu_sync;"
        "    int llmcpu_sync;\n    void * llmcpu_gate;\n    bool llmcpu_gate_seen;")
    replace_once(MATMUL_TEXT "        threadpool->llmcpu_sync = llmcpu_sync_mode();" [=[
        threadpool->llmcpu_sync = llmcpu_sync_mode();
#ifndef GGML_USE_OPENMP
        threadpool->llmcpu_gate = llmcpu_gate_open();
        threadpool->llmcpu_gate_seen = false;
#endif
]=])
    replace_once(MATMUL_TEXT "    ggml_cond_destroy(&threadpool->cond);" [=[
    ggml_cond_destroy(&threadpool->cond);
    llmcpu_gate_close(threadpool);
]=])
    replace_once(MATMUL_TEXT "    ggml_graph_compute_kickoff(threadpool, n_threads);" [=[
    const bool held = llmcpu_gate_enter(threadpool,n_threads);
    ggml_graph_compute_kickoff(threadpool, n_threads);
]=])
    replace_once(MATMUL_TEXT "    // This is a work thread too\n    ggml_graph_compute_thread(&threadpool->workers[0]);" [=[
    ggml_graph_compute_thread(&threadpool->workers[0]);
    if (held) llmcpu_gate_leave(threadpool);
]=])
endif()

# Right after ggml's activation-quantization barrier, before it tries its
# own SGEMM. The chunk counter is already initialized by the main worker.
set(MARKER "#if GGML_USE_LLAMAFILE\n    if (!params->use_ref && src1->type != vec_dot_type) {")
replace_once(MATMUL_TEXT "${MARKER}" "#include \"${CMAKE_CURRENT_SOURCE_DIR}/matrix.inc\"\n${MARKER}")
replace_once(MATMUL_TEXT "#include \"tiled/tiled.h\""
       "#include \"tiled/tiled.h\"\n#include \"${CMAKE_CURRENT_SOURCE_DIR}/rows.h\"")
# Either pool can run first when small prompts bypass the batch pool. An
# initially active, strictly pinned batch pool otherwise leaves the main
# worker sharing a core with a polling worker on the first long prompt.
replace_once(MATMUL_TEXT "return ggml_threadpool_new_impl(tpp, NULL, NULL);" [=[
    struct ggml_threadpool_params initial = *tpp;
    if (llmcpu_batch_min() > 2 || getenv("LLMCPU_POOL_ASLEEP")) initial.paused = true;
    return ggml_threadpool_new_impl(&initial, NULL, NULL);
]=])
set(PRIVATE_MATMUL "${CMAKE_CURRENT_BINARY_DIR}/desktop-matmul.c")
option(LLMCPU_PROFILE "Log per-graph operator times in microseconds" OFF)
if(LLMCPU_PROFILE)
    set_target_properties(llama-server PROPERTIES OUTPUT_NAME "llama-server-profile")
    replace_once(MATMUL_TEXT "static thread_ret_t ggml_graph_compute_thread(void * data) {"
        "#include \"${CMAKE_CURRENT_SOURCE_DIR}/profile.h\"\nstatic thread_ret_t ggml_graph_compute_thread(void * data) {\n    struct llmcpu_profile profile = {0};\n    profile.trace = getenv(\"LLMCPU_TRACE_MATRICES\") != NULL;\n    profile.sparsity = getenv(\"LLMCPU_TRACE_ZEROS\") != NULL;")
    replace_once(MATMUL_TEXT "const int n_fused = ggml_cpu_try_fuse_ops("
        "if (state->ith == 0) llmcpu_begin(&profile, node);\n        const int n_fused = ggml_cpu_try_fuse_ops(")
    replace_once(MATMUL_TEXT "            ggml_barrier(state->threadpool);\n        }\n    }"
        "            ggml_barrier(state->threadpool);\n        }\n        if (state->ith == 0) llmcpu_record(&profile, node);\n    }\n    if (state->ith == 0) llmcpu_print_profile(&profile);")
endif()
file(CONFIGURE OUTPUT "${PRIVATE_MATMUL}" CONTENT "@MATMUL_TEXT@" @ONLY)
set_source_files_properties("${MATMUL}" TARGET_DIRECTORY ggml-cpu PROPERTIES HEADER_FILE_ONLY TRUE)
target_sources(ggml-cpu PRIVATE "${PRIVATE_MATMUL}")
set_source_files_properties("${LLAMA}/common/ngram-map.cpp" TARGET_DIRECTORY llama-common
    PROPERTIES COMPILE_DEFINITIONS "common_ngram_simple_draft=stock_ngram_simple_draft")
target_sources(llama-common PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/suffix.cpp")

# Give a neural drafter its own persistent ggml workers. The original
# path leaves the draft context without a pool, creating threads on every
# graph. Idle draft workers sleep while the target verifies a proposal.
set(DRAFT "${LLAMA}/common/speculative.cpp")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${DRAFT}")
file(READ "${DRAFT}" DRAFT_TEXT)
# Editing a document can supply much longer candidates than a short
# repeated suffix. Keep the guess on this speculator and discard it
# at the next request. Only the normal target sampler accepts tokens.
string(PREPEND DRAFT_TEXT "#include \"${CMAKE_CURRENT_SOURCE_DIR}/lookup_budget.hpp\"\n")
string(PREPEND DRAFT_TEXT "#include \"${CMAKE_CURRENT_SOURCE_DIR}/schema_forecast.hpp\"\n")
replace_once(DRAFT_TEXT "    common_ngram_simple_config config;" [=[
    common_ngram_simple_config config;
    llama_context * splice_ctx = nullptr;
    llmcpu::Splice splice;
    bool schema_source = false;
    llmcpu::SchemaForecast schema_forecast;
    llmcpu::LookupBudget lookup;
    bool cost_lookup = false;
]=])
replace_once(DRAFT_TEXT "        , params(params.ngram_simple)
        , config(config)
    {" [=[
        , params(params.ngram_simple)
        , config(config)
    {
        const char * mode = std::getenv("LLMCPU_SUFFIX");
        const char * source = std::getenv("LLMCPU_SCHEMA_SOURCE");
        schema_source = mode && !std::strcmp(mode,"schema") && source && !std::strcmp(source,"1") &&
                        std::getenv("LLMCPU_QWEN_GRAMMAR");
        if (n_seq == 1 && mode && (schema_source || !std::strcmp(mode,"splice") || !std::strcmp(mode,"extrapolate")))
            splice_ctx = params.draft.ctx_tgt;
        const char * cost = std::getenv("LLMCPU_LOOKUP_BUDGET");
        const char * stock = std::getenv("LLMCPU_STOCK");
        const char * stable = std::getenv("LLMCPU_STABLE");
        // b13171 appends explicit --spec-type entries to a default NONE.
        // No other real speculator can consume or extend these guesses.
        const bool only_lookup = std::all_of(params.types.begin(),params.types.end(),[](auto type) {
            return type==COMMON_SPECULATIVE_TYPE_NONE || type==COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE;
        });
        if (schema_source && splice_ctx)
            schema_forecast = llmcpu::SchemaForecast::configured(only_lookup);
        cost_lookup = splice_ctx && !schema_source && only_lookup &&
                      cost && !std::strcmp(cost,"1") && stock && !std::strcmp(stock,"0") &&
                      stable && !std::strcmp(stable,"15");
        if (cost_lookup && std::getenv("LLMCPU_TRACE")) std::fprintf(stderr,"llmcpu lookup budget\n");
]=])
replace_once(DRAFT_TEXT [=[                this->params.size_n, this->params.size_m, this->params.min_hits);
    }

    void begin(llama_seq_id /*seq_id*/, const llama_tokens & /*prompt*/) override {
        // noop
    }]=] [=[                this->params.size_n, this->params.size_m, this->params.min_hits);
    }

    void begin(llama_seq_id /*seq_id*/, const llama_tokens & prompt) override {
        if (splice_ctx) splice.begin(splice_ctx,prompt);
        if (schema_source) schema_forecast.begin();
        if (cost_lookup) lookup={};
    }]=])
replace_once(DRAFT_TEXT "*dp.result = common_ngram_simple_draft(config, *dp.prompt, dp.id_last);" [=[
            if (splice_ctx && dp.temp == 0 && !dp.result_q) {
                if (schema_source) {
                    // The sampler builds and consumes this queue on the
                    // drafting thread. Only the target can accept a token.
                    extern thread_local bool llmcpu_schema_active;
                    extern thread_local llama_tokens llmcpu_schema_guess;
                    if (llmcpu_schema_active && splice.needs_refit()) {
                        splice.refit(splice_ctx,*dp.prompt,dp.id_last);
                        schema_forecast.extend(splice,splice_ctx,*dp.prompt,dp.id_last,
                                               config.size_ngram,config.size_mgram,llmcpu_schema_guess);
                    }
                    *dp.result=common_ngram_simple_draft(config,*dp.prompt,dp.id_last);
                    continue;
                }
                using Clock = llmcpu::LookupBudget::Clock;
                const auto now = cost_lookup ? Clock::now() : Clock::time_point{};
                if (splice.needs_refit()) splice.refit(splice_ctx,*dp.prompt,dp.id_last);
                *dp.result = splice.propose(*dp.prompt,dp.id_last,config.size_ngram,config.size_mgram);
                const bool plan = !dp.result->empty();
                if (!plan) {
                    const auto cap=splice.fallback_limit(dp.prompt->size(),config.size_mgram);
                    auto limited=config;
                    limited.size_mgram=uint16_t(cap);
                    if (cap<config.size_mgram && std::getenv("LLMCPU_TRACE"))
                        std::fprintf(stderr,"llmcpu bounded fallback %u\n",unsigned(cap));
                    *dp.result=common_ngram_simple_draft(limited,*dp.prompt,dp.id_last);
                }
                if (cost_lookup) {
                    const auto before=dp.result->size();
                    const bool exact=plan && splice.aligned(*dp.prompt,dp.id_last);
                    lookup.submit(*dp.prompt,dp.id_last,*dp.result,dp.n_max,plan,exact,now);
                    if (before && std::getenv("LLMCPU_TRACE_DRAFT"))
                        std::fprintf(stderr,"llmcpu lookup prefix %zu %zu %d %d\n",before,dp.result->size(),int(plan),int(exact));
                }
                continue;
            }
            *dp.result = common_ngram_simple_draft(config, *dp.prompt, dp.id_last);
]=])
replace_once(DRAFT_TEXT [=[const llama_token id_sampled = common_sampler_sample(smpl, ctx_dft, i_last[seq_id], true);
                const float * h_row = llama_get_embeddings_nextn_ith(ctx_dft, i_last[seq_id]);

                const auto * cur_p = common_sampler_get_candidates(smpl, true);]=] [=[
                // The greedy MTP path only reads the best proposal. Keep
                // all candidates when probability or confidence is needed.
                llama_token_data best{LLAMA_TOKEN_NULL, 0.0f, 1.0f};
                llama_token_data_array one{&best, 1, 0, true};
                static const bool fast = std::getenv("LLMCPU_DRAFT_FAST") != nullptr;
                if (fast && !params.backend_sampling && !params.probabilistic &&
                    !dparams.at(seq_id).result_q && params.p_min == 0.0f) {
                    const auto * vocab = llama_model_get_vocab(llama_get_model(ctx_dft));
                    if (const float * scores = llama_get_logits_ith(ctx_dft, i_last[seq_id])) {
                        best.id = llmcpu_unique_max(llama_vocab_n_tokens(vocab), scores);
                        if (best.id >= 0) {
                            best.logit = scores[best.id];
                            static const bool traced = [] {
                                if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr, "llmcpu MTP greedy AVX2\n");
                                return true;
                            }();
                            (void) traced;
                        }
                    }
                }
                const llama_token id_sampled = best.id >= 0 ? best.id :
                        common_sampler_sample(smpl, ctx_dft, i_last[seq_id], true);
                const float * h_row = llama_get_embeddings_nextn_ith(ctx_dft, i_last[seq_id]);
                const auto * cur_p = best.id >= 0 ? &one : common_sampler_get_candidates(smpl, true);
]=])
replace_once(DRAFT_TEXT "llama_context_ptr context;"
    "common_threadpools workers;\n    llama_context_ptr context;")
replace_once(DRAFT_TEXT "auto cparams = common_context_params_to_llama(params);" [=[
    const bool llmcpu_workers = std::getenv("LLMCPU_DRAFT_POOL") != nullptr;
    if (llmcpu_workers) {
        const auto & draft = params.speculative.draft;
        if (draft.cpuparams.n_threads > 0) params.cpuparams.n_threads = draft.cpuparams.n_threads;
        if (draft.cpuparams_batch.n_threads > 0) params.cpuparams_batch.n_threads = draft.cpuparams_batch.n_threads;
        params.cpuparams.poll = params.cpuparams_batch.poll = 0;
    }
    auto cparams = common_context_params_to_llama(params);
]=])
replace_once(DRAFT_TEXT "        pimpl->context.reset(ctx_dft);\n    }\n}" [=[
        pimpl->context.reset(ctx_dft);
    }
    if (llmcpu_workers && pimpl->context) {
        pimpl->workers.init(pimpl->context.get(), params);
        std::fprintf(stderr, "llmcpu persistent draft workers %d %d\n",
                     params.cpuparams.n_threads, params.cpuparams_batch.n_threads);
    }
}
]=])
# process() shifts target states by one row and runs before begin().
# The first token of a fresh sequence has no predecessor. Reset here
# for host and device rows, preserving restored prefixes and ubatches.
replace_once(DRAFT_TEXT [=[                    if (i_batch_beg[seq_id] < 0) {
                        i_batch_beg[seq_id] = k;
                    }]=] [=[                    if (i_batch_beg[seq_id] < 0) {
                        i_batch_beg[seq_id] = k;
                        if (!is_mem_shared && batch_in.tokens[k].pos[0] == 0) {
                            auto & predecessor = pending_h[seq_id];
                            std::fill(predecessor.begin(), predecessor.end(), 0.0f);
                            if (std::getenv("LLMCPU_TRACE"))
                                std::fprintf(stderr,"llmcpu MTP fresh predecessor\n");
                        }
                    }]=])
# Context-local candidates are visible only to the single greedy MTP
# drafter. Reset before sampling the prompt and release at shutdown.
replace_once(DRAFT_TEXT "    ~common_speculative_impl_draft_mtp() override {" [=[
    ~common_speculative_impl_draft_mtp() override {
        llmcpu_recent_begin(nullptr);
]=])
replace_once(DRAFT_TEXT [=[    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        // reset here rather than per round, or two identical requests differ]=] [=[
    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        if (n_seq == 1) llmcpu_recent_begin(params.ctx_tgt);
]=])
# Limit only single-sequence greedy proposals. The target verifier and
# the probabilistic/rejection-sampling path remain unchanged.
replace_once(DRAFT_TEXT "common_time_meas tm(impl->t_begin_us, !impl->gen_perf);" [=[
        if (spec->dparams.size() == 1) llmcpu::window().reset();
        common_time_meas tm(impl->t_begin_us, !impl->gen_perf);
]=])
replace_once(DRAFT_TEXT "impl->draft(dparams);" [=[
            const bool neural = impl->type == COMMON_SPECULATIVE_TYPE_DRAFT_MTP ||
                                impl->type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK;
            if (neural && dparams.size() == 1 && dparams[0].drafting && !dparams[0].result_q &&
                dparams[0].temp == 0 && llmcpu::window().skip(llmcpu_recent_gap())) continue;
            if (impl->type == COMMON_SPECULATIVE_TYPE_DRAFT_MTP && dparams.size() == 1) {
                const auto & dp = dparams[0];
                llmcpu_recent_publish(dp.prompt,dp.id_last,dp.drafting && dp.temp == 0 && !dp.result_q);
            }
            impl->draft(dparams);
            if (neural && dparams.size() == 1 && std::getenv("LLMCPU_DRAFT_EXTEND")) {
                const auto & dp = dparams[0];
                if (dp.drafting && !dp.result_q && dp.temp == 0 && dp.prompt && dp.result && !dp.result->empty()) {
                    for (const auto & other : spec->impls) {
                        if (other->type != COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE || other->n_max <= 0) continue;
                        const int limit = dp.n_max > 0 ? std::min<int>(dp.n_max,other->n_max) : other->n_max;
                        const auto added = llmcpu::extend_neural(*dp.prompt,dp.id_last,*dp.result,limit);
                        static const bool trace = std::getenv("LLMCPU_TRACE") != nullptr;
                        static const bool active = [] {
                            if (trace) std::fprintf(stderr,"llmcpu hybrid suffix vote AVX2\n");
                            return true;
                        }();
                        (void)active;
                        static thread_local bool seen = false;
                        if (trace && added && !seen) {
                            std::fprintf(stderr,"llmcpu extended neural draft\n");
                            seen = true;
                        }
                        break;
                    }
                }
            }
]=])
replace_once(DRAFT_TEXT "auto & dparams = spec->dparams;"
    "auto & dparams = spec->dparams;\n    if (dparams.size() == 1) llmcpu::window().begin();")
replace_once(DRAFT_TEXT "impl->n_gen_tokens += result.size();"
    "impl->n_gen_tokens += result.size();\n                    if (dparams.size() == 1) llmcpu::window().submit(int(result.size()));")
replace_once(DRAFT_TEXT "common_speculative_impl * impl = spec->impl_last[seq_id];"
    "common_speculative_impl * impl = spec->impl_last[seq_id];\n    if (impl && spec->dparams.size() == 1) llmcpu::window().accept(n_accepted);")
replace_once(DRAFT_TEXT [=[if (params.n_max <= (int) result.size()) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                if (chain_heads) {]=] [=[const bool end_window = n_seq == 1 && !dp.result_q && !params.probabilistic &&
                    !chain_heads && llmcpu::window().done(*cur_p, int(result.size()), params.n_min, dp.n_max);
                if (end_window || params.n_max <= (int) result.size()) {
                    // The server discards all draft KV rows from this call
                    // before running the target and catching up the draft.
                    if (end_window && llmcpu::window().trim)
                        result.resize(llmcpu::window().trim_mtp(int(result.size()), params.n_min));
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                if (chain_heads) {]=])
replace_once(DRAFT_TEXT [=[const llama_token id = cur_p->data[0].id;

                common_sampler_accept(smpl, id, true);

                result.push_back(id);
            }

            if (result.size() < (size_t) params.n_min) {]=] [=[const llama_token id = cur_p->data[0].id;

                common_sampler_accept(smpl, id, true);

                result.push_back(id);
                if (n_seq == 1 && !dp.result_q && !params.probabilistic &&
                    llmcpu::window().done(*cur_p, int(result.size()), params.n_min, dp.n_max)) break;
            }

            if (result.size() < (size_t) params.n_min) {]=])
include(dspark.cmake)
set(PRIVATE_DRAFT "${CMAKE_CURRENT_BINARY_DIR}/desktop-speculative.cpp")
file(CONFIGURE OUTPUT "${PRIVATE_DRAFT}" CONTENT "#include \"${CMAKE_CURRENT_SOURCE_DIR}/recent.hpp\"\n#include \"${CMAKE_CURRENT_SOURCE_DIR}/draft.hpp\"\n#include \"${CMAKE_CURRENT_SOURCE_DIR}/splice.hpp\"\n#include \"${CMAKE_CURRENT_SOURCE_DIR}/consensus.hpp\"\n#include <cstring>\nextern \"C\" int llmcpu_unique_max(int, const float *);\n@DRAFT_TEXT@" @ONLY)
set_source_files_properties("${DRAFT}" TARGET_DIRECTORY llama-common PROPERTIES HEADER_FILE_ONLY TRUE)
target_sources(llama-common PRIVATE "${PRIVATE_DRAFT}")

# Limit the MTP shortcut to single-layer Qwen draft graphs. Their
# verification pass consumes the target hidden states and writes only KV.
foreach(arch qwen35 qwen4exp)
    set(SOURCE "${LLAMA}/src/models/${arch}.cpp")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${SOURCE}")
    file(READ "${SOURCE}" ARCH_TEXT)
    string(FIND "${ARCH_TEXT}" "llama_model_${arch}::graph_mtp::graph_mtp(" offset)
    if(offset LESS 1)
        message(FATAL_ERROR "Missing ${arch} prediction head")
    endif()
    string(SUBSTRING "${ARCH_TEXT}" 0 ${offset} MAIN_GRAPH)
    string(SUBSTRING "${ARCH_TEXT}" ${offset} -1 MTP_GRAPH)
    replace_once(MAIN_GRAPH "cur = build_lora_mm(model.output, cur);" [=[
    cur = build_lora_mm(model.output, cur);
    if (loras->empty() && !cparams.training && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT)
        cur = llmcpu_screen(ctx0, cur, model.vocab, 0.0f);
]=])
    replace_once(MTP_GRAPH "ggml_tensor * inp_out_ids = build_inp_out_ids();" [=[
    const bool catchup = llmcpu_mtp_catchup(n_outputs, cparams);
    ggml_tensor * inp_out_ids = catchup ? nullptr : build_inp_out_ids();
]=])
    if(arch STREQUAL "qwen35")
        replace_once(MTP_GRAPH "cur = build_lora_mm(head_w, cur);" [=[
    auto * shortlist = (!model.d2t && loras->empty()) ? llmcpu_mtp_head(ctx0, cparams, head_w, cur) : nullptr;
    cur = shortlist ? shortlist : build_lora_mm(head_w, cur);
]=])
        replace_once(MTP_GRAPH "Kcur = build_rope(Kcur, inp_pos, il);" [=[
    Kcur = build_rope(Kcur, inp_pos, il);
    if (catchup && llmcpu_mtp_store(ctx0, gf, inp_attn, Kcur, Vcur, il)) return;
]=])
        replace_once(MTP_GRAPH "cb(cur, \"mtp_attn_pregate\", il);"
            "if (catchup) return;\n    cb(cur, \"mtp_attn_pregate\", il);")
    else()
        # Only the row-list path consumes scores through a visibility
        # predicate. The training and evaluation callbacks see real scores.
        replace_once(MTP_GRAPH "ggml_tensor * top_k = ggml_top_k(ctx0, score, n_top_pool);" [=[
    ggml_tensor * top_k = ggml_top_k(ctx0, score, n_top_pool);
    const int pool_mode = inp_kpool->n_group && !cparams.training && !cparams.cb_eval ?
                          llmcpu::qsa::mode() : 0;
    if (pool_mode >= 2) llmcpu::qsa::tag(top_k,score,pool_mode);
]=])
        replace_once(MTP_GRAPH "const int64_t n_res   = llm_graph_input_kpool::n_sel_rows(inp_kpool->n_sel, n_group);" [=[
        int64_t n_res = llm_graph_input_kpool::n_sel_rows(inp_kpool->n_sel, n_group);
        if (pool_mode) n_res = llmcpu::qsa::compact(n_res,n_pool,n_top_pool,kpool,
                                                     n_group,inp_kpool->tail_idxs->ne[0]);
]=])
        replace_once(MTP_GRAPH "cur = build_lora_mm(model.output, cur);" [=[
    auto * shortlist = loras->empty() ? llmcpu_mtp_head(ctx0, cparams, model.output, cur) : nullptr;
    cur = shortlist ? shortlist : build_lora_mm(model.output, cur);
]=])
        replace_once(MTP_GRAPH "cur    = build_layer_attn(inp_hyb->get_attn(), mctx_hyb, inp_kpool, cur, inp_pos, il);" [=[
    cur = build_layer_attn(inp_hyb->get_attn(), mctx_hyb, inp_kpool, cur, inp_pos, il);
    if (catchup) return;
]=])
        replace_once(MTP_GRAPH "if (sel) {\n        cur = build_attn_qsa" [=[
    // build_qsa_sel expands both indexer writes before returning the
    // selection. Only the attention output and the FFN can be discarded.
    if (il == (int)hparams.n_layer() && llmcpu_mtp_catchup(n_outputs, cparams) &&
        llmcpu_mtp_store(ctx0, gf, inp, Kcur, Vcur, il)) return nullptr;
    if (sel) {
        cur = build_attn_qsa]=])
    endif()
    set(PRIVATE_GRAPH "${CMAKE_CURRENT_BINARY_DIR}/desktop-${arch}.cpp")
    file(CONFIGURE OUTPUT "${PRIVATE_GRAPH}"
        CONTENT "#include \"@CMAKE_CURRENT_SOURCE_DIR@/mtp.hpp\"\n#include \"@CMAKE_CURRENT_SOURCE_DIR@/qsa.hpp\"\n@MAIN_GRAPH@@MTP_GRAPH@" @ONLY)
    set_source_files_properties("${SOURCE}" TARGET_DIRECTORY llama PROPERTIES HEADER_FILE_ONLY TRUE)
    set_source_files_properties("${PRIVATE_GRAPH}" TARGET_DIRECTORY llama
        PROPERTIES INCLUDE_DIRECTORIES "${LLAMA}/src/models")
    target_sources(llama PRIVATE "${PRIVATE_GRAPH}")
endforeach()

# The padded Inkling head additionally applies a monotone logit cap.
set(INK "${LLAMA}/src/models/inkling2.cpp")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${INK}")
file(READ "${INK}" INK_TEXT)
replace_once(INK_TEXT "    ggml_tensor * out = ggml_ssm_conv(ctx0, x, weight);" [=[
    if (!cparams.training && llmcpu_conv_enabled(weight)) {
        if (auto * filtered = llmcpu_conv4(ctx0, cur, x, weight, dynamic)) {
            ggml_build_forward_expand(gf, filtered);
            return filtered;
        }
    }
    ggml_tensor * out = ggml_ssm_conv(ctx0, x, weight);
]=])
# The depth axis in Inkling is very short. Keep its normalized states
# in their original rows instead of repeating queries, concatenating
# states and transposing the stack for the second matrix product.
replace_once(INK_TEXT "    ggml_tensor * states = mix_stack({cur});" [=[
    if (!cparams.training && blocks.size() < 8 && llmcpu_depth_enabled(query)) {
        ggml_tensor * rows[8];
        int depth = 0;
        for (auto it = blocks.rbegin(); it != blocks.rend(); ++it) rows[depth++] = mix_stack({*it});
        rows[depth++] = mix_stack({cur});
        if (auto * mixed = llmcpu_depth_mix(ctx0, rows, depth, query, 1.0f/sqrtf(n_embd), llmcpu_depth_planes())) return mixed;
    }
    ggml_tensor * states = mix_stack({cur});
]=])
replace_once(INK_TEXT
    "ggml_reshape_2d(ctx0, ggml_cont(ctx0, ggml_view_3d(ctx0, messages, 1, n_embd, n_tokens, messages->nb[1], messages->nb[2], ctrl*messages->nb[0])), n_embd, n_tokens)"
    "llmcpu_depth_column(ctx0, messages, ctrl)")
replace_once(INK_TEXT
    "ggml_reshape_2d(ctx0, ggml_cont(ctx0, ggml_view_3d(ctx0, mixed, 1, n_embd, n_tokens, mixed->nb[1], mixed->nb[2], (is_swa ? 0 : j)*mixed->nb[0])), n_embd, n_tokens)"
    "llmcpu_depth_column(ctx0, mixed, is_swa ? 0 : j)")
replace_once(INK_TEXT [=[
    ggml_tensor * gate = ggml_concat(ctx0, ggml_reshape_3d(ctx0, cur, n_embd, 1, n_tokens), ggml_reshape_3d(ctx0, message, n_embd, 1, n_tokens), 1);
    gate = ggml_reshape_2d(ctx0, ggml_rms_norm(ctx0, gate, 1e-6f), 2*n_embd, n_tokens);
]=] [=[
    ggml_tensor * gate = !cparams.training && llmcpu_rms_pair_enabled(loop.ctrl_down[ctrl])
                      ? llmcpu_rms_pair(ctx0, cur, message) : nullptr;
    if (!gate) {
        gate = ggml_concat(ctx0, ggml_reshape_3d(ctx0, cur, n_embd, 1, n_tokens), ggml_reshape_3d(ctx0, message, n_embd, 1, n_tokens), 1);
        gate = ggml_reshape_2d(ctx0, ggml_rms_norm(ctx0, gate, 1e-6f), 2*n_embd, n_tokens);
    }
]=])
replace_once(INK_TEXT [=[
    ggml_tensor * gain   = ggml_tanh(ctx0, build_lora_mm(loop.ctrl_gain[ctrl],   gate));
    ggml_tensor * forget = ggml_tanh(ctx0, build_lora_mm(loop.ctrl_forget[ctrl], gate));
]=] [=[
    ggml_tensor * gain   = build_lora_mm(loop.ctrl_gain[ctrl], gate);
    ggml_tensor * forget = build_lora_mm(loop.ctrl_forget[ctrl], gate);
    if (loras->empty() && !cparams.training) {
        const int mode = llmcpu_controller_mode(loop.ctrl_gain[ctrl], loop.ctrl_forget[ctrl]);
        if (auto * fused = llmcpu_controller(ctx0, cur, message, gain, forget, mode, llmcpu_gate_enabled())) return fused;
    }
    gain   = ggml_tanh(ctx0, gain);
    forget = ggml_tanh(ctx0, forget);
]=])
replace_once(INK_TEXT "cur = build_lora_mm(model.output, cur);" [=[
    cur = build_lora_mm(model.output, cur);
    if (loras->empty() && !cparams.training && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT)
        cur = llmcpu_screen(ctx0, cur, model.vocab, hparams.f_final_logit_softcapping);
]=])
set(PRIVATE_INK "${CMAKE_CURRENT_BINARY_DIR}/desktop-inkling2.cpp")
file(CONFIGURE OUTPUT "${PRIVATE_INK}"
    CONTENT "#include \"@CMAKE_CURRENT_SOURCE_DIR@/screen.hpp\"\n#include \"@CMAKE_CURRENT_SOURCE_DIR@/depth.hpp\"\n#include \"@CMAKE_CURRENT_SOURCE_DIR@/conv.hpp\"\n#include \"@CMAKE_CURRENT_SOURCE_DIR@/controller.hpp\"\n@INK_TEXT@" @ONLY)
set_source_files_properties("${INK}" TARGET_DIRECTORY llama PROPERTIES HEADER_FILE_ONLY TRUE)
set_source_files_properties("${PRIVATE_INK}" TARGET_DIRECTORY llama
    PROPERTIES INCLUDE_DIRECTORIES "${LLAMA}/src/models")
target_sources(llama PRIVATE "${PRIVATE_INK}")

# Only this call site consumes exactly k descending expert indices.
# Keep every other full or partial argsort in the original implementation.
set(ROUTER "${LLAMA}/src/llama-graph.cpp")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${ROUTER}")
file(READ "${ROUTER}" ROUTER_SOURCE)
replace_once(ROUTER_SOURCE "selected_experts = ggml_argsort_top_k(ctx0, selection_probs, n_expert_used);"
    "selected_experts = llmcpu_expert_ids(ctx0, selection_probs, n_expert_used);")
replace_once(ROUTER_SOURCE "    auto build_experts = [&](ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * mm_ids, bool cached) {"
[=[    auto build_experts = [&](ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * mm_ids, bool cached) {
        // Preserve externally selected precision, scales, rotations, graph
        // callbacks, adapter deltas, and any expert-cache slot remapping.
        if (arch == LLM_ARCH_QWEN4EXP && il >= 0 && size_t(il) < model.layers.size() &&
            !mm_ids && !cache.slots && !weight_before_ffn && !gate_up_exps && !gate_up_exps_b &&
            !gate_exps_b && !up_exps_b && !down_exps_b && type_op == LLM_FFN_SILU &&
            hparams.swiglu_clamp_exp[il] <= 1e-6f && !llm_arch_mmid_down_bf16(arch) &&
            !cparams.training && !cparams.cb_eval && (!loras || loras->empty()) && !hdmd) {
            const auto & l = model.layers[il];
            auto plain = [&](ggml_tensor * w) {
                return w && !get_weight_scale(w) && !get_input_scale(w) &&
                       !prec_policy.prec_acc.count(w) && !prec_policy.prec_src1.count(w);
            };
            if (l.ffn_gate_exps == gate_exps && l.ffn_up_exps == up_exps && l.ffn_down_exps == down_exps &&
                plain(gate_exps) && plain(up_exps) && plain(down_exps)) {
                if (auto * out = llmcpu::expert_pipe(ctx0, cur, ids, l)) {
                    cb(out, "ffn_moe_down", il);
                    return out;
                }
            }
        }
]=])
include("${CMAKE_CURRENT_SOURCE_DIR}/gap_rows.cmake")
set(PRIVATE_ROUTER "${CMAKE_CURRENT_BINARY_DIR}/desktop-graph.cpp")
file(CONFIGURE OUTPUT "${PRIVATE_ROUTER}" CONTENT "#include \"${CMAKE_CURRENT_SOURCE_DIR}/topk.hpp\"\n#include \"${CMAKE_CURRENT_SOURCE_DIR}/expert_pipe.hpp\"\n@ROUTER_SOURCE@" @ONLY)
set_source_files_properties("${ROUTER}" TARGET_DIRECTORY llama PROPERTIES HEADER_FILE_ONLY TRUE)
target_sources(llama PRIVATE "${PRIVATE_ROUTER}")

# Only this sampler implementation exposes GBNF stacks. All other
# sampler implementations keep the complete vocabulary projection.
set(GRAMMAR_SAMPLER "${LLAMA}/src/llama-sampler.cpp")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${GRAMMAR_SAMPLER}")
file(READ "${GRAMMAR_SAMPLER}" GRAMMAR_SOURCE)
string(APPEND GRAMMAR_SOURCE [=[

const llama_grammar * llmcpu_grammar_state(const llama_sampler * sampler) {
    if (!sampler || sampler->iface != &llama_sampler_grammar_i) return nullptr;
    return static_cast<const llama_sampler_grammar *>(sampler->ctx)->grammar;
}
]=])
set(PRIVATE_GRAMMAR "${CMAKE_CURRENT_BINARY_DIR}/desktop-grammar-sampler.cpp")
file(CONFIGURE OUTPUT "${PRIVATE_GRAMMAR}" CONTENT "@GRAMMAR_SOURCE@" @ONLY)
set_source_files_properties("${GRAMMAR_SAMPLER}" TARGET_DIRECTORY llama PROPERTIES HEADER_FILE_ONLY TRUE)
target_sources(llama PRIVATE "${PRIVATE_GRAMMAR}" "${CMAKE_CURRENT_SOURCE_DIR}/structured.cpp")

# For direct greedy requests, avoid materializing and sorting a vocabulary
# of token records. The shadow mode checks the optimized choice against
# the original sampler on every eligible step.
set(SAMPLER "${LLAMA}/common/sampling.cpp")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${SAMPLER}")
file(READ "${SAMPLER}" SAMPLER_TEXT)
set(SAMPLE_DECL "struct common_sampler * common_sampler_init(")
replace_once(SAMPLER_TEXT "    return result;\n}\n\nvoid common_sampler_free" [=[
    llmcpu_update_grammar(result);
    return result;
}

void common_sampler_free]=])
replace_once(SAMPLER_TEXT "${SAMPLE_DECL}"
    "#include \"${CMAKE_CURRENT_SOURCE_DIR}/greedy.inc\"\n${SAMPLE_DECL}")
replace_once(SAMPLER_TEXT "    llama_sampler_free(gsmpl->grmr);" [=[
    if (llmcpu_watch_rows()) llmcpu_grammar_clear(gsmpl);
    llama_sampler_free(gsmpl->grmr);
]=])
replace_once(SAMPLER_TEXT "    gsmpl->prev.push_back(token);" [=[
    gsmpl->prev.push_back(token);
    if (is_generated) llmcpu_update_grammar(gsmpl);
]=])
replace_once(SAMPLER_TEXT "    gsmpl->reset();" [=[
    gsmpl->reset();
    llmcpu_update_grammar(gsmpl);
]=])
replace_once(SAMPLER_TEXT "auto & cur_p = gsmpl->cur_p; // initialized by set_logits" [=[
    auto & cur_p = gsmpl->cur_p;
    static const bool recent = std::getenv("LLMCPU_DRAFT_RECENT") != nullptr;
    if (recent) llmcpu_recent_observe(ctx,idx);
    static const char * legal=std::getenv("LLMCPU_GRAMMAR_SCAN");
    static const bool compare=legal && !std::strcmp(legal,"check");
    const auto accepted=legal && gsmpl->grmr ? llmcpu_scan_grammar(gsmpl,ctx,idx,compare) : LLAMA_TOKEN_NULL;
    if (accepted>=0 && !compare) return accepted;
    const llmcpu_legal_check observe{accepted,id};
    static const char * mode = std::getenv("LLMCPU_GREEDY");
    static const bool shadow = mode && !std::strcmp(mode, "check");
    const auto scan_at = shadow ? ggml_time_us() : 0;
    const auto fast = mode ? llmcpu_greedy(gsmpl, ctx, idx, shadow) : LLAMA_TOKEN_NULL;
    if (fast != LLAMA_TOKEN_NULL && !shadow) return fast;
    const auto stock_at = shadow ? ggml_time_us() : 0;
]=])
replace_once(SAMPLER_TEXT "if (grammar_first || !grammar_should_apply(gsmpl)) {"
    [=[
    if (fast != LLAMA_TOKEN_NULL) {
        GGML_ASSERT(fast == id);
        std::fprintf(stderr, "llmcpu verified greedy %lld %lld\n",
                     (long long)(stock_at-scan_at), (long long)(ggml_time_us()-stock_at));
    }
    if (grammar_first || !grammar_should_apply(gsmpl)) {
]=])
set(PRIVATE_SAMPLER "${CMAKE_CURRENT_BINARY_DIR}/desktop-sampling.cpp")
file(CONFIGURE OUTPUT "${PRIVATE_SAMPLER}" CONTENT "@SAMPLER_TEXT@" @ONLY)
set_source_files_properties("${SAMPLER}" TARGET_DIRECTORY llama-common PROPERTIES HEADER_FILE_ONLY TRUE)
target_sources(llama-common PRIVATE "${PRIVATE_SAMPLER}")

# Skip the otherwise mandatory dummy decode only for independent, direct
# requests. All other server launches retain the usual rollback check.
set(SERVER_SOURCE "${LLAMA}/tools/server/server-context.cpp")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${SERVER_SOURCE}")
file(READ "${SERVER_SOURCE}" SERVER_TEXT)
include(simple_kv.cmake)
# Hand the CPUs back once all active slots have finished. Leave the usual
# polling in place between tokens and whenever another slot has work.
replace_once(SERVER_TEXT "                metrics_flush_idle();" [=[
                metrics_flush_idle();
                static const bool idle_park = [] {
                    const char * stock = std::getenv("LLMCPU_STOCK");
                    const char * mode  = std::getenv("LLMCPU_IDLE_PARK");
                    return stock && !std::strcmp(stock, "0") && mode && !std::strcmp(mode, "1");
                }();
                if (idle_park && ctx_tgt && !ctx_dft &&
                        (params_base.cpuparams.poll || params_base.cpuparams_batch.poll)) {
                    extern void llmcpu_park_idle(llama_context *);
                    llmcpu_park_idle(ctx_tgt);
                }
]=])
replace_once(SERVER_TEXT "if (incomplete) {" [=[
        if (incomplete) {
            // The text must wait for a complete UTF-8 character. The ID
            // is already known, even when this is the last allowed token.
            // Expose its real arrival time on the native token stream.
            const auto & request = slot.task->params;
            if (request.stream && request.return_tokens && request.res_type == TASK_RESPONSE_TYPE_NONE) {
                auto fragment = result;
                fragment.text_to_send.clear();
                send_partial_response(slot, fragment, false);
            }
]=])
replace_once(SERVER_TEXT "ret = llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.view.get());" [=[
            static const bool schema_rows = [] {
                const char * mode = std::getenv("LLMCPU_SUFFIX");
                return mode && !std::strcmp(mode,"schema") && std::getenv("LLMCPU_GRAMMAR_ROWS");
            }();
            if (schema_rows) {
                extern void llmcpu_bind_schema_rows(const common_sampler *, llama_token, const llama_tokens &);
                const auto * slot=slots.size()==1 && params_base.n_parallel==1 ? &slots.front() : nullptr;
                if (slot && !slot->spec_is_replay)
                    llmcpu_bind_schema_rows(slot->smpl.get(),slot->sampled,slot->spec_draft);
                else
                    llmcpu_bind_schema_rows(nullptr,LLAMA_TOKEN_NULL,{});
            }
            ret = llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.view.get());
]=])
replace_once(SERVER_TEXT "common_speculative_draft(spec.get());" [=[
                static const bool schema = [] {
                    const char * mode = std::getenv("LLMCPU_SUFFIX");
                    return mode && !std::strcmp(mode,"schema");
                }();
                if (schema) {
                    extern void llmcpu_prepare_schema(const common_sampler *, llama_token, int, int);
                    const auto * slot = params_base.n_parallel==1 && drafting.size()==1 ? drafting[0] : nullptr;
                    llmcpu_prepare_schema(slot ? slot->smpl.get() : nullptr,slot ? slot->sampled : LLAMA_TOKEN_NULL,
                                          params_base.speculative.ngram_simple.size_m, slot ? slot->stats.n_gen : 0);
                }
                common_speculative_draft(spec.get());
]=])
replace_once(SERVER_TEXT "slot.sampled = result.tok;" [=[
        slot.sampled = result.tok;
        // Test-only trace follows delivery, so checkpoint replays and
        // rejected speculative candidates never enter the ID digest.
        static const bool test_ids = std::getenv("LLMCPU_TEST_IDS") != nullptr;
        if (test_ids) std::fprintf(stderr,"llmcpu delivered %d\n",int(result.tok));
]=])
replace_once(SERVER_TEXT "spec.reset(common_speculative_init(params_base.speculative, params_base.n_parallel));" [=[
                // Supply the target tokenizer to the opt-in text drafter.
                // No other server configuration needs this context pointer.
                const auto * mode = std::getenv("LLMCPU_SUFFIX");
                if (params_base.n_parallel == 1 && mode && (!std::strcmp(mode,"splice") ||
                        !std::strcmp(mode,"extrapolate") ||
                        (!std::strcmp(mode,"schema") && std::getenv("LLMCPU_QWEN_GRAMMAR"))))
                    params_base.speculative.draft.ctx_tgt = ctx_tgt;
                spec.reset(common_speculative_init(params_base.speculative, params_base.n_parallel));
]=])
replace_once(SERVER_TEXT "// the per-request limit takes priority over the global one" [=[
        if (std::getenv("LLMCPU_SCREEN") || std::getenv("LLMCPU_TARGET_GREEDY")) {
            extern void llmcpu_bind_target(const common_sampler *, llama_context *);
            llmcpu_bind_target(params_base.n_parallel == 1 ? slot.smpl.get() : nullptr, ctx_tgt);
        }
        // the per-request limit takes priority over the global one
]=])
replace_once(SERVER_TEXT "// check for partial draft acceptance" [=[
                // The request counters exclude tokens replayed after a
                // checkpoint restore. Count their actual graph columns in
                // the shadow test without calling the sampler twice.
                static const bool check_columns = std::getenv("LLMCPU_SCREEN_CHECK") != nullptr;
                if (check_columns) {
                    std::fprintf(stderr, "llmcpu screen verify %zu %zu %d %d\n",
                                 n_draft, accepted.size()-1, int(slot.spec_is_replay),
                                 int(use_ckpt_tgt && n_rollback > 0));
                }
                // check for partial draft acceptance
]=])
include(slots.cmake)
llmcpu_slots_server()
include(prefix_blocks.cmake)
llmcpu_prefix_blocks()
set(PRIVATE_SERVER "${CMAKE_CURRENT_BINARY_DIR}/desktop-server.cpp")
file(CONFIGURE OUTPUT "${PRIVATE_SERVER}" CONTENT "#include <cstdlib>\n#include <cstring>\n@SERVER_TEXT@" @ONLY)
set_source_files_properties("${SERVER_SOURCE}" TARGET_DIRECTORY server-context PROPERTIES HEADER_FILE_ONLY TRUE)
set_source_files_properties("${PRIVATE_SERVER}" TARGET_DIRECTORY server-context
    PROPERTIES COMPILE_DEFINITIONS "common_context_can_seq_rm=llmcpu_can_seq_rm")
target_sources(server-context PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/startup.cpp" "${PRIVATE_SERVER}")

# Overlap the BPE merge table with the independent token dictionary.
# Keep the original path in the same binary for stock measurements.
set(VOCAB "${LLAMA}/src/llama-vocab.cpp")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${VOCAB}")
file(READ "${VOCAB}" VOCAB_TEXT)
replace_once(VOCAB_TEXT "std::deque<std::string> bpe_rank_strs;"
    "std::vector<std::string> llmcpu_merges;\n    std::deque<std::string> bpe_rank_strs;")
replace_once(VOCAB_TEXT "bpe_ranks.reserve(n_merges);" [=[
    bpe_ranks.reserve(n_merges);
    if (llmcpu::fast_vocab() && n_merges > 0) {
        llmcpu::make_ranks(llmcpu_merges, bpe_ranks, n_merges,
                           [&](int i) { return gguf_get_arr_str(ctx, merges_keyidx, i); });
        return true;
    }
]=])
replace_once(VOCAB_TEXT "// determine vocab type" "std::future<bool> llmcpu_ranks;\n    // determine vocab type")
replace_once(VOCAB_TEXT "if (!load_bpe_ranks(ctx, kv)) {\n                if (!is_kimi_k2) {" [=[
            if (llmcpu::fast_vocab() && !is_kimi_k2) {
                llmcpu_ranks = std::async(std::launch::async | std::launch::deferred,
                        [this, ctx, &kv] { return load_bpe_ranks(ctx, kv); });
            } else if (!load_bpe_ranks(ctx, kv)) {
                if (!is_kimi_k2) {
]=])
replace_once(VOCAB_TEXT "init_tokenizer(type);" [=[
    if (llmcpu_ranks.valid() && !llmcpu_ranks.get())
        throw std::runtime_error("cannot find tokenizer merges in model file");
    init_tokenizer(type);
]=])
replace_once(VOCAB_TEXT "std::vector<std::string> cache(n_tokens);" [=[
        std::vector<std::string> cache(n_tokens);
        if (llmcpu::fast_vocab() && n_tokens >= 65536 && type == LLAMA_VOCAB_TYPE_BPE) {
            size_cache = llmcpu::fill_pieces(cache, [&](size_t i) { return token_to_piece_for_cache(i, true); });
            if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr, "llmcpu parallel BPE vocabulary\n");
        } else
]=])
# The abbreviated traversal depends on the exact text predicates and
# control-attribute updates in these four b13171 loops. Check their scope
# before touching the generated copy, including on CRLF checkouts.
string(FIND "${VOCAB_TEXT}" "        // auto-detect special tokens by text" SPECIAL_BEGIN)
string(FIND "${VOCAB_TEXT}" "        if (pre_type == LLAMA_VOCAB_PRE_TYPE_SOPRANO)" SPECIAL_END)
if(SPECIAL_BEGIN LESS 0 OR NOT SPECIAL_END GREATER SPECIAL_BEGIN)
    message(FATAL_ERROR "Missing b13171 special-token detection passes")
endif()
math(EXPR SPECIAL_BYTES "${SPECIAL_END} - ${SPECIAL_BEGIN}")
string(SUBSTRING "${VOCAB_TEXT}" ${SPECIAL_BEGIN} ${SPECIAL_BYTES} SPECIAL_SCAN)
string(REPLACE "\r\n" "\n" SPECIAL_LF "${SPECIAL_SCAN}")
string(SHA256 SPECIAL_HASH "${SPECIAL_LF}")
if(NOT SPECIAL_HASH STREQUAL "e2ae31da66f1ebd0cf411c546f0b7a6e0c430d1ca027bfb89c7653290efa7dc5")
    message(FATAL_ERROR "Unexpected b13171 special-token predicates or attribute changes")
endif()
string(REPLACE "for (const auto & t : token_to_id)" "for (const auto & t : llmcpu_specials)"
    SPECIAL_INDEXED "${SPECIAL_SCAN}")
set(SPECIAL_INIT [=[        const llmcpu::SpecialTokens<decltype(token_to_id)> llmcpu_specials(
                token_to_id, type == LLAMA_VOCAB_TYPE_BPE, [&](llama_token id) {
                    return (id_to_token[id].attr & LLAMA_TOKEN_ATTR_CONTROL) != 0;
                });
        if (llmcpu_specials.indexed() && std::getenv("LLMCPU_TRACE"))
            std::fprintf(stderr, "llmcpu indexed BPE specials\n");

]=])
replace_once(VOCAB_TEXT "${SPECIAL_SCAN}" "${SPECIAL_INIT}${SPECIAL_INDEXED}")
set(PRIVATE_VOCAB "${CMAKE_CURRENT_BINARY_DIR}/desktop-vocab.cpp")
file(CONFIGURE OUTPUT "${PRIVATE_VOCAB}" CONTENT "#include \"${CMAKE_CURRENT_SOURCE_DIR}/vocab.hpp\"\n@VOCAB_TEXT@" @ONLY)
set_source_files_properties("${VOCAB}" TARGET_DIRECTORY llama PROPERTIES HEADER_FILE_ONLY TRUE)
target_sources(llama PRIVATE "${PRIVATE_VOCAB}")

# Use GGML's own allocation and repacking by default. For prepared SSD
# weights, map the interleaved file directly and skip prefetching the
# original GGUF. The upstream loader hardcodes prefetch on. Make a private
# build-tree copy and fail configuration if the pinned hook has changed.
set(LOADER "${LLAMA}/src/llama-model-loader.cpp")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${LOADER}")
file(READ "${LOADER}" SOURCE_TEXT)
set(PREFETCH "const size_t prefetch_size = prefetch && use_mmap ? -1 : 0;")
replace_once(SOURCE_TEXT "${PREFETCH}"
    "const size_t prefetch_size = prefetch && use_mmap && !std::getenv(\"LLMCPU_DEMAND\") ? -1 : 0;")
replace_once(SOURCE_TEXT "for (struct ggml_tensor * cur : tensors) {"
    "std::vector<ggml_tensor *> direct;\n    for (struct ggml_tensor * cur : tensors) {")
replace_once(SOURCE_TEXT "ggml_backend_tensor_alloc(buf_mmap, cur, data);"
    "ggml_backend_tensor_alloc(buf_mmap, cur, data);\n                if (!lazy.has(cur)) direct.push_back(cur);")
replace_once(SOURCE_TEXT "ggml_backend_free(upload_backend);"
    "ggml_backend_free(upload_backend);\n    extern void llmcpu_direct_weights(const std::vector<ggml_tensor *> &);\n    llmcpu_direct_weights(direct);")
set(PRIVATE_LOADER "${CMAKE_CURRENT_BINARY_DIR}/desktop-loader.cpp")
file(CONFIGURE OUTPUT "${PRIVATE_LOADER}" CONTENT "#include <cstdlib>\n@SOURCE_TEXT@" @ONLY)
set_source_files_properties("${LOADER}" TARGET_DIRECTORY llama PROPERTIES HEADER_FILE_ONLY TRUE)
set_source_files_properties("${PRIVATE_LOADER}" TARGET_DIRECTORY llama PROPERTIES
    SKIP_UNITY_BUILD_INCLUSION TRUE COMPILE_DEFINITIONS "ggml_backend_tensor_set=llmcpu_set_tensor")
# Only map a prepared file for the exact GGUF the launcher validated.
# A separate draft loaded in the same process can use the same tensor
# names, types and shapes with different weight values.
set(MODEL "${LLAMA}/src/llama-model.cpp")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${MODEL}")
file(READ "${MODEL}" MODEL_TEXT)
replace_once(MODEL_TEXT "struct llama_model::impl {"
    "#include \"${CMAKE_CURRENT_SOURCE_DIR}/upper.hpp\"\n#include \"${CMAKE_CURRENT_SOURCE_DIR}/palette_model.hpp\"\n#include \"${CMAKE_CURRENT_SOURCE_DIR}/dense_model.hpp\"\nstruct llama_model::impl {\n    llmcpu::UpperBank llmcpu_upper;\n    llmcpu::PaletteBank llmcpu_palettes;\n    llmcpu::DenseBank llmcpu_dense;")
replace_once(MODEL_TEXT "    load_tensors_hadamard();"
    [=[    load_tensors_hadamard();
    // A local file name cannot establish the output layout. Validate the
    // loaded Qwen model itself, including a duplicated token embedding.
    if (const char * preset = std::getenv("LLMCPU_QWEN_GRAMMAR")) {
        const auto width = hparams.n_embd;
        const auto layers = hparams.n_layer();
        const bool match =
            ((!std::strcmp(preset,"q15") || !std::strcmp(preset,"qwen2.5-1.5b")) &&
             arch == LLM_ARCH_QWEN2 && width == 1536 && layers == 28) ||
            (!std::strcmp(preset,"qwen3-0.6b") && arch == LLM_ARCH_QWEN3 && width == 1024 && layers == 28) ||
            (!std::strcmp(preset,"qwen3-4b") && arch == LLM_ARCH_QWEN3 && width == 2560 && layers == 36);
        if (!match || !output || output_b || vocab.n_tokens() != 151936 ||
            output->ne[0] != width || output->ne[1] != vocab.n_tokens() ||
            (output->type != GGML_TYPE_Q6_K && output->type != GGML_TYPE_Q8_0))
            throw std::runtime_error("Unsupported Qwen grammar head. Use --schema without CPU grammar shortcuts.");
        if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr,"llmcpu checked grammar head %s\n",preset);
    }
    extern void llmcpu_prepare_readers(const decltype(tensors_by_name) &);
    llmcpu_prepare_readers(tensors_by_name);
    pimpl->llmcpu_upper.prepare(tensors_by_name);
    pimpl->llmcpu_palettes.prepare(tensors_by_name, ml.files.empty() ? nullptr : ml.files.front()->path());
    pimpl->llmcpu_dense.prepare(tensors_by_name, ml.files.empty() ? nullptr : ml.files.front()->path());]=])
replace_once(MODEL_TEXT "buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft); // real buffer" [=[
                extern ggml_backend_buffer_t llmcpu_alloc_ctx(ggml_context *, ggml_backend_buffer_type_t, const char *);
                buf = llmcpu_alloc_ctx(ctx, buft, ml.files.empty() ? nullptr : ml.files.front()->path());
]=])
set(PRIVATE_MODEL "${CMAKE_CURRENT_BINARY_DIR}/desktop-model.cpp")
file(CONFIGURE OUTPUT "${PRIVATE_MODEL}" CONTENT "@MODEL_TEXT@" @ONLY)
set_source_files_properties("${MODEL}" TARGET_DIRECTORY llama PROPERTIES HEADER_FILE_ONLY TRUE)
target_sources(llama PRIVATE "${PRIVATE_MODEL}")
set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/weights.cpp" TARGET_DIRECTORY llama PROPERTIES
    SKIP_UNITY_BUILD_INCLUSION TRUE INCLUDE_DIRECTORIES "${LLAMA}/ggml/src")
if(LLMCPU_TEST_AVX2_ONLY)
    set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/weights.cpp" TARGET_DIRECTORY llama PROPERTIES
        COMPILE_DEFINITIONS LLMCPU_TEST_AVX2_ONLY)
endif()
target_sources(llama PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/weights.cpp" "${PRIVATE_LOADER}")
set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/projection.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/screen.cpp"
    TARGET_DIRECTORY llama PROPERTIES
    SKIP_UNITY_BUILD_INCLUSION TRUE INCLUDE_DIRECTORIES "${LLAMA}/ggml/src;${CPU}")
target_sources(llama PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/projection.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/screen.cpp")

# Allow a bounded recurrent rollback for target-verified editing proposals.
# Switch the existing ggml pools at a measured microbatch length. Decoding
# and short prompts can then stay on the P cores. The default remains 2.
set(CONTEXT "${LLAMA}/src/llama-context.cpp")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CONTEXT}")
file(READ "${CONTEXT}" CONTEXT_TEXT)
replace_once(CONTEXT_TEXT "ggml_status llama_context::graph_compute(" [=[
void llmcpu_park_idle(llama_context * ctx) {
    auto * sched = ctx->get_sched();
    if (!sched || ggml_backend_sched_get_n_backends(sched) != 1 ||
            (ctx->n_threads() < 2 && ctx->n_threads_batch() < 2)) return;

    auto * backend = ggml_backend_sched_get_backend(sched, 0);
    auto * dev = ggml_backend_get_device(backend);
    if (!dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) return;
    auto * reg = ggml_backend_dev_backend_reg(dev);
    auto * bind = (decltype(ggml_backend_cpu_set_threadpool) *)
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_threadpool");
    if (!bind) return;

    // b13171 pauses the old pool when switching it out. Its owner and
    // both context handles stay intact. graph_compute below binds the
    // appropriate pool again, and kickoff resumes its workers.
    ggml_backend_synchronize(backend);
    bind(backend, nullptr);
    if (std::getenv("LLMCPU_TRACE_IDLE")) std::fprintf(stderr, "llmcpu idle handoff\n");
}

ggml_status llama_context::graph_compute(]=])
replace_once(CONTEXT_TEXT "cparams.n_rs_seq = params.n_rs_seq;" [=[
    cparams.n_rs_seq = params.n_rs_seq;
    if (const char * value = std::getenv("LLMCPU_SUFFIX_REPLAY")) {
        const int n = std::atoi(value);
        // Only the two Qwen families use the single-state delta replay
        // here. A snapshot machine could allocate a full state per token.
        const int cap = model.arch == LLM_ARCH_QWEN35 || model.arch == LLM_ARCH_QWEN4EXP ? 255 : 31;
        // The context's copy of ctx_type is assigned later in this
        // constructor. Only the incoming parameter is defined here.
        if (n >= 1 && n <= cap && std::getenv("LLMCPU_SUFFIX") &&
            params.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && cparams.n_rs_seq < uint32_t(n)) {
            cparams.n_rs_seq = uint32_t(n);
        }
    }
]=])
replace_once(CONTEXT_TEXT "const auto status = graph_compute(res->get_gf(), ubatch.n_tokens > 1);" [=[
    // Preserve the prompt path, including small, cached suffixes. Only
    // committed-prefix verification consumes logits for each new input.
    const auto saved = llmcpu_get_verify();
    llmcpu_verify_range verify{};
    if (ubatch.n_tokens >= 2 && ubatch.n_tokens <= LLMCPU_VERIFY_LIMIT && n_outputs == ubatch.n_tokens &&
        cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && cparams.causal_attn &&
        ubatch.n_seqs_unq == 1 && ubatch.pos && ubatch.pos[0] > 0) {
        bool contiguous = true;
        for (uint32_t i=1; i<ubatch.n_tokens; ++i)
            contiguous &= int64_t(ubatch.pos[i]) == int64_t(ubatch.pos[0])+i;
        if (contiguous) verify = {ubatch.pos[0], int(ubatch.n_tokens), llmcpu_verification_mode(), 0};
    }
    // A wider pool can help long speculative batches. Keep the number
    // of KV partitions tied to decode so FP32 reduction order stays fixed.
    if (verify.flags == 15 && llmcpu_verify_pool(verify.tokens, cparams.n_threads, cparams.n_threads_batch))
        verify.kv_splits = cparams.n_threads;
    if (n_outputs == 1 && ubatch.n_seqs_unq == 1 && !cparams.training &&
            cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && cparams.causal_attn &&
            (!loras || loras->empty()) && std::getenv("LLMCPU_GRAMMAR_ROWS"))
        verify.selection = llmcpu_grammar_plan(model.output,&model.vocab);
    if (verify.flags==15 && verify.tokens>=2 && verify.tokens<=16 && !cparams.training &&
        (!loras || loras->empty()) && std::getenv("LLMCPU_GRAMMAR_ROWS"))
        verify.selection=llmcpu_grammar_batch(model.output,&model.vocab,ubatch.token,verify.tokens);
    static const bool records = [] {
        const char * p = std::getenv("LLMCPU_Q4_RECORDS");
        return p && (p[0]=='1' || p[0]=='2') && p[1]==0;
    }();
    if (records && ubatch.n_tokens == 1 && !cparams.training && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT) {
        extern const llmcpu_records * llmcpu_record_view(const decltype(model.tensors_by_name) &);
        verify.records = llmcpu_record_view(model.tensors_by_name);
    }
    llmcpu_set_verify(verify);
    const bool stable = llmcpu_stable(ubatch.n_tokens, 15);
    const bool batch_pool = stable ? verify.kv_splits != 0 : ubatch.n_tokens >= (uint32_t)llmcpu_batch_min();
    const auto status = [&] {
        if (llmcpu::raw_demand_enabled() && model.hparams.n_expert && !model.n_gpu_layers() &&
                model.load_mode()==LLAMA_LOAD_MODE_MMAP && !moe_cache && !cparams.training &&
                !cparams.cb_eval && cparams.ctx_type==LLAMA_CONTEXT_TYPE_DEFAULT &&
                (!loras || loras->empty())) {
            llmcpu::RawDemand<llama_layer> raw(model.layers);
#ifdef __linux__
            llmcpu::RawLookahead watch;
            if (model.arch==LLM_ARCH_OPENAI_MOE && model.layers.size()==24 &&
                    model.hparams.n_expert==32 && model.hparams.n_expert_used()==4 &&
                    ubatch.n_seqs_unq==1 && !cparams.moe_random_routing) {
                watch.mode=llmcpu::RawLookahead::configured();
                if (watch.mode) raw.lookahead=&watch;
            }
#endif
            const auto result=graph_compute(res->get_gf(), batch_pool);
#ifdef __linux__
            if (raw.lookahead && std::getenv("LLMCPU_TRACE") && (raw.routes || raw.fallback))
                watch.report();
#endif
            if (std::getenv("LLMCPU_TRACE") && (raw.routes || raw.fallback))
                std::fprintf(stderr,"llmcpu raw GGUF demand routes %llu projections %llu"
                                    " selected_bytes %llu hint_bytes %llu fallback %llu\n",
                             (unsigned long long)raw.routes,(unsigned long long)raw.projections,
                             (unsigned long long)raw.demand,(unsigned long long)raw.hinted,
                             (unsigned long long)raw.fallback);
            return result;
        }
        return graph_compute(res->get_gf(), batch_pool);
    }();
    llmcpu_set_verify(saved);
    if (verify.flags==15 && status==GGML_STATUS_SUCCESS && std::getenv("LLMCPU_TEST_IDS"))
        std::fprintf(stderr,"llmcpu verified batch %d\n",verify.tokens);
]=])
llmcpu_slots_context()
set(PRIVATE_CONTEXT "${CMAKE_CURRENT_BINARY_DIR}/desktop-context.cpp")
file(CONFIGURE OUTPUT "${PRIVATE_CONTEXT}" CONTENT "#include <cstdlib>\n#include \"${CMAKE_CURRENT_SOURCE_DIR}/rows.h\"\n#include \"${CMAKE_CURRENT_SOURCE_DIR}/structured.hpp\"\n#include \"${CMAKE_CURRENT_SOURCE_DIR}/raw_demand.hpp\"\n#ifdef __linux__\n#include \"${CMAKE_CURRENT_SOURCE_DIR}/raw_lookahead.hpp\"\n#endif\n@CONTEXT_TEXT@" @ONLY)
set_source_files_properties("${CONTEXT}" TARGET_DIRECTORY llama PROPERTIES HEADER_FILE_ONLY TRUE)
target_sources(llama PRIVATE "${PRIVATE_CONTEXT}")

add_executable(check-kquants "${ROOT}/tests/kquants.cpp" "${ROOT}/tests/bandwidth.cpp")
target_include_directories(check-kquants PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${CPU}" "${LLAMA}/ggml/src" "${LLAMA}/ggml/include" "${LLAMA}/include")
target_link_libraries(check-kquants PRIVATE ggml-cpu ggml)
target_compile_features(check-kquants PRIVATE cxx_std_17)
if(LLMCPU_TEST_AVX2_ONLY)
    target_compile_definitions(check-kquants PRIVATE LLMCPU_TEST_AVX2_ONLY)
endif()
if(GGML_LLAMAFILE)
    target_compile_definitions(check-kquants PRIVATE LLMCPU_SGEMM)
endif()

add_executable(pack-palette pack_palette.cpp)
target_compile_features(pack-palette PRIVATE cxx_std_17)
add_executable(fit-screen fit_screen.cpp)
target_link_libraries(fit-screen PRIVATE ggml-cpu ggml)
target_compile_features(fit-screen PRIVATE cxx_std_17)
