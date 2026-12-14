#include "expert_pipe.hpp"

// Compare the real Q4_Kx8 MUL_MAT_ID -> SwiGLU -> MUL_MAT_ID graph
// against the custom op, including repeated experts and empty slots.
static void check_expert_pipe() {
#ifdef _WIN32
    _putenv_s("LLMCPU_Q4_PIPE","8");
#else
    setenv("LLMCPU_Q4_PIPE","8",1);
#endif
    constexpr int k = 2048, h = 512, n = 256;
    struct Layer { ggml_tensor * ffn_gate_exps, * ffn_up_exps, * ffn_down_exps; };
    auto * weights = ggml_init({4*ggml_tensor_overhead(), nullptr, true});
    auto * gate = ggml_new_tensor_3d(weights, GGML_TYPE_Q4_K, k, h, n);
    auto * up   = ggml_new_tensor_3d(weights, GGML_TYPE_Q4_K, k, h, n);
    auto * down = ggml_new_tensor_3d(weights, GGML_TYPE_Q4_K, h, k, n);
    const Layer layer{gate,up,down};
    auto buf = ggml_backend_alloc_ctx_tensors_from_buft(weights, ggml_backend_cpu_repack_buffer_type());
    if (!buf) std::exit(2);
    for (auto * t : {gate,up,down}) {
        for (int e = 0; e < n; ++e) {
            if (e >= 16 && e != n-1) continue;
            auto * p = static_cast<char *>(t->data)+e*t->nb[2];
            for (size_t at = 0; at < t->nb[2]; at += sizeof(block_q4_Kx8)) {
                block_q4_Kx8 b;
                randomize(&b,sizeof(b));
                for (int i = 0; i < 8; ++i) {
                    b.d[i] = 0x0800 + (rng()%0x800);
                    b.dmin[i] = 0x0800 + (rng()%0xc00);
                }
                std::memcpy(p+at,&b,sizeof(b));
            }
        }
    }
    int64_t compared = 0;
    for (int tokens : {1,2,3,4,5,6,7,8,9}) {
        auto * ctx = ggml_init({32u<<20,nullptr,false});
        auto * input = ggml_new_tensor_2d(ctx,GGML_TYPE_F32,k+11,tokens);
        auto * x = ggml_view_3d(ctx,input,k,1,tokens,k*sizeof(float),input->nb[1],sizeof(float));
        auto * table = ggml_new_tensor_2d(ctx,GGML_TYPE_I32,13,tokens);
        auto * ids = ggml_view_2d(ctx,table,8,tokens,table->nb[1],sizeof(int32_t));
        auto * scores = static_cast<float *>(input->data);
        for (int i = 0; i < ggml_nelements(input); ++i) scores[i] = float(int(rng()%4097)-2048)/2048.f;
        for (int i = 0; i < tokens; ++i) {
            auto * row = reinterpret_cast<int32_t *>(static_cast<char *>(ids->data)+i*ids->nb[1]);
            for (int j = 1; j < 8; ++j) row[j] = 2*(j-1) + (i%(j+1) == 0);
            row[0] = n-1;
            if (i%3 == 0) row[7] = -1;
        }
        auto * actual = llmcpu::expert_pipe(ctx,x,ids,layer);
        if (tokens == 9) {
            if (actual) std::exit(2);
            ggml_free(ctx);
            continue;
        }
        if (!actual || actual->op != GGML_OP_CUSTOM ||
            llmcpu::expert_pipe(ctx,x,table,layer) ||
            llmcpu::expert_pipe(ctx,x,ids,Layer{nullptr,up,down}) ||
            llmcpu::expert_pipe(ctx,x,ids,Layer{down,up,gate})) std::exit(2);

        auto * g = ggml_mul_mat_id(ctx,gate,x,ids);
        auto * u = ggml_mul_mat_id(ctx,up,x,ids);
        auto * ref = ggml_mul_mat_id(ctx,down,ggml_swiglu_split(ctx,g,u),ids);
        auto * graph = ggml_new_graph_custom(ctx,32,false);
        ggml_build_forward_expand(graph,ref);
        ggml_build_forward_expand(graph,actual);
        for (int threads : {1,3,8,12}) {
            std::memset(actual->data,0x55,ggml_nbytes(actual));
            if (ggml_graph_compute_with_ctx(ctx,graph,threads) != GGML_STATUS_SUCCESS) std::exit(2);
            if (ggml_nbytes(ref) != ggml_nbytes(actual) || std::memcmp(ref->data,actual->data,ggml_nbytes(ref))) {
                std::fprintf(stderr,"Q4_K expert mismatch at %d tokens and %d threads\n",tokens,threads);
                std::exit(2);
            }
            compared += ggml_nelements(actual);
        }
        ggml_free(ctx);
    }
    ggml_backend_buffer_free(buf);
    ggml_free(weights);
    std::printf("Q4_K joined experts match all %lld FP32 values with padded strides and masked slots\n",
                static_cast<long long>(compared));
}
