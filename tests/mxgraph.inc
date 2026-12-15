// Exercise both GGML expert dispatch paths, including activation conversion,
// worker partitioning and the post-matmul scales. Raw and repacked MXFP4
// use different FP32 reductions, so each has its own single-row reference.
static void check_mxgraph() {
    constexpr int experts = 32, fan = 4;
    enum Scale { none, scalar, per_expert, per_channel };
    struct Case {
        int blocks, rows, tokens, slots;
        Scale scale;
        bool quantized = false, masked = false;
    };
    const Case cases[] = {
        {90, 24, 1, 1, none},        // gate/up decode
        {90, 72, 1, 4, per_expert},  // down decode, short final strip
        { 2,2880,2, 2, none},        // full output height at a small K
        { 1,  8, 3, 1, scalar},
        { 3, 40, 5, 2, per_channel},
        {90, 72, 9, 4, per_channel},
        { 8,136, 9, 1, per_expert},
        { 6, 32, 5, 1, scalar, false, true},
        { 8,140,17, 4, per_channel, true},
        // Bracket the automatic row-major strip threshold. A 268-row
        // projection uses 128 + 140, folding a twelve-row remainder.
        { 4,268,31, 1, per_expert},
        { 4,268,32, 1, per_expert},
        { 4,268,32, 4, per_channel, true},
        // Long enough for the opt-in packed queue. Neither 3 nor 4
        // workers divides the token count, and a 64-row strip leaves 8.
        { 3,136,37, 1, per_channel},
        { 4,136,37, 4, per_expert},
    };
    const auto quantize = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
    const auto dot = ggml_get_type_traits_cpu(GGML_TYPE_MXFP4)->vec_dot;
    int graphs = 0;
    for (const auto & c : cases) for (bool packed : {false, true}) {
        // The x86 CPU_REPACK backend requires x8 rows and F32 input.
        if (packed && (c.quantized || c.rows%8 || !ggml_cpu_has_avx2())) continue;
        const int k = 32*c.blocks;
        std::mt19937 gen(1397+k+c.rows);
        auto * wc = ggml_init({2*ggml_tensor_overhead(), nullptr, true});
        auto * w = ggml_new_tensor_3d(wc, GGML_TYPE_MXFP4, k, c.rows, experts);
        auto buf = ggml_backend_alloc_ctx_tensors_from_buft(wc, packed ?
            ggml_backend_cpu_repack_buffer_type() : ggml_backend_cpu_buffer_type());
        if (!buf || (packed && !w->extra)) std::exit(2);
        std::vector<block_mxfp4> data(experts*c.rows*c.blocks);
        for (auto & b : data) {
            b.e = uint8_t(115+gen()%12);
            for (auto & q : b.qs) q = uint8_t(gen());
        }
        ggml_backend_tensor_set(w, data.data(), 0, ggml_nbytes(w));

        auto * ctx = ggml_init({2u<<20, nullptr, false});
        auto * source = ggml_new_tensor_3d(ctx, c.quantized ? GGML_TYPE_Q8_0 : GGML_TYPE_F32,
                                         k+(c.quantized ? 64 : 4), c.slots, c.tokens);
        auto * x = ggml_view_3d(ctx, source, k, c.slots, c.tokens, source->nb[1], source->nb[2], source->nb[0]);
        auto * table = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, fan+3, c.tokens);
        auto * ids = ggml_view_2d(ctx, table, fan, c.tokens, table->nb[1], sizeof(int32_t));
        std::memset(source->data, 0x55, ggml_nbytes(source));
        std::fill_n(static_cast<int32_t *>(table->data), ggml_nelements(table), -1);
        auto * scale = c.scale == none ? nullptr : c.scale == per_channel ?
            ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.rows, experts) :
            ggml_new_tensor_1d(ctx, GGML_TYPE_F32, c.scale == per_expert ? experts : 1);
        if (scale) for (int64_t i=0; i<ggml_nelements(scale); ++i)
            static_cast<float *>(scale->data)[i] = (17.f+float(i%23))/31.f;

        // Rotate slots while keeping each expert ID unique within a token.
        // Expert 31 sees every token. Expert 0 sees at most five.
        std::vector<float> expected(c.rows*fan*c.tokens, 0.f);
        std::vector<block_q8_0> inputs(c.slots*c.blocks);
        for (int t=0; t<c.tokens; ++t) {
            auto * id = reinterpret_cast<int32_t *>(static_cast<char *>(ids->data)+t*ids->nb[1]);
            const int selected[] = {experts-1, t<5 ? 0 : 1, 3+t%3, (t%3 || c.tokens==1) ? 6+t%5 : -1};
            for (int j=0; j<fan; ++j) id[(j+t)%fan] = c.masked ? -1 : selected[j];
            for (int s=0; s<c.slots; ++s) {
                auto * src = static_cast<char *>(x->data)+t*x->nb[2]+s*x->nb[1];
                auto * q = inputs.data()+s*c.blocks;
                if (c.quantized) {
                    for (int i=0; i<c.blocks; ++i) {
                        q[i].d = uint16_t(0x1800+gen()%0x1000);
                        for (auto & v : q[i].qs) v = int8_t(int(gen()%255)-127);
                    }
                    if (t==c.tokens-1 && s==0) q[c.blocks-1].qs[31] = -128;
                    std::memcpy(src, q, ggml_row_size(GGML_TYPE_Q8_0,k));
                } else {
                    auto * f = reinterpret_cast<float *>(src);
                    for (int i=0; i<k; ++i) f[i] = float(int(gen()%8193)-4096)/4096.f;
                    quantize(f, q, k);
                }
            }
            for (int j=0; j<fan; ++j) {
                const int e = id[j];
                if (e < 0) continue;
                const auto * weights = static_cast<const char *>(w->data)+e*w->nb[2];
                const auto * q = inputs.data()+(j%c.slots)*c.blocks;
                auto * result = expected.data()+(t*fan+j)*c.rows;
                if (packed) stock_mxfp4(k, result, c.rows, weights, q, 1, c.rows);
                else for (int i=0; i<c.rows; ++i)
                    dot(k, result+i, 0, weights+i*w->nb[1], 0, q, 0, 1);
                if (scale) for (int i=0; i<c.rows; ++i) {
                    const int index = c.scale == scalar ? 0 : c.scale == per_expert ? e : e*c.rows+i;
                    result[i] *= static_cast<const float *>(scale->data)[index];
                }
            }
        }
        auto * out = ggml_mul_mat_id_ext(ctx, w, x, ids, scale, nullptr);
        auto * graph = ggml_new_graph_custom(ctx, 16, false);
        ggml_build_forward_expand(graph, out);
        for (int workers : {1,3,4}) {
            std::memset(out->data, 0x55, ggml_nbytes(out));
            if (ggml_graph_compute_with_ctx(ctx,graph,workers) != GGML_STATUS_SUCCESS ||
                ggml_nbytes(out) != expected.size()*sizeof(float)) {
                std::fprintf(stderr,"MXFP4 %s graph failed at K=%d M=%d tokens=%d slots=%d workers=%d\n",
                             packed ? "repacked" : "raw", k, c.rows, c.tokens, c.slots, workers);
                std::exit(2);
            }
            const auto * got = static_cast<const float *>(out->data);
            for (int i=0; i<c.rows*fan*c.tokens; ++i) {
                if (!std::memcmp(got+i,expected.data()+i,sizeof(float))) continue;
                std::fprintf(stderr,"MXFP4 %s K=%d M=%d slots=%d workers=%d token=%d slot=%d row=%d "
                             "expected %a, got %a\n", packed ? "repacked" : "raw", k, c.rows, c.slots,
                             workers, i/c.rows/fan, (i/c.rows)%fan, i%c.rows, expected[i], got[i]);
                std::exit(2);
            }
            ++graphs;
        }
        ggml_free(ctx);
        ggml_backend_buffer_free(buf);
        ggml_free(wc);
    }
    std::printf("MXFP4 expert graphs match stock for all %d layouts and worker counts.\n",graphs);
}
