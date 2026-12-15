// Two workers each take four experts. Four workers each take two.
// Three workers split the eight selected experts into 16-row groups.
// Keep each Q4_Kx8 record on one worker and write the original rank order.
static bool granite_rows(ggml_tensor * dst, int worker, int workers, bool repacked) {
    static const bool use = [] {
        const auto * opt = std::getenv("LLMCPU_GRANITE_ROWS");
        const auto * stock = std::getenv("LLMCPU_STOCK");
        return opt && !std::strcmp(opt, "1") && stock && !std::strcmp(stock, "0") &&
               llmcpu_avx512() && llmcpu_vnni() && !std::getenv("LLMCPU_NO_PAIRS") &&
               !std::getenv("LLMCPU_DIRECT_Q4") && !std::getenv("LLMCPU_DIRECT_RAW");
    }();
    if (!use || worker < 0 || worker >= workers || dst->src[3] || verifying.flags || verifying.records)
        return false;

    const auto * w = dst->src[0];
    const auto * x = dst->src[1];
    const auto * ids = dst->src[2];
    constexpr int fan = 8, experts = 32, group = 16;
    const bool gate_up = w->ne[0] == 1024 && w->ne[1] == 512 && w->type == GGML_TYPE_Q4_K;
    const bool down = w->ne[0] == 512 && w->ne[1] == 1024 &&
                      (w->type == GGML_TYPE_Q4_K || (!repacked && w->type == GGML_TYPE_Q6_K));
    if ((!gate_up && !down) || w->ne[2] != experts || w->ne[3] != 1 || !w->buffer ||
        !w->data || !ids->data || !x->data || !dst->data ||
        w->nb[0] != ggml_type_size(w->type) || w->nb[1] != ggml_row_size(w->type, w->ne[0]) ||
        w->nb[2] != size_t(w->ne[1])*w->nb[1] || ids->type != GGML_TYPE_I32 ||
        !ggml_is_vector(ids) || ids->ne[0] != fan || ids->nb[0] != sizeof(int32_t) ||
        x->type != GGML_TYPE_F32 || !ggml_is_matrix(x) || x->ne[0] != w->ne[0] ||
        x->ne[1] != (gate_up ? 1 : fan) || x->nb[0] != sizeof(float) ||
        x->nb[1] != sizeof(float)*x->ne[0] || dst->type != GGML_TYPE_F32 ||
        !ggml_is_matrix(dst) || dst->ne[0] != w->ne[1] || dst->ne[1] != fan ||
        dst->nb[0] != sizeof(float) || dst->nb[1] != sizeof(float)*dst->ne[0]) return false;

    const int width = int(w->ne[0]), rows = int(w->ne[1]);
    const auto * name = ggml_backend_buffer_name(w->buffer);
    if (repacked) {
        if (std::strcmp(name, "CPU_REPACK")) return false;
    } else {
        if (w->extra || (std::strcmp(name, "CPU") && std::strcmp(name, "CPU_Mapped"))) return false;
        if (w->type == GGML_TYPE_Q4_K && !llmcpu_use_pairs(w->type, width, w->nb[1], group, 1))
            return false;
    }

    // Validate every ID on every worker before producing output or hints.
    // Sort by physical expert for locality. The original rank selects the
    // input and the output, keeping the downstream weighted sum in order.
    struct Selection { int id, rank; };
    Selection order[fan];
    uint32_t selected = 0;
    for (int rank = 0; rank < fan; ++rank) {
        int32_t id;
        std::memcpy(&id, static_cast<const char *>(ids->data) + rank*ids->nb[0], sizeof id);
        if (id < 0 || id >= experts || (selected & (1u << id))) return false;
        selected |= 1u << id;
        int i = rank;
        while (i && order[i-1].id > id) {
            order[i] = order[i-1];
            --i;
        }
        order[i] = {id, rank};
    }
    if (worker == 0) {
        if (auto hint = hint_fn.load(std::memory_order_acquire)) {
            int64_t counts[experts]{};
            for (auto item : order) counts[item.id] = 1;
            hint(w, counts, experts, x);
        }
        static const bool trace = std::getenv("LLMCPU_TRACE") != nullptr;
        if (trace) {
            if (repacked) {
                static const int logged = std::fprintf(stderr, "llmcpu Granite Q4_Kx8 rows AVX-512 VNNI\n");
                (void) logged;
            } else if (w->type == GGML_TYPE_Q4_K) {
                static const int logged = std::fprintf(stderr, "llmcpu Granite Q4_K rows AVX-512 VNNI\n");
                (void) logged;
            } else {
                static const int logged = std::fprintf(stderr, "llmcpu Granite Q6_K rows AVX-512 VNNI\n");
                (void) logged;
            }
        }
    }

    const auto quantize = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float;
    const auto dot = ggml_get_type_traits_cpu(GGML_TYPE_Q6_K)->vec_dot;
    // Q8_K leaves the group sums of zero blocks untouched.
    alignas(64) char input[4*sizeof(block_q8_K)]{};
    int cached = -1;
    const auto apply = [&](int i, int start, int count) {
        const int rank = order[i].rank, column = gate_up ? 0 : rank;
        if (column != cached) {
            quantize(static_cast<const float *>(x->data) + column*width, input, width);
            cached = column;
        }
        auto * out = static_cast<float *>(dst->data) + rank*rows + start;
        const char * weights = static_cast<const char *>(w->data) + order[i].id*w->nb[2] + start*w->nb[1];
        if (repacked) {
            ggml_gemv_q4_K_8x8_q8_K(width, out, rows, weights, input, 1, count);
        } else if (w->type == GGML_TYPE_Q6_K) {
            for (int j = 0; j < count; ++j)
                dot(width, out+j, 0, weights+j*w->nb[1], 0, input, 0, 1);
        } else {
            const llmcpu_row vec{input, out};
            llmcpu_pairs(w->type, width, weights, w->nb[1], count, &vec, 1);
        }
    };
    if (workers == 2) {
        const int first = 4*worker;
        for (int i = first; i < first + 4; ++i) apply(i, 0, rows);
        return true;
    }
    if (workers == 4) {
        apply(2*worker, 0, rows);
        apply(2*worker + 1, 0, rows);
        return true;
    }
    const int groups = fan*(rows/group);
    const int end = group*(groups*(worker + 1)/3);
    for (int at = group*(groups*worker/3); at < end;) {
        const int i = at/rows;
        const int stop = std::min(end, (i + 1)*rows);
        apply(i, at - i*rows, stop - at);
        at = stop;
    }
    return true;
}
