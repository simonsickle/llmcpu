// In a mixed-core pool a fast worker needn't wait for the slowest
// worker's static slice of each expert. Tasks consist of complete groups
// of eight neurons. The shared counter starts at nth before ggml's normal
// quantization barrier. Each worker visits only its own increasing job IDs.
if (llmcpu_grain > 0) {
    int job = ith;
    int base = 0;
    constexpr int capacity = 256;
    int order[capacity];
    const bool balance = n_as <= capacity && ne12 > 1 && llmcpu_balance_experts();
    const int items = balance ? llmcpu_expert_order(order, matrix_row_counts, int(n_as)) : int(n_as);
    for (int i = 0; i < items; ++i) {
        const int e = balance ? order[i] : i;
        const auto count = matrix_row_counts[e];
        if (count == 0) continue;
        const int end_job = base + int((ne01+llmcpu_grain-1)/llmcpu_grain);
        const char * expert = static_cast<const char *>(src0->data) + e*nb02;
        const auto * rows = &MMID_MATRIX_ROW(e, 0);
        while (job < end_job) {
            const int64_t start = int64_t(job-base)*llmcpu_grain;
            const int64_t end = start + llmcpu_grain < ne01 ? start + llmcpu_grain : ne01;
            int row = 0;
            if (count >= 2 && src0->type == GGML_TYPE_MXFP4) {
                row = llmcpu_mx_routed(rows, count, ne00, start, end, expert, nb01, wdata, ne11,
                                       nbw1, nbw2, dst->data, nb1, nb2);
            } else if (count >= 2) {
                row = llmcpu_routed(rows, count, ne00, start, end, expert, nb01, wdata, ne11,
                                    nbw1, nbw2, dst->data, nb1, nb2);
            }
            for (; row < count; ++row) {
                const auto & r = rows[row];
                auto out = reinterpret_cast<float *>(static_cast<char *>(dst->data) + r.i1*nb1 + r.i2*nb2);
                const auto * x = wdata + (r.i1 % ne11)*nbw1 + r.i2*nbw2;
                gemv<BLOC_TYPE, INTER_SIZE, NB_COLS, PARAM_TYPE>(
                    ne00, out+start, ne01, expert + start*nb01, x, 1, end-start);
            }
            job = ggml_threadpool_chunk_add(params->threadpool, 1);
        }
        base = end_job;
    }
    return;
}
