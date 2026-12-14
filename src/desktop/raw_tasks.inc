// All workers have completed quantization and initialized the per-expert
// counters to nth. For long prefill, use counter zero to schedule complete
// row strips across experts. Each strip sees every routed token, so a
// transpose can serve up to 32 vectors, including nonadjacent positions.
if (!params->use_ref && ne12 >= 128 && (type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q5_0) &&
    n_as > 0 && ne01 >= 8 && ne01 % 8 == 0 && ne01 <= INT32_MAX) {
    const int strip = llmcpu_raw_strip();
    if (strip && ((ne01+strip-1)/strip)*n_as < INT32_MAX-nth &&
        llmcpu_use_pairs(type, ne00, nb01, ne01, ne12)) {
        const int strips = (int)((ne01+strip-1)/strip);
        const void * wdata = src1->type == vec_dot_type ? src1->data : params->wdata;
        const size_t row_size = ggml_row_size(vec_dot_type, ne10);
        atomic_int * next = (atomic_int *)atomic_current_chunk;
        int job = ith, base = 0;
        for (int e = 0; e < n_as; ++e) {
            const int64_t count = matrix_row_counts[e];
            if (!count) continue;
            const char * weights = (const char *)src0->data + e*nb02;
            while (job < base+strips) {
                const int64_t start = (int64_t)(job-base)*strip;
                ggml_compute_forward_mul_mat_id_one_chunk(
                    dst, src0, src1, ids, e, start, MIN(ne01, start+strip), 0, count,
                    weights, matrix_rows, row_size, src1_cont, wdata);
                job = atomic_fetch_add_explicit(next, 1, memory_order_relaxed);
            }
            base += strips;
        }
        ggml_compute_forward_mul_mat_id_scale(params, dst);
        return;
    }
}
