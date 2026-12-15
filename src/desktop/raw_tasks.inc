#ifdef __linux__
// After the existing barrier, while peers start the real expert products.
// No tickets are removed or reassigned. Worker zero still owns ticket zero.
if (!ith && nth>=2 && !params->use_ref && type==GGML_TYPE_MXFP4 &&
    n_as==32 && ne00==2880 && ne01==2880 && ne11==1) {
    llmcpu_after_hint_fn * later=llmcpu_after_hint();
    if (later) later(src0,src1,matrix_row_counts);
}
#endif
// All workers have completed quantization and initialized the per-expert
// counters to nth. Each worker visits increasing ticket numbers from
// counter zero. No strip crosses an expert or splits an input panel.
if (!params->use_ref && n_as > 0 && ne01 <= INT32_MAX &&
    (type == GGML_TYPE_MXFP4 || (ne12 >= 128 && ne01 >= 8 && ne01%8 == 0 &&
     (type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q5_0)))) {
    int strip = 0, strips = 0;
    if (type == GGML_TYPE_MXFP4) {
        const int requested = llmcpu_mx_strip(ne12);
        if (requested && llmcpu_use_pairs(type, ne00, nb01, ne01, ne12)) {
            int active = 0;
            for (int e = 0; e < n_as; ++e) active += matrix_row_counts[e] > 0;
            const struct llmcpu_mx_strips plan = llmcpu_mx_partition(ne01, requested, active, nth);
            strip = plan.width;
            strips = plan.count;
        }
    } else {
        strip = llmcpu_raw_strip();
        if (strip && llmcpu_use_pairs(type, ne00, nb01, ne01, ne12))
            strips = (int)((ne01+strip-1)/strip);
    }
    if (strips && (int64_t)strips*n_as < INT32_MAX-nth) {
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
                const int64_t end = job+1 == base+strips ? ne01 : start+strip;
                ggml_compute_forward_mul_mat_id_one_chunk(
                    dst, src0, src1, ids, e, start, end, 0, count,
                    weights, matrix_rows, row_size, src1_cont, wdata);
                job = atomic_fetch_add_explicit(next, 1, memory_order_relaxed);
            }
            base += strips;
        }
        ggml_compute_forward_mul_mat_id_scale(params, dst);
        return;
    }
}
