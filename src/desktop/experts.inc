// Included in ggml's row-major expert matmul chunk. The original route
// gives two input and output pointers, with no change to expert selection.
if (llmcpu_use_pairs(type, ne00, nb01, ir0_end-ir0_start, ir1_end-ir1_start)) {
    const int mode = llmcpu_panel_mode();
    const bool regroup = ((type == GGML_TYPE_Q8_0 && (mode & 2)) ||
                          (type == GGML_TYPE_Q5_0 && (mode & 4))) &&
                         ne12 >= 128 && !llmcpu_stable(ne12, 1) && (ir0_end-ir0_start)%8 == 0;
    const int minimum = type == GGML_TYPE_Q5_0 ? 16 : 8;
    const bool ordered = ir1_end-ir1_start >= minimum && (ir0_end-ir0_start)%8 == 0 &&
                         llmcpu_ordered_enabled(type, true);
    for (int64_t first = ir1_start; first < ir1_end;) {
        struct llmcpu_row vectors[32];
        const int count = (int)MIN(regroup || ordered ? 32 : 8, ir1_end-first);
        for (int j = 0; j < count; ++j) {
            struct mmid_row_mapping row = MMID_MATRIX_ROW(cur_a, first+j);
            const int64_t slot = row.i1 % ne11;
            vectors[j].input = (const char *)wdata +
                (src1_cont || src1->type != vec_dot_type ?
                    (slot + row.i2*ne11)*row_size : slot*nb11 + row.i2*nb12);
            vectors[j].output = (float *)((char *)dst->data + row.i1*nb1 + row.i2*nb2) + ir0_start;
        }
        if (src0->extra && (type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q5_0) &&
            (ne12 == 1 || ((!regroup || count < 8) && llmcpu_joint_enabled(count))) &&
            llmcpu_palette_product(src0, cur_a, ir0_start, ir0_end-ir0_start, vectors, count)) {
            first += count;
            continue;
        }
        const int grouped = count - count%4;
        int done = 0;
        if (regroup && grouped >= 8 &&
            llmcpu_prompt_routes(type, ne00, ir0_end-ir0_start, grouped,
                                 src0_cur+ir0_start*nb01, nb01, vectors)) {
            llmcpu_route_trace(type);
            done = grouped;
        } else if (ordered && count >= minimum &&
                   llmcpu_ordered_panel(type, ne00, ir0_end-ir0_start, count,
                                        src0_cur+ir0_start*nb01, nb01, vectors)) {
            done = count;
        }
        for (int j=done; j<count; j+=8) {
            llmcpu_pairs(type, ne00, src0_cur + ir0_start*nb01, nb01, ir0_end-ir0_start,
                         vectors+j, MIN(8, count-j));
        }
        first += count;
    }
    return;
}
