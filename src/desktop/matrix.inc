// The input is now in ggml's contiguous activation work buffer. Never
// divide or reuse the threadpool counter across broadcasted matrices.
if (!params->use_ref && ne12 == 1 && ne13 == 1 && src1->type != vec_dot_type &&
    ((vec_dot_type == GGML_TYPE_BF16 && src0->type == GGML_TYPE_BF16) ||
     (vec_dot_type == GGML_TYPE_Q8_0 && (src0->type == GGML_TYPE_Q8_0 || src0->type == GGML_TYPE_Q5_0 ||
                                        src0->type == GGML_TYPE_MXFP4)) ||
     (vec_dot_type == GGML_TYPE_Q8_K && ((src0->type == GGML_TYPE_Q6_K && ne11 > 1) ||
                                        ((src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K) && !src0->extra)))) &&
    nb01 % ggml_type_size(src0->type) == 0 && nb1 % sizeof(float) == 0 &&
    ((ne11 == 1 && src0->extra && dst->type == GGML_TYPE_F32 &&
      llmcpu_dense_one(params, src0, params->wdata, dst->data)) ||
     llmcpu_dense_packed(params, ne01, ne11, ne00/ggml_blck_size(vec_dot_type),
                 src0->data, nb01/ggml_type_size(src0->type),
                 params->wdata, ne00/ggml_blck_size(vec_dot_type), dst->data, nb1/sizeof(float),
                 src0->type, vec_dot_type, dst->type,
                 ne11 > 1 && src0->extra ? llmcpu_dense_tiles(src0) : NULL))) {
    ggml_compute_forward_mul_mat_scale(params, dst);
    return;
}
