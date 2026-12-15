// A single mapped Q5_0 matrix. Every worker sees the same activation,
// so the exceptional -128 case declines before any worker writes.
if (src0->type==GGML_TYPE_Q5_0 && !src0->extra && !params->use_ref &&
    ne11==1 && ne12==1 && ne13==1 && ne02==1 && ne03==1 &&
    vec_dot_type==GGML_TYPE_Q8_0 && dst->type==GGML_TYPE_F32 &&
    ne01>=4LL*params->nth && ne01<=INT32_MAX && nb01 && (size_t)ne01<=SIZE_MAX/nb01 &&
    llmcpu_use_q50raw()) {
    const int64_t first=(ne01/4*params->ith/params->nth)*4;
    const int64_t end=params->ith+1==params->nth ? ne01 : (ne01/4*(params->ith+1)/params->nth)*4;
    const void * input=src1->type==vec_dot_type ? src1->data : params->wdata;
    if (llmcpu_q50raw_strip(ne00,(const char *)src0->data+first*nb01,nb01,input,
                            (float *)dst->data+first,end-first)) {
        ggml_compute_forward_mul_mat_scale(params,dst);
        return;
    }
}

// The input is now in ggml's contiguous activation work buffer. Never
// divide or reuse the threadpool counter across broadcasted matrices.
if (!params->use_ref && ne12 == 1 && ne13 == 1 && src1->type != vec_dot_type &&
    ((vec_dot_type == GGML_TYPE_BF16 && src0->type == GGML_TYPE_BF16) ||
     (vec_dot_type == GGML_TYPE_Q8_0 && (src0->type == GGML_TYPE_Q8_0 || src0->type == GGML_TYPE_Q5_0 ||
                                        src0->type == GGML_TYPE_MXFP4 ||
                                        (src0->type == GGML_TYPE_Q4_0 && ne11 > 1 && !src0->extra))) ||
     (vec_dot_type == GGML_TYPE_Q8_K && ((src0->type == GGML_TYPE_Q6_K && ne11 > 1) ||
                                        ((src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K) && !src0->extra)))) &&
    // Q5_0 has no dense tile descriptor. Preserve the extra-layout guard
    // here, before llmcpu_dense_tiles could turn an extra into a null.
    (src0->type != GGML_TYPE_Q5_0 || !src0->extra || ne11<8 || !llmcpu_use_q50_prompt256()) &&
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
