// Keep GGML's original worker interval, expert selection and gathered
// Q8_K row pointers. Only the tiled integer and FP32 product changes.
static const bool fold_routes = [] {
    const char * s = std::getenv("LLMCPU_FOLD_ROUTES");
    return !s || !std::strcmp(s,"1");
}();
if (fold_routes && nrows>=8 && ne00>=256 && ne00%256==0 && ne00<=1048576 && ne01<=1048576 &&
        dst->type==GGML_TYPE_F32 && nb0==sizeof(float) && nb1%sizeof(float)==0 &&
        nb2%sizeof(float)==0 &&
        ((src0->type==GGML_TYPE_Q4_K && llmcpu_use_fold4()) ||
         (src0->type==GGML_TYPE_Q5_K && llmcpu_use_fold5()) ||
         (src0->type==GGML_TYPE_Q6_K && llmcpu_use_fold6()))) {
    const int64_t first = g0*TILED_MMID_GROUP;
    const int64_t last = MIN(g1*TILED_MMID_GROUP,ne01);
    llmcpu_row vectors[TILED_TILE_ROWS];
    for (int64_t i=0; i<nrows; ++i) {
        const int32_t * map = expert_rows+2*(k+i);
        vectors[i].input = (const char *)rows[i];
        vectors[i].output = (float *)((char *)dst->data+map[0]*nb1+map[1]*nb2)+first;
    }
    const auto run = src0->type==GGML_TYPE_Q4_K ? llmcpu_fold4_routed :
                     src0->type==GGML_TYPE_Q5_K ? llmcpu_fold5_routed : llmcpu_fold6_routed;
    if (run((int)(ne00/256),src0_cur+first*nb01,nb01,last-first,
            vectors,(int)nrows,ws,sizeof(*ws))) {
        // A later expert window can return to the original tiled kernel.
        ::new (static_cast<void *>(ws)) tiled_ws;
        continue;
    }
}
