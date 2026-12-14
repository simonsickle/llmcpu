// Decode and prefill sum the same masked KV pairs in different orders.
// Preserve a one-token query's KV partitioning when checking a short run
// of proposals. Share the actual KV tensors. All temporary metadata is
// private to this worker and no extra state is retained between graphs.
if (llmcpu_stable(neq1, 8) && !use_ref && !kv_rows && neq3 == 1 &&
    ((!dst->src[6] && !dst->src[7]) || (dst->src[6] && dst->src[7] &&
        dst->src[6]->ne[2] >= neq1 && dst->src[7]->ne[1] >= neq1)) &&
    kv_is_f32_or_f16 && k->type == v->type &&
    q->type == GGML_TYPE_F32 && nek1 >= 512 && nek1 == nev1 && dst->src[3] &&
    dst->src[3]->type == GGML_TYPE_F16 && dst->src[3]->ne[1] >= neq1 &&
    dst->src[3]->ne[0] >= nek1 && dst->src[3]->nb[0] == sizeof(uint16_t)) {
    const auto range = llmcpu_get_verify();
    // A draft may span two more 256-position KV pages. Trim them only
    // when every additional key is explicitly masked for this query.
    auto extent = [&](int64_t index) -> int64_t {
        const int64_t cap = ((int64_t(range.start) + index)/256 + 1)*256;
        if (cap <= 0 || (cap+256 != nek1 && cap+512 != nek1)) return nek1;
        const int pages = int((nek1-cap)/256);
        const auto * mask = dst->src[3];
        for (int64_t h = 0; h < mask->ne[2]; ++h) {
            const auto * p = (const uint16_t *) ((const char *) mask->data + index*mask->nb[1] + h*mask->nb[2]);
            if (!llmcpu_masked_pages(pages, p+cap)) return nek1;
        }
        return cap;
    };

    // One output row (query, head) is independent of every other one.
    // Give all of its decode chunks to one worker. Keep the exact chunk
    // boundaries and upstream reducer, but synchronize just once per
    // operation rather than twice per token. The shared ggml arena is
    // partitioned into private aligned regions, each holding one row.
    const int splits = range.kv_splits ? range.kv_splits : nth;
    const int64_t scratch = DK+2*DV+CACHE_LINE_SIZE_F32;
    const int64_t stride = 2+DV;
    auto workspace = [&](int n) {
        return ((scratch+n*stride*splits+CACHE_LINE_SIZE_F32-1)/CACHE_LINE_SIZE_F32)*CACHE_LINE_SIZE_F32;
    };
    int group = llmcpu_grouped_kv_requested() ? llmcpu_kv_view_size(dst) : 1;
    if (group>1 && (size_t(workspace(group))>params->wsize/sizeof(float)/nth || neq2/group*neq1<nth))
        group=1;
    const int64_t per = workspace(group);
    if (neq2 > 0 && neq2 <= INT32_MAX/neq1 && neq2*neq1 >= nth &&
        splits > 0 && splits <= nth && params->wdata && per > 0 &&
        size_t(per) <= params->wsize/sizeof(float)/nth && ggml_is_contiguous(dst) &&
        dst->nb[1] == size_t(DV)*sizeof(float) && llmcpu_private_kv(int(neq1))) {
        int64_t lengths[LLMCPU_VERIFY_LIMIT];
        for (int i=0; i<neq1; ++i) lengths[i] = extent(i);
        ggml_compute_params worker = *params;
        worker.ith = 0;
        worker.nth = 1;
        worker.wdata = (float *) params->wdata + per*ith;
        worker.wsize = per*sizeof(float);
        float * partials = (float *) worker.wdata + scratch;
        // Only the reducer needs a single-head view. The inner dot uses
        // the real head and token, including any relative-position bias.
        ggml_tensor query = *q, keys = *k, output = *dst;
        query.ne[2] = query.ne[1] = output.ne[1] = output.ne[2] = 1;
        output.src[0] = &query;
        output.src[1] = &keys;
        llmcpu_kv_group selected(group>1 ? dst : nullptr);
        const int total = int(neq1*neq2/group);
        const int step = std::clamp(total/(nth*8), 1, 8);
        if (ith == 0) ggml_threadpool_chunk_set(params->threadpool, nth);
        ggml_barrier(params->threadpool);
        for (int job = ith; job <= (total-1)/step; job = ggml_threadpool_chunk_add(params->threadpool,1)) {
            const int first = job*step;
            const int count = std::min(step,total-first);
            for (int ir=first; ir<first+count; ++ir) {
                const int64_t index = ir%neq1;
                const int64_t head = ir/neq1;
                keys.ne[1] = lengths[index];
                if (group>1) {
                    selected.select(dst,0,int(index),int(head)*group,group,keys.ne[1]);
                    if (keys.ne[1]<512) {
                        llmcpu_kv_chunk(&worker,&selected.out,0,keys.ne[1],nullptr,0,true);
                    } else {
                        const int64_t chunk=(keys.ne[1]+splits-1)/splits;
                        for (int i=0; i<splits && i*chunk<keys.ne[1]; ++i)
                            llmcpu_kv_chunk(&worker,&selected.out,i*chunk,std::min((i+1)*chunk,keys.ne[1]),
                                            partials+i*stride,splits*stride,true);
                        ggml_flash_attn_ext_reduce_partials(&worker,&selected.out,splits,chunk);
                    }
                    continue;
                }
                if (keys.ne[1] < 512) {
                    ggml_compute_forward_flash_attn_ext_f16_one_chunk(&worker,dst,ir,ir+1,0,keys.ne[1],nullptr,0);
                    continue;
                }
                const int64_t chunk = (keys.ne[1]+splits-1)/splits;
                for (int i=0; i<splits && i*chunk<keys.ne[1]; ++i) {
                    // A stride of zero selects a single private record,
                    // independently of the global row number.
                    ggml_compute_forward_flash_attn_ext_f16_one_chunk(&worker,dst,ir,ir+1,
                            i*chunk,std::min((i+1)*chunk,keys.ne[1]),partials+i*stride,0);
                }
                output.data = (char *) dst->data + head*dst->nb[1] + index*dst->nb[2];
                ggml_flash_attn_ext_reduce_partials(&worker,&output,splits,chunk);
            }
        }
        return;
    }

    for (int64_t index = 0; index < neq1; ++index) {
        ggml_tensor query = *q, output = *dst, mask = *dst->src[3];
        ggml_tensor keys = *k, values = *v;
        query.data = (char *) q->data + index*q->nb[1];
        mask.data = (char *) mask.data + index*mask.nb[1];
        output.data = (char *) dst->data + index*dst->nb[2];
        query.ne[1] = mask.ne[1] = output.ne[2] = 1;
        output.src[0] = &query;
        output.src[1] = &keys;
        output.src[2] = &values;
        output.src[3] = &mask;
        // Inkling's relative-position bias is indexed by query, as is
        // the lookup table that maps key positions to relative bins.
        ggml_tensor bias, bins;
        if (dst->src[6]) {
            bias = *dst->src[6];
            bins = *dst->src[7];
            bias.data = (char *) bias.data + index*bias.nb[2];
            bins.data = (char *) bins.data + index*bins.nb[1];
            bias.ne[2] = bins.ne[1] = 1;
            output.src[6] = &bias;
            output.src[7] = &bins;
        }

        keys.ne[1] = values.ne[1] = mask.ne[0] = extent(index);
        // One decode chunk may be shared by several workers. Keep the
        // original K interval, original head numbering and original
        // reducer. Only disjoint heads of that interval run in parallel.
        const int parts = range.kv_splits;
        if (parts > 0 && parts <= nth && keys.ne[1] >= 512) {
            const auto tile = llmcpu_kv_partition(neq2, parts, nth, ith);
            const int64_t chunk = (keys.ne[1]+parts-1)/parts;
            const int64_t start = tile.chunk*chunk;
            const int64_t stride = 2+DV;
            // ggml reserves one workspace and one partial per physical
            // worker per head. We need only 'parts' of those partials.
            auto * base = (float *) params->wdata + nth*(DK+2*DV+CACHE_LINE_SIZE_F32);
            if (start < keys.ne[1] && tile.first_head < tile.end_head) {
                ggml_compute_forward_flash_attn_ext_f16_one_chunk(params, &output,
                        tile.first_head, tile.end_head, start, std::min(start+chunk,keys.ne[1]),
                        base+tile.chunk*stride, parts*stride);
            }
            // The reducer skips chunks starting past the last key.
            ggml_barrier(params->threadpool);
            ggml_flash_attn_ext_reduce_partials(params, &output, parts, chunk);
        } else {
            ggml_compute_forward_flash_attn_ext_f16(params, &output);
        }
        // One row of partials is shared by all workers. No worker may
        // overwrite it before the previous reduction has finished.
        if (index+1 < neq1) ggml_barrier(params->threadpool);
    }
    return;
}


// For an unsplit decode, a worker owns complete groups of query heads.
// The scalar fallback must use the same assignment, with no shared queue.
if (!use_split_kv_path && !use_ref && neq1==1 && neq3==1 && k->type==GGML_TYPE_F16 &&
        v->type==GGML_TYPE_F16 && llmcpu_grouped_kv_requested() && kv_group_width(dst,nth)>1) {
    llmcpu_kv_chunk(params,dst,0,n_kv_cols,nullptr,0,true);
    return;
}

// Indexed QSA already uses independent, unsplit query reductions.
// Keep the upstream tiled prompt path whenever it would have been used.
if (!use_ref && kv_rows && neq1*neq3>1 && neq1>0 && neq3>0 && neq1<=LLMCPU_VERIFY_LIMIT &&
        neq3<=LLMCPU_VERIFY_LIMIT && neq2>0 && neq2<=INT32_MAX/(neq1*neq3) &&
        (neq1<ggml_fa_tile_config::Q || llmcpu_stable(neq1,8)) && llmcpu_grouped_kv_requested() &&
        kv_rows->ne[1]>=neq3 && (!dst->src[3] || dst->src[3]->ne[0]>=n_kv_cols)) {
    const int group=llmcpu_kv_view_size(dst);
    if (group>1 && neq1*neq3*neq2/group>=nth) {
        llmcpu_kv_group view(dst);
        auto worker=*params;
        worker.ith=0;
        worker.nth=1;
        worker.wsize=(DK+2*DV+CACHE_LINE_SIZE_F32)*sizeof(float);
        worker.wdata=static_cast<char *>(params->wdata)+ith*worker.wsize;
        const int heads=qsa_strip_width(dst,nth);
        if (heads) {
            // Share the cell strip across eight queries. Give the longest
            // causal prefixes to workers first to shorten the queue tail.
            const int sets=16/heads;
            const int jobs=int(neq3)*sets;
            if (ith==0) ggml_threadpool_chunk_set(params->threadpool,nth);
            ggml_barrier(params->threadpool);
            for (int j=ith; j<jobs; j=ggml_threadpool_chunk_add(params->threadpool,1)) {
                const int seq=int(neq3)-1-j/sets, first=(j%sets)*heads;
                if (qsa_compute_strip(dst,seq,first,heads)) {
                    static const bool used=[heads] {
                        if (std::getenv("LLMCPU_TRACE"))
                            std::fprintf(stderr,"llmcpu QSA cache strip %d heads\n",heads);
                        return true;
                    }();
                    (void)used;
                    continue;
                }
                // The worker owns all eight tokens and the same heads.
                // Overwrite each result if any mask or score was exceptional.
                for (int t=0; t<8; ++t) for (int h=first; h<first+heads; h+=2) {
                    view.select(dst,seq,t,h,2,n_kv_cols);
                    llmcpu_kv_chunk(&worker,&view.out,0,n_kv_cols,nullptr,0,true);
                }
            }
            return;
        }
        const int sets=int(neq2/group);
        const int jobs=int(neq1*neq3)*sets;
        if (ith==0) ggml_threadpool_chunk_set(params->threadpool,nth);
        ggml_barrier(params->threadpool);
        for (int j=ith; j<jobs; j=ggml_threadpool_chunk_add(params->threadpool,1)) {
            const int row=j/sets;
            view.select(dst,int(row/neq1),int(row%neq1),(j%sets)*group,group,n_kv_cols);
            llmcpu_kv_chunk(&worker,&view.out,0,n_kv_cols,nullptr,0,true);
        }
        return;
    }
}
