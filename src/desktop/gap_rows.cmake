# b13171 normally only accepts adjacent sequence IDs in a multi-stream
# batch. During a validated, ordered pool8 call, use separate sequence
# sets and the CPU backend's existing indexed flash-attention operation.
set(KV_SOURCE "${LLAMA}/src/llama-kv-cache.cpp")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${KV_SOURCE}")
file(READ "${KV_SOURCE}" KV_TEXT)
replace_once(KV_TEXT "balloc.split_equal(n_ubatch, true, 0)"
    "balloc.split_equal(n_ubatch, !llmcpu_slots::sparse_cache(this), 0)")
replace_once(KV_TEXT "        auto sinfos = prepare(ubatches);" [=[        if (llmcpu_slots::sparse_cache(this)) {
            const auto * plan=llmcpu_slots::cache_plan(this);
            if (!plan || ubatches.size()!=1 || embd_all || n_stream!=8 || get_size()!=plan->cells ||
                    v_trans || !plan->matches(ubatches[0].seq_id_unq,ubatches[0].n_seqs_unq)) break;
            const auto & u=ubatches[0];
            bool ok=u.data && u.equal_seqs() && u.n_seq_tokens==1 && u.n_tokens==u.n_seqs_unq &&
                    u.n_seqs==u.n_seqs_unq && u.seq_id && u.n_seq_id && u.token && !u.embd;
            for (int i=0; ok && i<plan->count; ++i) {
                const auto id=uint32_t(plan->ids[i]);
                ok=u.n_seq_id[i]==1 && u.seq_id[i] && u.seq_id[i][0]==plan->ids[i] &&
                   id<seq_to_stream.size() && seq_to_stream[id]==id;
            }
            if (!ok) break;
        }
        auto sinfos = prepare(ubatches);]=])
set(PRIVATE_KV "${CMAKE_CURRENT_BINARY_DIR}/desktop-kv-cache.cpp")
file(CONFIGURE OUTPUT "${PRIVATE_KV}"
    CONTENT "#include \"${CMAKE_CURRENT_SOURCE_DIR}/gap_plan.hpp\"\n@KV_TEXT@" @ONLY)
set_source_files_properties("${KV_SOURCE}" TARGET_DIRECTORY llama PROPERTIES HEADER_FILE_ONLY TRUE)
target_sources(llama PRIVATE "${PRIVATE_KV}")

set(gap_input "void llm_graph_input_attn_kv::set_input(const llama_ubatch * ubatch) {")
replace_once(ROUTER_SOURCE "${gap_input}"
    "#include \"${CMAKE_CURRENT_SOURCE_DIR}/gap_matrix.inc\"\n${gap_input}")
# Keep the original per-stream mask. The row map is consumed by flash
# attention only, unlike the cell-list mask in a unified cache.
replace_once(ROUTER_SOURCE [=[    if (self_attn_mask.raw && self_attn_mask.raw->buffer) {
        mctx->set_input_attn_mask(self_attn_mask, ubatch, cparams.causal_attn);
    }
}

bool llm_graph_input_attn_kv::can_reuse]=] [=[    if (self_attn_mask.raw && self_attn_mask.raw->buffer) {
        auto mask=self_attn_mask;
        if (!cparams.kv_unified && mask.rows) {
            const auto * plan=llmcpu_slots::gap_rows(ubatch->data.get());
            auto * rows=mask.rows;
            GGML_ASSERT(plan && plan->matches(ubatch->seq_id_unq,ubatch->n_seqs_unq) &&
                        rows->buffer && ggml_backend_buffer_is_host(rows->buffer) &&
                        rows->type==GGML_TYPE_I32 && ggml_is_contiguous(rows));
            const bool filled=plan->fill(static_cast<int32_t *>(rows->data),rows->ne[0],rows->ne[1]);
            GGML_ASSERT(filled);
            mask.rows=nullptr;
        }
        mctx->set_input_attn_mask(mask, ubatch, cparams.causal_attn);
    }
}

bool llm_graph_input_attn_kv::can_reuse]=])
# allow_reuse already compares every ID for equal-sequence graphs. Check
# the current input shape as well before filling the new per-stream map.
replace_once(ROUTER_SOURCE [=[    res &= can_reuse_attn_mask(self_attn_mask, mctx, params.ubatch, params.cparams);

    return res;
}

void llm_graph_input_attn_k::set_input]=] [=[    auto mask=self_attn_mask;
    if (!params.cparams.kv_unified) {
        const auto * plan=llmcpu_slots::gap_rows(params.ubatch.data.get());
        if (plan) {
            if (!mask.rows || !plan->matches(params.ubatch.seq_id_unq,params.ubatch.n_seqs_unq) ||
                    mask.rows->ne[0]!=llmcpu_slots::gap_plan::cells || mask.rows->ne[1]!=plan->count)
                return false;
            mask.rows=nullptr;
        }
    }
    res &= can_reuse_attn_mask(mask, mctx, params.ubatch, params.cparams);

    return res;
}

void llm_graph_input_attn_k::set_input]=])
replace_once(ROUTER_SOURCE [=[    auto inp = build_attn_inp_kv_impl(ctx0, ubatch, hparams, cparams, mctx_cur);

    return (llm_graph_input_attn_kv *) res->add_input(std::move(inp));]=] [=[    auto inp = build_attn_inp_kv_impl(ctx0, ubatch, hparams, cparams, mctx_cur);
    if (const auto * plan=llmcpu_slots::gap_rows(ubatch.data.get())) {
        auto & a=inp->self_attn_mask;
        GGML_ASSERT(!cparams.kv_unified && cparams.flash_attn && !a.rows && a.raw &&
                    a.n_kv==llmcpu_slots::gap_plan::cells && a.raw->ne[0]==a.n_kv &&
                    a.raw->ne[1]==1 && a.raw->ne[3]==plan->count &&
                    plan->matches(ubatch.seq_id_unq,ubatch.n_seqs_unq));
        a.rows=ggml_new_tensor_2d(ctx0,GGML_TYPE_I32,a.n_kv,plan->count);
        ggml_set_input(a.rows);
        ggml_set_name(a.rows,"llmcpu_gap_rows");
    }

    return (llm_graph_input_attn_kv *) res->add_input(std::move(inp));]=])
replace_once(ROUTER_SOURCE [=[    ggml_tensor * cur = build_attn_mha(q, k, v, kq_mask, kv_rows, kq_b, nullptr, sinks, v_mla, 0, kq_scale, il,
            mctx_cur->get_k_scale(il), mctx_cur->get_v_scale(il));]=] [=[    if (!cparams.kv_unified && kv_rows) {
        const auto * plan=llmcpu_slots::gap_rows(ubatch.data.get());
        GGML_ASSERT(plan && !kq_b && !sinks && !v_mla && q->ne[2]==plan->count);
        k=llmcpu_slots::slab(ctx0,k,*plan);
        v=llmcpu_slots::slab(ctx0,v,*plan);
    }
    ggml_tensor * cur = build_attn_mha(q, k, v, kq_mask, kv_rows, kq_b, nullptr, sinks, v_mla, 0, kq_scale, il,
            mctx_cur->get_k_scale(il), mctx_cur->get_v_scale(il));]=])
