#pragma once
// Optional diagnostic build only. Aggregate time through the threadpool
// barrier on the main worker, before emitting one line per compute graph.
// No prompt or generated token data is logged.
struct llmcpu_profile {
    uint64_t elapsed[GGML_OP_COUNT][GGML_TYPE_COUNT + 1];
    uint64_t weight_bytes;
    uint64_t start;
    int64_t batch;
    bool trace;
    bool sparsity;
    char operand[512];
};

// Diagnostic only. Reconstruct each one-token activation with the CPU
// kernel's quantizer before the matmul consumes it. Count exactly empty
// stripes, including all the positions that would fit in each stripe.
// Weight the counts by the number of actual output dot products.
static void llmcpu_zero_profile(const struct ggml_tensor * node) {
    const bool routed = node->op == GGML_OP_MUL_MAT_ID;
    const struct ggml_tensor * w = node->src[0];
    const struct ggml_tensor * x = node->src[1];
    if (!w->buffer || ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
        x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float) || x->ne[2] != 1 || x->ne[3] != 1 ||
        (!routed && x->ne[1] != 1) || w->ne[0] != x->ne[0]) return;
    const int64_t experts = routed ? node->src[2]->ne[0] : 1;
    if (x->ne[1] < 1 || experts < 1 || experts % x->ne[1]) return;
    const enum ggml_type dot = ggml_get_type_traits_cpu(w->type)->vec_dot_type;
    if (dot != GGML_TYPE_Q8_K && dot != GGML_TYPE_Q8_0) return;
    const int step = dot == GGML_TYPE_Q8_K ? 256 : 32;
    if (x->ne[0] % step) return;
    int64_t z = 0, z4 = 0, z8 = 0, z32 = 0, small = 0;
    for (int64_t v = 0; v < x->ne[1]; ++v) {
        const float * src = (const float *)((const char *)x->data + x->nb[1]*v);
        for (int64_t i = 0; i < x->ne[0]; i += step) {
            block_q8_K a;
            block_q8_0 b;
            const int8_t * q;
            if (step == 256) {
                quantize_row_q8_K(src+i, &a, step);
                q = a.qs;
            } else {
                quantize_row_q8_0(src+i, &b, step);
                q = b.qs;
            }
            for (int j = 0; j < step; j += 32) {
                int any32 = 0, wide = 0;
                for (int k = j; k < j+32; k += 8) {
                    int any8 = 0;
                    for (int t = k; t < k+8; t += 4) {
                        int any4 = 0;
                        for (int t0 = t; t0 < t+4; ++t0) {
                            z += q[t0] == 0;
                            any4 |= q[t0];
                            wide |= q[t0] < -8 || q[t0] > 7;
                        }
                        z4 += any4 == 0 ? 4 : 0;
                        any8 |= any4;
                    }
                    z8 += any8 == 0 ? 8 : 0;
                    any32 |= any8;
                }
                z32 += any32 == 0 ? 32 : 0;
                small += wide == 0 ? 32 : 0;
            }
        }
    }
    const int64_t reuse = experts / x->ne[1] * w->ne[1];
    fprintf(stderr, "llmcpu zeros %s %s %lld %lld %lld %lld %lld %lld\n", ggml_type_name(w->type),
            !routed ? "dense" : x->ne[1] == 1 ? "shared" : "per-expert",
            (long long)(x->ne[0]*x->ne[1]*reuse), (long long)(z*reuse), (long long)(z4*reuse),
            (long long)(z8*reuse), (long long)(z32*reuse), (long long)(small*reuse));
}

// Optional diagnostic pass only. Record the set of experts selected for
// each projection before a later graph node can reuse the index buffer.
// No addresses, prompt text or generated tokens are included in the trace.
static void llmcpu_begin(struct llmcpu_profile * p, const struct ggml_tensor * node) {
    p->operand[0] = 0;
    if (p->sparsity && (node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID))
        llmcpu_zero_profile(node);
    if (p->trace && (node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID)) {
        const struct ggml_tensor * w = node->src[0];
        if (w->buffer && ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
            const bool routed = node->op == GGML_OP_MUL_MAT_ID;
            const int64_t experts = routed ? w->ne[2] : 1;
            const struct ggml_tensor * ids = routed ? node->src[2] : NULL;
            uint64_t tag = UINT64_C(14695981039346656037);
            for (const unsigned char * c = (const unsigned char *)w->name; *c; ++c) {
                tag = (tag ^ *c) * UINT64_C(1099511628211);
            }
            char selected[257] = "1";
            if (routed) {
                GGML_ASSERT(ids->type == GGML_TYPE_I32 && ids->ne[2] == 1 && ids->ne[3] == 1);
                GGML_ASSERT(experts > 0 && experts <= 1024);
                const int nibbles = (int)((experts+3)/4);
                memset(selected, 0, sizeof(selected));
                for (int64_t j = 0; j < ids->ne[1]; ++j) {
                    for (int64_t i = 0; i < ids->ne[0]; ++i) {
                        int32_t id;
                        memcpy(&id, (const char *)ids->data + i*ids->nb[0] + j*ids->nb[1], sizeof(id));
                        if (id == -1) continue; // inactive, zero-filled routing slot
                        GGML_ASSERT(id >= 0 && id < experts);
                        selected[nibbles-1-id/4] |= (char)(1 << (id%4));
                    }
                }
                for (int i = 0; i < nibbles; ++i) selected[i] = "0123456789abcdef"[(unsigned)selected[i]];
            }
            snprintf(p->operand, sizeof(p->operand), "%llx %s %lld %lld %lld %lld %lld %llu %s",
                     (unsigned long long)tag, ggml_type_name(w->type), (long long)w->ne[0],
                     (long long)w->ne[1], (long long)experts, routed ? (long long)ids->ne[0] : 1LL,
                     (long long)node->src[1]->ne[routed ? 2 : 1],
                     (unsigned long long)ggml_nbytes(w), selected);
        }
    }
    p->start = ggml_time_us();
}

static void llmcpu_record(struct llmcpu_profile * p, const struct ggml_tensor * node) {
    const uint64_t now = ggml_time_us();
    const bool product = node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID;
    const int type = product ? (int)node->src[0]->type : GGML_TYPE_COUNT;
    // Logical operand bytes per token, not hardware traffic counters. A
    // routed multiplication reads only the selected experts. Count every
    // visit to a repeated layer, even when it is resident in a cache.
    if (product && node->src[0]->buffer &&
        ggml_backend_buffer_get_usage(node->src[0]->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        uint64_t bytes = ggml_nbytes(node->src[0]);
        if (node->op == GGML_OP_MUL_MAT_ID) {
            bytes = bytes / node->src[0]->ne[2] * node->src[2]->ne[0];
        }
        p->weight_bytes += bytes;
    }
    if (node->op == GGML_OP_MUL_MAT_ID) {
        p->batch = MAX(p->batch, node->src[1]->ne[2]);
    } else if (node->op == GGML_OP_MUL_MAT && ggml_is_quantized(node->src[0]->type)) {
        p->batch = MAX(p->batch, node->src[1]->ne[1]);
    }
    p->elapsed[node->op][type] += now - p->start;
    if (p->operand[0]) fprintf(stderr, "llmcpu operand %s %llu\n", p->operand,
                                (unsigned long long)(now - p->start));
}

static void llmcpu_print_profile(const struct llmcpu_profile * p) {
    fprintf(stderr, "llmcpu profile %lld weights=%llu", (long long)p->batch, (unsigned long long)p->weight_bytes);
    for (int op = 0; op < GGML_OP_COUNT; ++op) {
        for (int t = 0; t <= GGML_TYPE_COUNT; ++t) {
            if (!p->elapsed[op][t]) continue;
            fprintf(stderr, " %s", ggml_op_name((enum ggml_op)op));
            if (t < GGML_TYPE_COUNT) fprintf(stderr, "/%s", ggml_type_name((enum ggml_type)t));
            fprintf(stderr, "=%llu", (unsigned long long)p->elapsed[op][t]);
        }
    }
    fputc('\n', stderr);
}
