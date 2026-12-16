// A single real b13171 CPU graph per process. Output the initialized physical
// input tensors in source order and then the entire FP32 attention output.
#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static void require(bool ok, const char * message) {
    if (!ok) {
        std::fprintf(stderr, "Probe failed at %s\n", message);
        std::exit(1);
    }
}

static int number(const char * text, int limit) {
    char * end = nullptr;
    const long value = std::strtol(text, &end, 10);
    require(*end == '\0' && value > 0 && value <= limit, "argument range");
    return int(value);
}

static void emit(const ggml_tensor * t) {
    const size_t bytes = ggml_nbytes(t);
    require(std::fwrite(t->data, 1, bytes, stdout) == bytes, "binary stream");
}

int main(int argc, char ** argv) {
    if (argc != 8) return 2;
    const std::string mode = argv[1];
    const int nq = number(argv[2], 256), nk = number(argv[3], 8256);
    const int hq = number(argv[4], 32), hk = number(argv[5], 8);
    const int width = number(argv[6], 128), workers = number(argv[7], 5);
    const int streams = mode == "batch" ? 2 : 1;
    const bool permute = mode == "views";
    const ggml_type storage = mode == "fp32" ? GGML_TYPE_F32 : GGML_TYPE_F16;
    require(hq % hk == 0 && width % 16 == 0, "head layout");
    ggml_cpu_init();
    auto * ctx = ggml_init({64u << 20, nullptr, false});
    require(ctx != nullptr, "context");

    uint32_t state = 0x65b7d831;
    auto value = [&] {
        state = 1664525u * state + 1013904223u;
        if ((state & 127u) == 0) return (state & 128u) ? -0.0f : 0.0f;
        return (int(state >> 11) - 1048576) * 0x1p-20f;
    };
    auto fill = [&](ggml_tensor * t) {
        if (t->type == GGML_TYPE_F32) {
            auto * p = static_cast<float *>(t->data);
            for (int64_t i = 0; i < ggml_nelements(t); ++i) p[i] = value();
        } else {
            auto * p = static_cast<ggml_fp16_t *>(t->data);
            for (int64_t i = 0; i < ggml_nelements(t); ++i) p[i] = ggml_fp32_to_fp16(value());
        }
        return t;
    };
    auto heads = [&](ggml_type type, int n, int h) {
        if (permute) {
            auto * base = fill(ggml_new_tensor_4d(ctx, type, width, h, n, streams));
            return ggml_permute(ctx, base, 0, 2, 1, 3);
        }
        return fill(ggml_new_tensor_4d(ctx, type, width, n, h, streams));
    };
    auto * q = heads(GGML_TYPE_F32, nq, hq);
    ggml_tensor * k;
    if (mode == "offset") {
        // Non-vector-aligned row starts and a lane-specific exact fraction.
        auto * base = fill(ggml_new_tensor_3d(ctx, storage, width+9, nk, hk));
        k = ggml_view_4d(ctx, base, width, nk, hk, 1, base->nb[1], base->nb[2], base->nb[3], 6);
        for (int head = 0; head < hk; ++head) for (int j = 0; j < nk; ++j) {
            auto * p = static_cast<ggml_fp16_t *>(k->data) + (head*nk+j)*(width+9);
            for (int i = 0; i < width; ++i)
                p[i] = ggml_fp32_to_fp16(((17*i+5*j+3*head) % 257 - 128) / 128.f);
        }
    } else {
        k = heads(storage, nk, hk);
    }
    auto * v = heads(storage, nk, hk);

    ggml_tensor * mask = nullptr;
    if (mode != "nomask") {
        const int cols = nk + (permute || mode == "maskpad" ? 16 : 0), mh = mode == "perhead" ? 2 : 1;
        mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, cols, nq, mh, streams);
        auto * p = static_cast<ggml_fp16_t *>(mask->data);
        for (int b = 0; b < streams * mh; ++b) {
            for (int t = 0; t < nq; ++t) {
                for (int j = 0; j < cols; ++j) {
                    bool hide = j >= nk || j > std::max(0, nk - nq) + t;
                    if (mode == "empty" || (mode == "skip" && j < 64)) hide = true;
                    if (mode == "long" && j >= 64 && j < nk - 64) hide = true;
                    float bias = (t + j + b) % 11 ? 0.f : -0.f;
                    if (mode == "mixed" || permute) {
                        if (t == 5 || (j % 37 == 2)) hide = true;
                        if (j % 7 == 3) bias = value();
                        if (j == 65) bias = 7.5f;
                    }
                    if (mode == "positive" || mode == "maskpad" || mode == "negative" || mode == "signed") {
                        hide = j >= nk;
                        bias = mode == "negative" || (mode == "signed" && j % 2) ? -0.f : 0.f;
                    } else if (mode == "diagonal") {
                        bias = 0.f;
                    } else if (mode == "mixture") {
                        hide = j % 64 == 11;
                        bias = j % 64 == 7 ? -0.5f : 0.f;
                    } else if (mode == "alternate") {
                        // Mixed, visible, hidden, then mixed again. Include a
                        // finite bias after the shortcuts to expose stale rows.
                        const int tile = j / 64;
                        hide = tile == 2 || (tile == 0 && j == 17);
                        bias = tile == 3 && j % 64 == 31 ? (t % 2 ? -0.5f : 0.5f) : 0.f;
                    }
                    *p++ = ggml_fp32_to_fp16(hide ? -INFINITY : bias);
                }
            }
        }
    }

    const float scale = mode == "zero" ? 0.f : 1.f / std::sqrt(float(width));
    ggml_tensor * y;
    if (mode == "rows") {
        auto * rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, nk);
        for (int j = 0; j < nk; ++j) static_cast<int32_t *>(rows->data)[j] = (5*j+7) % nk;
        y = ggml_flash_attn_ext_rows(ctx, q, k, v, mask, rows, scale, 0.f, 0.f);
    } else {
        y = ggml_flash_attn_ext(ctx, q, k, v, mask, scale,
                                mode == "alibi" ? 2.f : 0.f, mode == "cap" ? 1.25f : 0.f);
    }
    if (mode == "sinks") {
        ggml_flash_attn_ext_set_sinks(y, fill(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hq)));
    }
    if (mode == "bias") {
        auto * bias = fill(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 7, hq, nq));
        auto * bins = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, nk, nq);
        for (int i = 0; i < nk*nq; ++i) static_cast<int32_t *>(bins->data)[i] = i % 7;
        ggml_flash_attn_ext_set_bias(y, bias, bins);
    }

    // Put canaries on both sides of the graph output and the plan's workspace.
    const int count = width * hq * nq * streams;
    require(y->type == GGML_TYPE_F32 && ggml_nelements(y) == count && ggml_is_contiguous(y), "result shape");
    std::vector<float> output(count + 32, -412.75f);
    auto * data = output.data() + 16;
    y->data = data;
    std::memset(data, 0xff, count * sizeof(float));
    auto * graph = ggml_new_graph_custom(ctx, 32, false);
    ggml_build_forward_expand(graph, y);
    auto plan = ggml_graph_plan(graph, workers, nullptr);
    require(plan.n_threads == workers && plan.work_size > 0, "worker plan");
    std::vector<uint8_t> scratch(plan.work_size + 128, 0xcd);
    plan.work_data = scratch.data() + 64;
    plan.use_ref = mode == "ref";
    for (int i = 0; i < 8; ++i) if (y->src[i]) emit(y->src[i]);
    require(ggml_graph_compute(graph, &plan) == GGML_STATUS_SUCCESS, "execution");
    for (int i = 0; i < 16; ++i)
        require(output[i] == -412.75f && data[count+i] == -412.75f, "output guard");
    for (int i = 0; i < 64; ++i)
        require(scratch[i] == 0xcd && plan.work_data[plan.work_size+i] == 0xcd, "workspace guard");
    bool any = false;
    for (int i = 0; i < count; ++i) {
        require(std::isfinite(data[i]), "finite FP32 output");
        if ((mode == "mixed" || permute) && i / (width*hq) == 5)
            require(data[i] == 0, "fully masked row");
        any |= data[i] != 0;
    }
    require(any == (mode != "empty"), "mask coverage");
    emit(y);
    require(std::fflush(stdout) == 0, "flush");
    ggml_free(ctx);
}
