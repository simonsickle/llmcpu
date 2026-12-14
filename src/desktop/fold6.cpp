// The tiled reference includes ggml.h, but not ggml-cpu-impl.h, in
// tiled-kernel.cpp. Test __FMA__ before the CPU header can define it for
// MSVC. The two compilers use distinct FP32 epilogues in this revision.
#include "rows.h"
#if defined(__FMA__)
static constexpr bool tiled_fma = true;
#else
static constexpr bool tiled_fma = false;
#endif
#include "ggml-cpu-impl.h"
#include "tiles.hpp"
#include "slab8.hpp"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>

extern "C" {
void llmcpu_fold6_eight(int, void *, const void *, void *);
void llmcpu_fold6_inputs(int, void *, const void *, size_t);
void llmcpu_fold6_tile(int, float *, const void *, const void *, int);
void llmcpu_fold6_fma(int, float *, const void *, const void *, int);
void llmcpu_q6k_slab8(int, float *, const void *, const void *);
void llmcpu_q6k_slab8_fma(int, float *, const void *, const void *);
}

extern "C" void llmcpu_q6k_tiled8(int blocks, float * out, const void * weights, const void * activations) {
    const auto kernel=tiled_fma ? llmcpu_q6k_slab8_fma : llmcpu_q6k_slab8;
    kernel(blocks,out,weights,activations);
}

namespace {
constexpr int max_rows = 192;
constexpr int max_tokens = 256;
constexpr int weight_bytes = 210; // sizeof(block_q6_K), checked in dispatch.cpp
constexpr int input_bytes = 292;  // sizeof(block_q8_K)

struct alignas(32) Inputs {
    int16_t words[4][256];
    float scales[8];
};
struct alignas(32) Weights {
    int16_t pairs[128][24][2];
    float scales[24];
};
struct alignas(64) Workspace {
    Inputs x[max_tokens/4];
    Weights w;
    int16_t scratch[8][256];
    float sums[max_rows*max_tokens];
};
static_assert(sizeof(Inputs) == 2080 && offsetof(Inputs, scales) == 2048);
static_assert(sizeof(Weights) == 12384 && offsetof(Weights, scales) == 12288);

int setting(const char * name, int default_value, int limit, int unit) {
    const char * s = std::getenv(name);
    const int value = s ? std::atoi(s) : 0;
    return value > 0 && value <= limit && value%unit == 0 ? value : default_value;
}

// The scratch belongs to one worker. Fold each block of 24 weight rows
// once, amortizing its expansion across the whole group of input tokens.
// The fixed 24 x 4 kernel writes only within padded private storage.
void product(Workspace & panel, int blocks, int rows, int tokens, const char * weights, const char * input,
             float * dst, size_t pitch) {
    const int groups = (tokens+3)/4;
    const int stride = (rows+23)/24*24;
    const int row_bytes = blocks*weight_bytes;
    const int token_bytes = blocks*input_bytes;
    const auto kernel = tiled_fma ? llmcpu_fold6_fma : llmcpu_fold6_tile;
    std::fill_n(panel.sums, stride*groups*4, 0.f);
    if (tokens%4) std::memset(&panel.x[groups-1], 0, sizeof(Inputs));
    for (int k=0; k<blocks; ++k) {
        for (int j=0; j<tokens; j+=4) {
            const char * x = input+size_t(j)*token_bytes+size_t(k)*input_bytes;
            llmcpu_fold6_inputs(std::min(4,tokens-j), &panel.x[j/4], x, token_bytes);
        }
        for (int i=0; i<rows; i+=24) {
            const int count = std::min(24, rows-i);
            if (count < 24) std::memset(&panel.w, 0, sizeof panel.w);
            for (int r=0; r<count; r+=8) {
                const char * w = weights+size_t(i+r)*row_bytes+size_t(k)*weight_bytes;
                auto * group = reinterpret_cast<unsigned char *>(&panel.w)+4*r;
                llmcpu_fold6_eight(row_bytes, group, w, panel.scratch);
            }
            kernel(groups, panel.sums+i, &panel.w, panel.x, stride*4);
        }
    }
    for (int j=0; j<tokens; ++j)
        std::memcpy(dst+size_t(j)*pitch, panel.sums+j*stride, sizeof(float)*rows);
}
} // namespace

// The caller already converted the activations and published both the
// work queue and the temporary Q8_K matrix at the original ggml barrier.
// Unsupported inputs return without taking any jobs or writing output.
extern "C" bool llmcpu_fold6_product(const ggml_compute_params * p, const ggml_tensor * dst,
                                       void * workspace, size_t capacity, int row_tile, int token_tile, int tail_tasks) {
    const auto * w = dst->src[0];
    const auto * x = dst->src[1];
    if (!workspace || capacity < sizeof(Workspace) || uintptr_t(workspace)%alignof(Workspace) ||
            row_tile < 24 || row_tile > max_rows || row_tile%24 ||
            token_tile < 4 || token_tile > max_tokens || token_tile%4 || tail_tasks < 0 || tail_tasks > 16 ||
            p->nth < 1 || p->nth > 1024 || p->ith < 0 || p->ith >= p->nth ||
            !w || !x || !w->data || !x->data || !dst->data || w->extra ||
            w->type != GGML_TYPE_Q6_K || dst->type != GGML_TYPE_F32 ||
            (x->type != GGML_TYPE_F32 && x->type != GGML_TYPE_Q8_K) ||
            !ggml_is_matrix(w) || !ggml_is_matrix(x) || !ggml_is_matrix(dst) ||
            !ggml_is_contiguous(w) || dst->nb[0] != 4 || dst->nb[1]%4 ||
            w->ne[0] < 256 || w->ne[0]%256 || w->ne[0] > 1048576 ||
            w->ne[1] < 8 || w->ne[1]%8 || w->ne[1] > 1048576 ||
            x->ne[1] < 1 || x->ne[1] > 65536 || x->ne[0] != w->ne[0] ||
            dst->ne[0] != w->ne[1] || dst->ne[1] != x->ne[1] ||
            dst->nb[1] < size_t(w->ne[1])*4) return false;
    const int blocks = int(w->ne[0]/256);
    const int m = int(w->ne[1]), n = int(x->ne[1]);
    const bool direct = x->type == GGML_TYPE_Q8_K;
    if (direct ? !ggml_is_contiguous(x) : !p->wdata || p->wsize < size_t(blocks)*input_bytes*n)
        return false;

    const auto * input = static_cast<const char *>(direct ? x->data : p->wdata);
    const auto * weights = static_cast<const char *>(w->data);
    const auto pitch = dst->nb[1]/4;
    const llmcpu::MatrixPlan schedule(m,n,24,row_tile,token_tile,p->nth,tail_tasks);
    auto * panel = ::new (workspace) Workspace;
    for (int job=p->ith; job<schedule.jobs;
            job=p->threadpool ? ggml_threadpool_chunk_add(p->threadpool,1) : job+p->nth) {
        const auto r = schedule[job];
        product(*panel, blocks, r.rows, r.cols, weights+size_t(r.row)*blocks*weight_bytes,
                input+size_t(r.col)*blocks*input_bytes, static_cast<float *>(dst->data)+r.col*pitch+r.row, pitch);
    }
    return true;
}

extern "C" bool llmcpu_tiled6(const ggml_compute_params * p, ggml_tensor * dst, void * ws, size_t capacity) {
    if (!llmcpu_use_fold6()) return false;
    static const int rows = setting("LLMCPU_FOLD6_ROWS", 96, max_rows, 24);
    static const int tokens = setting("LLMCPU_FOLD6_TOKENS", 256, max_tokens, 4);
    static const int tail = [] {
        const auto * v = std::getenv("LLMCPU_FOLD6_TAIL");
        return v && !std::strcmp(v,"0") ? 0 : setting("LLMCPU_FOLD6_TAIL", 2, 16, 1);
    }();
    if (!llmcpu_fold6_product(p, dst, ws, capacity, rows, tokens, tail)) return false;
    static const bool traced = [] {
        if (std::getenv("LLMCPU_TRACE"))
            std::fprintf(stderr, "llmcpu folded Q6_K tiled prompt AVX-VNNI %dx%d %s tail %d\n",
                         rows, tokens, tiled_fma ? "fma" : "separate", tail);
        return true;
    }();
    (void) traced;
    return true;
}
