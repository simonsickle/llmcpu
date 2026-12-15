// Run all three Qwen4 projections of a routed expert on the same
// worker. Only its final rows leave the worker. GGML still combines them
// in the original order with the original router weights.
#include "expert_pipe.hpp"
#include "repack.h"
#include "routes.hpp"
#include "vec.h"
#include "ggml-backend.h"
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>

extern "C" bool llmcpu_vnni();

namespace llmcpu {
namespace {
constexpr int width = 2048, hidden = 512, fan = 8, experts = 256, max_tokens = 8, lanes = 4;

bool packed(const ggml_tensor * t, int k, int n) {
    return t && t->type == GGML_TYPE_Q4_K && t->ne[0] == k && t->ne[1] == n &&
           t->ne[2] == experts && t->ne[3] == 1 && t->buffer && t->data && !t->view_src &&
           ggml_is_contiguous(t) && ggml_backend_buffer_get_type(t->buffer) == ggml_backend_cpu_repack_buffer_type();
}

struct Job {
    int index;
    int count;
    int row[lanes];
};

struct Location { int i1, i2; };

// Both the separate and the joined graphs use the repack backend's
// per-row Q8_K quantizer. The pair/triple/quad assembly only shares
// weight loads. It preserves each vector's reduction sequence.
template<int capacity>
void run_job(ggml_tensor * dst, const Job & job, const ggml_tensor * gate,
             const ggml_tensor * up, const ggml_tensor * down) {
    const auto * x = dst->src[0];
    const auto quantize = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float;
    alignas(64) block_q8_K input[capacity][width/QK_K], mid[capacity][hidden/QK_K];
    alignas(64) float g[capacity][hidden], u[capacity][hidden], activated[hidden];
    Location local[capacity], scatter[capacity];
    const int count = capacity == 1 ? 1 : job.count;
    for (int j = 0; j < count; ++j) {
        const int token = job.row[j]/fan;
        const char * row = static_cast<const char *>(x->data) + token*x->nb[2];
        quantize(reinterpret_cast<const float *>(row), input[j], width);
        local[j] = {j,j};
        scatter[j] = {job.row[j],j};
    }
    auto project = [&](const ggml_tensor * w, const Location * loc, const void * in,
                       size_t stride, void * out, size_t out_stride) {
        const char * rows = static_cast<const char *>(w->data) + job.index*w->nb[2];
        const auto * src = static_cast<const char *>(in);
        const int k = int(w->ne[0]), n = int(w->ne[1]);
        const int done = count < 2 ? 0 :
            llmcpu_routed(loc, count, k, 0, n, rows, w->nb[1], src, 1, 0, stride, out, out_stride, 0);
        for (int j = done; j < count; ++j) {
            char * output = static_cast<char *>(out) + loc[j].i1*out_stride;
            ggml_gemv_q4_K_8x8_q8_K(k, reinterpret_cast<float *>(output), n, rows, src+j*stride, 1, n);
        }
    };
    project(gate, local, input, sizeof(input[0]), g, sizeof(g[0]));
    project(up, local, input, sizeof(input[0]), u, sizeof(u[0]));
    for (int j = 0; j < count; ++j) {
        ggml_vec_swiglu_f32(hidden, activated, g[j], u[j]);
        quantize(activated, mid[j], hidden);
    }
    project(down, scatter, mid, sizeof(mid[0]), dst->data, dst->nb[1]);
}
} // namespace

bool can_pipe(const ggml_tensor * x, const ggml_tensor * ids,
              const ggml_tensor * gate, const ggml_tensor * up, const ggml_tensor * down) {
    static const int limit = [] {
        const char * env = std::getenv("LLMCPU_Q4_PIPE");
        const char * stock = std::getenv("LLMCPU_STOCK");
        const int t = env ? std::atoi(env) : 0;
        return t >= 1 && t <= max_tokens && !(stock && !std::strcmp(stock, "1")) &&
               llmcpu_vnni() && ggml_cpu_has_avx2() ? t : 0;
    }();
    return limit && x && x->type == GGML_TYPE_F32 && x->ne[0] == width && x->ne[1] == 1 &&
           x->ne[2] >= 1 && x->ne[2] <= limit && x->ne[3] == 1 && x->nb[0] == sizeof(float) &&
           ids && ids->type == GGML_TYPE_I32 && ids->ne[0] == fan && ids->ne[1] == x->ne[2] &&
           ids->ne[2] == 1 && ids->ne[3] == 1 && packed(gate, width, hidden) &&
           packed(up, width, hidden) && packed(down, hidden, width);
}

void expert_rows(ggml_tensor * dst, int worker, int workers,
                 const ggml_tensor * gate, const ggml_tensor * up, const ggml_tensor * down) {
    const auto * ids = dst->src[1];
    const int tokens = int(ids->ne[1]);
    workers = std::min(workers, fan*tokens);
    if (worker >= workers) return;
    auto index_at = [&](int row) {
        int32_t id;
        const size_t offset = (row/fan)*ids->nb[1] + (row%fan)*ids->nb[0];
        std::memcpy(&id, static_cast<const char *>(ids->data) + offset, sizeof(id));
        GGML_ASSERT(id >= -1 && id < experts);
        return id;
    };
    auto clear = [&](int row) {
        std::memset(static_cast<char *>(dst->data) + row*dst->nb[1], 0, width*sizeof(float));
    };
    if (!worker) {
        static const bool trace = std::getenv("LLMCPU_TRACE") != nullptr;
        if (trace) {
            static std::atomic<unsigned> seen{0};
            const unsigned bit = 1u << tokens;
            if (!(seen.load(std::memory_order_relaxed) & bit) &&
                !(seen.fetch_or(bit,std::memory_order_relaxed) & bit))
                std::fprintf(stderr, "llmcpu Q4_K expert pipeline AVX-VNNI %d\n", tokens);
        }
        int64_t counts[experts]{};
        for (int row = 0; row < fan*tokens; ++row) {
            const int id = index_at(row);
            if (id >= 0) ++counts[id];
        }
        for (const auto * w : {gate,up,down}) llmcpu_hint(w, counts, experts, dst->src[0]);
    }
    if (tokens == 1) {
        for (int row = worker; row < fan; row += workers) {
            const int index = index_at(row);
            if (index < 0) clear(row);
            else run_job<1>(dst, {index, 1, {row}}, gate, up, down);
        }
        return;
    }

    // Every worker derives the same small assignment from the router.
    // A repeated expert gets at most four vectors per job. Assign the
    // heaviest jobs first, accounting for one common weight stream.
    int last[experts]{}, load[fan*max_tokens]{};
    Job jobs[fan*max_tokens];
    int count = 0, largest = 0;
    for (int row = 0; row < fan*tokens; ++row) {
        const int index = index_at(row);
        if (index < 0) {
            if (row%workers == worker) clear(row);
            continue;
        }
        int & pos = last[index];
        if (!pos || jobs[pos-1].count == lanes) {
            jobs[count] = {index,0,{}};
            pos = ++count;
        }
        Job & job = jobs[pos-1];
        job.row[job.count++] = row;
        largest = std::max(largest, job.count);
    }
    for (int size = largest; size > 0; --size) {
        for (int i = 0; i < count; ++i) {
            const Job & job = jobs[i];
            if (job.count != size) continue;
            const int owner = int(std::min_element(load, load+workers) - load);
            load[owner] += 1+size;
            if (owner != worker) continue;
            if (size == 1) run_job<1>(dst, job, gate, up, down);
            else run_job<lanes>(dst, job, gate, up, down);
        }
    }
}

} // namespace llmcpu
