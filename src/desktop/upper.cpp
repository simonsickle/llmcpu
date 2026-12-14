#include "upper.hpp"
#include "rows.h"
#include "ggml-cpu-impl.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>

extern "C" bool llmcpu_use_f32();

static bool plain_cpu(ggml_backend_buffer_t buffer) {
    // ggml_backend_cpu_buffer_from_ptr uses a separate private buffer
    // type for the original GGUF mapping. Neither uses tensor traits.
    return buffer && (ggml_backend_buffer_get_type(buffer) == ggml_backend_cpu_buffer_type() ||
                      (ggml_backend_buffer_is_host(buffer) &&
                       std::strcmp(ggml_backend_buffer_name(buffer), "CPU_Mapped") == 0));
}

namespace llmcpu {
bool UpperBank::add(ggml_tensor * t) {
    if (!t || t->type != GGML_TYPE_F32 || !t->buffer || !t->data || t->extra || t->view_src ||
        t->op != GGML_OP_NONE || !plain_cpu(t->buffer) ||
        !ggml_is_contiguous(t) || t->ne[2] != 1 || t->ne[3] != 1 ||
        t->ne[0] < 32 || t->ne[0] % 32 || t->ne[0] > INT32_MAX/4 ||
        t->ne[1] < 16 || t->ne[1] % 2 || t->ne[1] > INT32_MAX) return false;
    const int64_t n = ggml_nelements(t);
    if (n > (64 << 20)) return false;
    std::unique_ptr<uint16_t[]> words(new uint16_t[n]);
    if (!llmcpu_pack_upper(int(n/16), words.get(), t->data)) return false;
    // deque elements have stable addresses when another matrix is appended.
    matrices.push_back({t, t->data, std::move(words)});
    t->extra = &matrices.back();
    return true;
}

void UpperBank::prepare(const std::vector<std::pair<std::string, ggml_tensor *>> & tensors) {
    const char * setting = std::getenv("LLMCPU_UPPER");
    const char * ctrl = std::getenv("LLMCPU_CTRL");
    const bool compact = ctrl && std::atoi(ctrl) == 3;
    const int mask = setting ? std::atoi(setting) : 0;
    if ((!(mask & 3) && !compact) || !llmcpu_use_f32() || std::getenv("LLMCPU_PACK_CREATE")) return;
    int64_t bytes = 0;
    int tested = 0, packed = 0, narrow = 0;
    for (const auto & item : tensors) {
        auto * t = item.second;
        // Limit this experiment to immutable, two-dimensional projections.
        if (!t || t->type != GGML_TYPE_F32) continue;
        const bool short_ctrl = compact && t->ne[0] == 64 && item.first.find("_ctrl_") != std::string::npos;
        if ((!short_ctrl && !(mask & (t->ne[0] == 64 ? 2 : 1))) ||
            (item.first.find(".ffn_gate_inp.weight") == std::string::npos &&
             item.first.find("_ctrl_") == std::string::npos)) continue;
        const int64_t size = ggml_nbytes(t);
        if (size <= 0 || size > (512 << 20)-bytes) continue;
        ++tested;
        try {
            if (!add(t)) continue;
        } catch (const std::bad_alloc &) {
            break; // all original tensors remain intact
        }
        bytes += size;
        ++packed;
        narrow += short_ctrl;
    }
    if (std::getenv("LLMCPU_TRACE") && (mask & 3))
        std::fprintf(stderr, "llmcpu reversible FP32 %d/%d matrices, %lld -> %lld bytes\n",
                     packed, tested, (long long)bytes, (long long)(bytes/2));
    if (std::getenv("LLMCPU_TRACE") && compact)
        std::fprintf(stderr, "llmcpu compact controller %d matrices\n", narrow);
}

// This private CPU build leaves extra null on normal CPU tensors. Its
// repack backend has its own extra field and is never inspected here.
const uint16_t * upper_words(const ggml_tensor * w) {
    if (!w->extra || !plain_cpu(w->buffer)) return nullptr;
    const auto * matrix = static_cast<const UpperMatrix *>(w->extra);
    return matrix->owner == w && matrix->original == w->data ? matrix->words.get() : nullptr;
}
} // namespace llmcpu

extern "C" bool llmcpu_upper_decode(const ggml_compute_params * p, const ggml_tensor * w,
                                     const float * x, float * dst) {
    if (w->ne[1] < p->nth*2) return false;
    const auto * words = llmcpu::upper_words(w);
    if (!words) return false;
    const int width = int(w->ne[0]);
    const auto first = w->ne[1]/2*p->ith/p->nth;
    const auto end = w->ne[1]/2*(p->ith+1)/p->nth;
    llmcpu_upper_product(2*width, dst+2*first, words+2*first*width, x, 2*width, int(end-first));
    static const bool traced = [] {
        if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr, "llmcpu reversible FP32 decode\n");
        return true;
    }();
    (void) traced;
    return true;
}
