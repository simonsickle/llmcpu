#pragma once
#include "mxrows_512.hpp"
#include <cstddef>
#include <cstdint>

extern "C" {
uint32_t llmcpu_mxt_x8(int pairs, void * panel, const llmcpu_row * inputs);
void llmcpu_mxt_w3(int pairs, void * packet, const char * weights, size_t stride);
void llmcpu_mxt_dot(int pairs, float * outputs, const void * packet, const void * panels);
}

namespace triple {
// Two activations per lane pair, corresponding to the two independent
// chains of the original row dot. One packet is reused for both panels.
constexpr size_t capacity = 256 * 576;
constexpr size_t panel_pair = 1088, weight_pair = 216;
constexpr size_t bytes(int blocks, int) {
    return size_t(blocks / 2) * (2 * panel_pair + weight_pair);
}
static_assert(bytes(120,16) <= capacity && bytes(124,16) > capacity);

inline bool allowed(int blocks, size_t stride, int64_t rows, int count) {
    return count == 16 && blocks >= 2 && blocks <= 120 && blocks % 2 == 0 &&
           rows >= 16 && rows % 4 == 0 && stride >= size_t(blocks)*17 &&
           size_t(rows) <= SIZE_MAX / stride &&
           llmcpu_use_pairs(GGML_TYPE_MXFP4,32*blocks,stride,rows,count);
}

// Apply only to a full group of sixteen positions of the same expert.
// Reject unsupported inputs before touching any destination. A declined
// group can use the ordinary pair of eight-input calls.
inline bool product(int blocks, const char *weights, size_t stride, int64_t rows,
                    const llmcpu_row *vectors, int count, void *scratch, size_t space) {
    if (!allowed(blocks,stride,rows,count) || !weights || !vectors || !scratch ||
        space < bytes(blocks,count) || !llmcpu_avx512()) return false;
    for (int i=0; i<count; ++i)
        if (!vectors[i].input || !vectors[i].output) return false;

    const int pairs = blocks/2;
    auto *x = static_cast<unsigned char *>(scratch);
    auto *w = x + 2*panel_pair*pairs;
    if (llmcpu_mxt_x8(pairs,x,vectors) ||
        llmcpu_mxt_x8(pairs,x+panel_pair*pairs,vectors+8)) return false;
    for (int64_t i=0; i<rows; i+=3) {
        // The final tile may recompute up to two rows in this strip.
        // Only new rows are stored. No padding or adjacent strip is read.
        const int64_t start = std::min(i, rows-3);
        alignas(64) float values[3][16];
        llmcpu_mxt_w3(pairs,w,weights+size_t(start)*stride,stride);
        llmcpu_mxt_dot(pairs,values[0],w,x);
        for (int r=int(i-start); r<3; ++r)
            for (int j=0; j<16; ++j)
                vectors[j].output[start+r] = values[r][j];
    }
    return true;
}
} // namespace triple
