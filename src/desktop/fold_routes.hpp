#pragma once
#include "rows.h"
#include "cpu.hpp"
#include <algorithm>
#include <cstdint>
#include <new>

extern "C" void llmcpu_fold_scatter16(int, const llmcpu_row *, const float *, size_t, int);

namespace llmcpu {
static_assert(sizeof(llmcpu_row)==16 && offsetof(llmcpu_row,output)==8);
// Consecutive complete 64-row GGML groups stay on their original worker.
// One activation transpose can serve several groups without crossing a
// worker boundary. A short last group still uses whole eight-row tiles.
template<int Bytes, class Panel>
static bool folded_routes(int blocks, const char * weights, size_t stride, int64_t rows,
                          const llmcpu_row * vectors, int count, void * workspace, size_t capacity,
                          const float * (*accumulate)(Panel &, int, int, int, const char *, const char * const *),
                          decltype(llmcpu_fold_scatter16) * narrow_scatter = nullptr) {
    constexpr int limit = 128;
    auto scatter = narrow_scatter;
#ifndef LLMCPU_TEST_AVX2_ONLY
    if (llmcpu_avx512()) scatter = llmcpu_fold_scatter16;
#endif
    if (!scatter || !workspace || capacity<sizeof(Panel) || uintptr_t(workspace)%alignof(Panel) ||
        !weights || !vectors || rows<8 || rows>1048576 || rows%8 || count<8 || count>256 ||
        blocks<1 || blocks>4096 || stride!=size_t(blocks)*Bytes) return false;
    const int groups = (count+15)/16;
    const char * src[256];
    for (int j=0; j<count; ++j) src[j] = vectors[j].input;
    std::fill(src+count,src+groups*16,src[count-1]);
    auto * panel = ::new (workspace) Panel;
    for (int first=0; first<rows; first+=limit) {
        const int m = std::min(limit,int(rows)-first);
        const auto * acc = accumulate(*panel,blocks,m,groups,weights+size_t(first)*stride,src);
        for (int j=0; j<count; j+=16) {
            const float * tile = acc+j*m;
            const int live = std::min(count-j,16);
            const int full = m/16*16;
            if (full) scatter(full,vectors+j,tile,size_t(first)*sizeof(float),live);
            for (int t=0; t<live; ++t)
                for (int i=full; i<m; ++i) vectors[j+t].output[first+i] = tile[i*16+t];
        }
    }
    return true;
}
} // namespace llmcpu
