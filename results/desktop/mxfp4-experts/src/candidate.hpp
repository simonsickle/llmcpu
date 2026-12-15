#pragma once
#include <cstddef>
#include "repack.h"
#include "ggml-cpu.h"
#include "mxrows_512.hpp"
#include <cstdint>
#include <climits>
#include <cstring>

extern "C" void oss47_mapped8(int, float *, const void *, const void *, int);
extern "C" void llmcpu_pack_mxfp4(int, void *, const void *, size_t, int);
static_assert(sizeof(block_mxfp4)==17 && offsetof(block_mxfp4, qs)==1);
static_assert(sizeof(block_mxfp4x8)==136 && offsetof(block_mxfp4x8, qs)==8);
static_assert(sizeof(block_q8_0)==34 && offsetof(block_q8_0, qs)==2);

namespace oss47 {
enum class Path { invalid, reference, mixed, vector };

inline bool enabled() {
    static const bool on = [] {
        const auto *stock = std::getenv("LLMCPU_STOCK");
        return llmcpu_avx512() && !(stock && std::strcmp(stock,"1")==0)
            && !std::getenv("LLMCPU_NO_MXFP4") && !std::getenv("LLMCPU_NO_PAIRS");
    }();
    return on;
}

// Inverse of the 8x8 interleave. This fallback uses the original mapped
// AVX2 row dot for odd block counts, partial tiles and signed edge cases.
inline void restore(int blocks, const unsigned char *w, int row, block_mxfp4 *raw) {
    const int r = row & 7;
    w += size_t(row/8)*blocks*136;
    for (int b = 0; b < blocks; ++b, w += 136) {
        raw[b].e = w[r];
        std::memcpy(raw[b].qs,   w+8+r*8, 8);
        std::memcpy(raw[b].qs+8, w+72+r*8, 8);
    }
}

// Caller guarantees disjoint input and output and MXFP4x8 storage,
// including a complete padded final x8 tile for non-multiple row counts.
// Invalid spans return before any output store.
inline Path product(int width, int rows, const void *packed, size_t packed_bytes,
                    const void *q8, size_t q8_bytes, float *out, size_t out_count) {
    if (width <= 0 || width%32 || width > 8192 || rows <= 0 || rows > INT_MAX-7 ||
        !packed || !q8 || !out || out_count < size_t(rows) ||
        uintptr_t(q8)%alignof(block_q8_0) || uintptr_t(out)%alignof(float)) return Path::invalid;
    const int blocks = width/32;
    if (size_t((rows+7)/8)*136*blocks > packed_bytes || size_t(blocks)*34 > q8_bytes)
        return Path::invalid;

    // Single-input llmcpu_mxprepare512 emits 192 bytes per *pair*.
    // Integration should reuse dispatch.cpp's row_panel instead of this private scratch.
    alignas(64) static thread_local unsigned char panel[128*192];
    const llmcpu_row row{static_cast<const char *>(q8),out};
    int first = 0;
    if (enabled() && blocks%2==0 && rows>=8) {
        bool finite = true;
        for (int b=0; b<blocks; ++b) {
            uint16_t d;
            std::memcpy(&d, row.input+34*b,2);
            if ((d&0x7c00u)==0x7c00u) { finite=false; break; }
        }
        if (finite && !llmcpu_mxprepare512(blocks/2,panel,&row,1)) {
            oss47_mapped8(blocks/2,out,packed,panel,rows/8);
            first = rows & ~7;
            if (first == rows) return Path::vector;
        }
    }
    const auto dot = ggml_get_type_traits_cpu(GGML_TYPE_MXFP4)->vec_dot;
    alignas(64) block_mxfp4 raw[256];
    for (int i=first; i<rows; ++i) {
        restore(blocks,static_cast<const unsigned char *>(packed),i,raw);
        dot(width,out+i,0,raw,0,q8,0,1);
    }
    return first ? Path::mixed : Path::reference;
}
} // namespace oss47
