// Directly compare the transpose with b13171's initialized half lookup table.
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-cpu-impl.h"
#include "common.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>

extern "C" {
bool llmcpu_avx512();
bool llmcpu_use_f32();
}
#include "fa512.inc"

int main() {
    ggml_cpu_init();
    if (!llmcpu_avx512() || !llmcpu_use_f32() || !fa512::packing()) return 2;

    constexpr int count = 64*128;
    struct Layout { int pitch, shift, offset; };
    // Source pitch and shift in halves, destination offset in floats.
    constexpr Layout layouts[] = {{128, 0, 0}, {137, 3, 1}, {1024, 64, 3}, {1029, 15, 7}};
    alignas(64) ggml_fp16_t storage[64*1029+128], initial[64*1029+128];
    alignas(64) float output[count+64], expected[count+64];
    for (auto layout : layouts) {
        const int pitch = layout.pitch;
        auto * src = storage + 32 + layout.shift;
        auto * dst = output + 16 + layout.offset;
        auto * ref = expected + 16 + layout.offset;
        for (int block = 0; block < 8; ++block) {
            std::memset(storage, 0xab, sizeof storage);
            std::memset(output, 0xcd, sizeof output);
            std::memset(expected, 0xcd, sizeof expected);
            for (int t = 0; t < 64; ++t) for (int k = 0; k < 128; ++k) {
                // An odd multiplier permutes all 16-bit inputs across eight tiles.
                const uint16_t bits = uint16_t(0x9e37u*(block*count+t*128+k)+pitch);
                auto & half = src[t*pitch+k];
                std::memcpy(&half, &bits, sizeof half);
                ref[k*64+t] = GGML_CPU_FP16_TO_FP32(half);
            }
            std::memcpy(initial, storage, sizeof storage);
            const unsigned saved = _mm_getcsr();
            _mm_setcsr(saved & ~0x3fu);
            fa512::pack(dst, reinterpret_cast<const char *>(src), 2*pitch);
            const unsigned status = _mm_getcsr();
            _mm_setcsr(saved);

            if (status != (saved & ~0x3fu)) {
                std::fprintf(stderr, "MXCSR changed at pitch %d block %d (%x)\n", pitch, block, status);
                return 1;
            }
            if (std::memcmp(storage, initial, sizeof storage)) {
                std::fprintf(stderr, "Source changed at pitch %d block %d\n", pitch, block);
                return 1;
            }
            if (std::memcmp(output, expected, sizeof output)) {
                for (int i = 0; i < count+64; ++i) {
                    if (std::memcmp(output+i, expected+i, sizeof(float))) {
                        std::fprintf(stderr, "FP32 mismatch at pitch %d block %d offset %d\n",
                                     pitch, block, i-16-layout.offset);
                        break;
                    }
                }
                return 1;
            }
        }
        std::printf("PASS %d byte stride, 65536 patterns, unchanged guards and MXCSR\n", 2*pitch);
    }
    return 0;
}
