// Check the actual mask classifier, including padding and protected boundaries.
// Compare the original all-zero add with the row-wise form in desktop-ops.cpp.
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-cpu-impl.h"
#include "common.h"
#include "vec.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <sys/mman.h>
#include <unistd.h>

extern "C" {
bool llmcpu_avx512();
bool llmcpu_use_f32();
}
#include "fa512.inc"

using Kind = fa512::mask_kind;

static void require(bool condition, const char * reason) {
    if (!condition) {
        std::fprintf(stderr, "Mask probe failed at %s\n", reason);
        std::exit(1);
    }
}

static void patterns() {
    alignas(64) uint16_t input[64];
    std::fill_n(input, 64, uint16_t(0));
    auto classify = [&] { return fa512::classify(reinterpret_cast<const char *>(input), 128, 1); };
    require(classify() == Kind::visible, "initial trace");
    const auto old = _mm_getcsr();
    _mm_setcsr(old & ~0x3fu);
    int checked = 0;
    for (unsigned base : {0u, 0xfc00u}) {
        std::fill_n(input, 64, uint16_t(base));
        for (int lane = 0; lane < 64; ++lane) {
            for (unsigned bits = 0; bits < 65536; ++bits) {
                input[lane] = uint16_t(bits);
                const Kind wanted = bits != base ? Kind::mixed : base ? Kind::hidden : Kind::visible;
                require(classify() == wanted, "all encodings");
                ++checked;
            }
            input[lane] = uint16_t(base);
        }
    }
    const auto after = _mm_getcsr();
    _mm_setcsr(old);
    require(after == (old & ~0x3fu), "classification changed MXCSR");
    std::printf("PASS %d half encodings across lanes and backgrounds, unchanged MXCSR\n", checked);
}

static void layouts() {
    const long page_size = sysconf(_SC_PAGESIZE);
    require(page_size > 0, "page size");
    const size_t page = size_t(page_size);
    int checked = 0;
    for (size_t stride : {128u, 130u, 258u, 8192u}) {
        const size_t span = ((63*stride + 128 + page-1)/page)*page;
        void * mapping = mmap(nullptr, span + 2*page, PROT_NONE, MAP_PRIVATE|MAP_ANONYMOUS, -1, 0);
        require(mapping != MAP_FAILED, "guard mapping");
        char * data = static_cast<char *>(mapping) + page;
        require(mprotect(data, span, PROT_READ|PROT_WRITE) == 0, "writable mask");
        for (int end = 0; end < 2; ++end) {
            for (int n = 1; n <= 64; ++n) {
                char * start = end ? data + span - (n-1)*stride - 128 : data;
                for (uint16_t seed : {0u, 0xfc00u}) {
                    // Leave NaN bits in padding. The two placements put
                    // either the first or last valid byte at the page edge.
                    std::memset(data, 0xff, span);
                    for (int i = 0; i < n; ++i) {
                        for (int j = 0; j < 64; ++j) {
                            std::memcpy(start + i*stride + 2*j, &seed, 2);
                        }
                    }
                    const auto wanted = seed ? Kind::hidden : Kind::visible;
                    require(fa512::classify(start, stride, n) == wanted, "guarded uniform tile");
                    ++checked;
                    for (int i = 0; i < n; ++i) {
                        const uint16_t change = uint16_t(seed ^ (1u << (i % 16)));
                        char * field = start + i*stride + 2*((13*i+n) % 64);
                        std::memcpy(field, &change, 2);
                        require(fa512::classify(start, stride, n) == Kind::mixed, "one changed row");
                        std::memcpy(field, &seed, 2);
                        ++checked;
                    }
                }
            }
        }
        require(munmap(mapping, span + 2*page) == 0, "guard release");
    }
    std::printf("PASS %d guarded tiles at four strides and 1 to 64 rows\n", checked);
}

__attribute__((noinline))
static void add_full(float * x, const float * mask, int rows) {
    ggml_vec_add_f32(rows*64, x, x, mask);
}

__attribute__((noinline))
static void add_rows(float * x, int rows) {
    alignas(64) static constexpr float zero[64] = {};
    for (int i = 0; i < rows; ++i) {
        float * row = x + i*64;
        ggml_vec_add_f32(64, row, row, zero);
    }
}

static void addition() {
    constexpr uint32_t bits[] = {
        0x80000000, 0, 0x00000001, 0x80000001, 0x7f800000, 0xff800000,
        0x7fa00001, 0xffa00001, 0x7fc00002, 0xffc00002, 0x3f800000, 0xbf800000
    };
    alignas(64) float a[4096], b[4096], mask[4096];
    const ggml_fp16_t positive = ggml_fp32_to_fp16(0.f);
    std::fill_n(mask, 4096, GGML_CPU_FP16_TO_FP32(positive));
    const unsigned saved = _mm_getcsr();
    int checked = 0;
    for (unsigned rounding : {_MM_ROUND_NEAREST, _MM_ROUND_DOWN, _MM_ROUND_UP, _MM_ROUND_TOWARD_ZERO}) {
        for (unsigned flush : {0u, 0x8040u}) {
            const unsigned clean = (saved & ~(0x8040u | 0x3fu | _MM_ROUND_MASK)) | rounding | flush;
            for (int n = 1; n <= 64; ++n) {
                for (int i = 0; i < 4096; ++i)
                    std::memcpy(a+i, bits+(i % 12), 4);
                std::memcpy(b, a, sizeof a);
                _mm_setcsr(clean);
                add_full(a, mask, n);
                const unsigned status = _mm_getcsr();
                _mm_setcsr(clean);
                add_rows(b, n);
                const unsigned after = _mm_getcsr();
                _mm_setcsr(saved);
                require(status == after, "addition MXCSR");
                require(!std::memcmp(a,b,sizeof a), "addition result");
                uint32_t sign;
                std::memcpy(&sign,b,4);
                require(sign == (rounding == _MM_ROUND_DOWN ? 0x80000000u : 0u), "negative zero");
                checked += n*64;
            }
        }
    }
    std::printf("PASS %d FP32 additions at four rounding modes, both denormal settings\n", checked);
}

int main() {
    ggml_cpu_init();
    require(llmcpu_avx512() && llmcpu_use_f32() && fa512::masking(), "hardware and controls");
    patterns();
    layouts();
    addition();
}
