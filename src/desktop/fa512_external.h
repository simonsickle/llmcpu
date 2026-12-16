#pragma once
#include <stddef.h>
#include <stdint.h>

// The COFF functions use only scalar arguments. No object by value or vector
// crosses the boundary. The same result codes are used by both compilers.
enum class llmcpu_fa512_mask_kind : int { mixed=0, hidden=1, visible=2 };

#if defined(LLMCPU_FA512_MS_ABI) && !defined(_WIN32)
#define LLMCPU_FA512_ABI __attribute__((ms_abi))
#else
#define LLMCPU_FA512_ABI
#endif

// Plain data supplied by the baseline caller. Keep both the permutation
// and the polynomial out of the Windows leaf's constant pool.
struct llmcpu_fa512_exp_data {
    int32_t order[16];
    float shift, log2e, ln2_lo, ln2_hi, p5, p4, p3, p2, p1;
    int32_t one;
    float bound;
    int32_t magnitude;
    uint32_t even_mask;
};
static_assert(offsetof(llmcpu_fa512_exp_data,shift)==64 && sizeof(llmcpu_fa512_exp_data)==116);

// See fa512_softmax.inc for the original b13171 algorithm and MIT license.
alignas(64) inline constexpr llmcpu_fa512_exp_data llmcpu_fa512_terms={
    {0,4,8,12,2,6,10,14,0,0,0,0,0,0,0,0},
    0x1.8p23f,0x1.715476p+0f,0x1.7f7d1cp-20f,0x1.62e4p-1f,
    0x1.0e4020p-7f,0x1.573e2ep-5f,0x1.555e66p-3f,0x1.fffdb6p-2f,0x1.ffffecp-1f,
    0x3f800000,86.f,0x7fffffff,0x5555,
};

extern "C" {
// Products accumulate into the existing FP32 tile. 1 <= rows <= 64.
LLMCPU_FA512_ABI void llmcpu_fa512_scores(float * dst, const float * q, const float * k, int rows);
LLMCPU_FA512_ABI void llmcpu_fa512_values(float * dst, const float * scores, const float * v, int rows);
// Both strides are in bytes. A key panel is exactly 64 rows of 128 halves.
LLMCPU_FA512_ABI void llmcpu_fa512_pack(float * dst, const char * src, size_t stride);
// The caller supplies the bit pattern for two consecutive hidden half keys.
LLMCPU_FA512_ABI int llmcpu_fa512_classify(const char * src, size_t stride, int rows, int hidden_pair);
// 1..64 rows of 64 scores. Bit i marks a written maximum. Other
// rows stay untouched. Pass the signless FP32 mask 0x7fffffff.
LLMCPU_FA512_ABI uint64_t llmcpu_fa512_maxima(float * dst, const float * src, int rows, int magnitude);
// Pass the raw FP32 maximum and &llmcpu_fa512_terms. Returns 1 after
// writing 64 exponentials and the FP64 sum, or 0 with no stores.
LLMCPU_FA512_ABI int llmcpu_fa512_softmax(float * row, uint32_t maximum_bits, double * sum,
                                        const llmcpu_fa512_exp_data * terms);
}
