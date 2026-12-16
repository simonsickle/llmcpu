#pragma once
#include <stddef.h>

// The COFF functions use only scalar arguments. No C++ object or vector
// crosses the boundary. The same result codes are used by both compilers.
enum class llmcpu_fa512_mask_kind : int { mixed=0, hidden=1, visible=2 };

#if defined(LLMCPU_FA512_MS_ABI) && !defined(_WIN32)
#define LLMCPU_FA512_ABI __attribute__((ms_abi))
#else
#define LLMCPU_FA512_ABI
#endif

extern "C" {
// Products accumulate into the existing FP32 tile. 1 <= rows <= 64.
LLMCPU_FA512_ABI void llmcpu_fa512_scores(float * dst, const float * q, const float * k, int rows);
LLMCPU_FA512_ABI void llmcpu_fa512_values(float * dst, const float * scores, const float * v, int rows);
// Both strides are in bytes. A key panel is exactly 64 rows of 128 halves.
LLMCPU_FA512_ABI void llmcpu_fa512_pack(float * dst, const char * src, size_t stride);
// The caller supplies the bit pattern for two consecutive hidden half keys.
LLMCPU_FA512_ABI int llmcpu_fa512_classify(const char * src, size_t stride, int rows, int hidden_pair);
}
