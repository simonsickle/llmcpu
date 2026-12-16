// Freestanding x64 functions. CPU, type and shape checks and all logging
// stay in the generated baseline operator.
#ifndef LLMCPU_TEST_AVX2_ONLY
#include <immintrin.h>
#include "fa512_external.h"

namespace {
using mask_kind=llmcpu_fa512_mask_kind;
inline void trace() {}
inline void trace_pack() {}
inline void trace_mask() {}
#define LLMCPU_FA_ENTRY inline __attribute__((always_inline))
#include "fa512_math.inc"
#undef LLMCPU_FA_ENTRY
}

extern "C" {
LLMCPU_FA512_ABI LLMCPU_FA_TARGET
void llmcpu_fa512_scores(float * dst, const float * q, const float * k, int rows) {
    gemm<128,64>(dst,q,k,rows);
}
LLMCPU_FA512_ABI LLMCPU_FA_TARGET
void llmcpu_fa512_values(float * dst, const float * scores, const float * v, int rows) {
    gemm<64,128>(dst,scores,v,rows);
}
LLMCPU_FA512_ABI LLMCPU_FA_TARGET
void llmcpu_fa512_pack(float * dst, const char * src, size_t stride) {
    pack(dst,src,stride);
}
LLMCPU_FA512_ABI LLMCPU_FA_TARGET
int llmcpu_fa512_classify(const char * src, size_t stride, int rows, int hidden_pair) {
    // A scalar parameter keeps the hidden-mask bits out of a constant pool.
    return static_cast<int>(classify(src,stride,rows,hidden_pair));
}
}
#define LLMCPU_FA_SOFTMAX_EXPORT 1
#include "fa512_softmax.inc"
#undef LLMCPU_FA_SOFTMAX_EXPORT
#undef LLMCPU_FA_TARGET

#define LLMCPU_FA_MAX_EXPORT 1
#include "fa512_max.inc"
#undef LLMCPU_FA_MAX_EXPORT
#endif
