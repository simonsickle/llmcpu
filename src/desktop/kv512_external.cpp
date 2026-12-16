// Standalone x64 kernels. No ggml, Windows SDK or C++ standard library.
// The ordinary CPU translation unit performs all feature and shape checks.
#ifndef LLMCPU_TEST_AVX2_ONLY
#include <immintrin.h>
#include "kv512_external.h"

namespace {
using kv_step=llmcpu_kv_step;
constexpr int width=128;
#define LLMCPU_ATTN_ENTRY inline __attribute__((always_inline))
#include "kv512_math.inc"
#undef LLMCPU_ATTN_ENTRY
}

extern "C" {
LLMCPU_KV512_ABI LLMCPU_ATTN_TARGET
void llmcpu_kv512_scores(int n, float * out, const char * k, const float * q, size_t stride) {
    scores<false>(n,out,k,q,stride);
}
LLMCPU_KV512_ABI LLMCPU_ATTN_TARGET
void llmcpu_kv512_scores_hint(int n, float * out, const char * k, const float * q, size_t stride) {
    scores<true>(n,out,k,q,stride);
}
LLMCPU_KV512_ABI LLMCPU_ATTN_TARGET
void llmcpu_kv512_values(int n, float * out, const void * steps) {
    values<false>(n,out,static_cast<const kv_step *>(steps));
}
LLMCPU_KV512_ABI LLMCPU_ATTN_TARGET
void llmcpu_kv512_values_hint(int n, float * out, const void * steps) {
    values<true>(n,out,static_cast<const kv_step *>(steps));
}
}
#undef LLMCPU_ATTN_TARGET
#endif
