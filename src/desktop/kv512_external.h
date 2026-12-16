#pragma once
#include <stddef.h>
#include <stdint.h>

// Shared with the AVX2 value kernels and the independent x64 COFF object.
// Keep the layout fixed across translation units and compiler families.
struct llmcpu_kv_step {
    const char * value;
    float add[3], scale[3];
    uint32_t changed;
};
static_assert(sizeof(llmcpu_kv_step)==40 && offsetof(llmcpu_kv_step,add)==8 &&
              offsetof(llmcpu_kv_step,scale)==20 && offsetof(llmcpu_kv_step,changed)==32);

#if defined(LLMCPU_KV512_MS_ABI) && !defined(_WIN32)
#define LLMCPU_KV512_ABI __attribute__((ms_abi))
#else
#define LLMCPU_KV512_ABI
#endif

extern "C" {
LLMCPU_KV512_ABI void llmcpu_kv512_scores(int, float *, const char *, const float *, size_t);
LLMCPU_KV512_ABI void llmcpu_kv512_scores_hint(int, float *, const char *, const float *, size_t);
LLMCPU_KV512_ABI void llmcpu_kv512_values(int, float *, const void *);
LLMCPU_KV512_ABI void llmcpu_kv512_values_hint(int, float *, const void *);
}
