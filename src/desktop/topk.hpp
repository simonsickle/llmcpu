#pragma once
#include "ggml.h"

bool llmcpu_top_unique(const float *, int, int, int32_t *);
bool llmcpu_top_backend(const float *, int64_t, int, int32_t *);
ggml_tensor * llmcpu_expert_ids(ggml_context *, ggml_tensor *, int);
