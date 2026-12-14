#pragma once

struct ggml_context;
struct ggml_tensor;

bool llmcpu_depth_enabled(const ggml_tensor * query);
bool llmcpu_depth_planes();
ggml_tensor * llmcpu_depth_mix(ggml_context * ctx, ggml_tensor * const * states,
                              int depth, ggml_tensor * query, float scale, bool planes=false);
ggml_tensor * llmcpu_depth_column(ggml_context * ctx, ggml_tensor * mix, int column);
