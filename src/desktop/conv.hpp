#pragma once

struct ggml_context;
struct ggml_tensor;

bool llmcpu_conv_enabled(const ggml_tensor * weight);
ggml_tensor * llmcpu_conv4(ggml_context * ctx, ggml_tensor * cur, ggml_tensor * history,
                          ggml_tensor * weight, ggml_tensor * dynamic);
