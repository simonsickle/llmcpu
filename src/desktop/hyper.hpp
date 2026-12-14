#pragma once
struct ggml_compute_params;
struct ggml_tensor;

// CPU gate tests and the Qwen4 four-stream mixer. The dispatcher in
// rows.h calls the same implementation with the current process option.
bool llmcpu_sigmoid_ready();
bool llmcpu_sigmoid_values(int count, float * dst, const float * gate);
bool llmcpu_mix_streams(const ggml_compute_params * params, ggml_tensor * dst, int mode);
