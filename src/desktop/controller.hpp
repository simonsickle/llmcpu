#pragma once

struct ggml_context;
struct ggml_tensor;

bool llmcpu_rms_pair_enabled(const ggml_tensor * down);
ggml_tensor * llmcpu_rms_pair(ggml_context * ctx, ggml_tensor * cur, ggml_tensor * message);
int llmcpu_controller_mode(const ggml_tensor * gain, const ggml_tensor * forget);
ggml_tensor * llmcpu_controller(ggml_context * ctx, ggml_tensor * cur, ggml_tensor * message,
                               ggml_tensor * gain, ggml_tensor * forget, int mode, bool indexed=false);
bool llmcpu_gate_enabled();
