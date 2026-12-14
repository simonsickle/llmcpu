#pragma once
struct ggml_tensor;
struct ggml_context;
struct llama_vocab;

ggml_tensor * llmcpu_screen(ggml_context *, ggml_tensor *, const llama_vocab &, float);
