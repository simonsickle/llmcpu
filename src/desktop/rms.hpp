#pragma once
struct ggml_compute_params;
struct ggml_tensor;

bool llmcpu_rms_mean(const float * x, int width, float & mean);
void llmcpu_rms_vector(int width, float * y, const float * x, const float * w,
                       float eps, bool parallel_sum);
bool llmcpu_rms(const ggml_compute_params * params, const ggml_tensor * src,
                const ggml_tensor * weight, ggml_tensor * dst, float eps);
bool llmcpu_rms_rows(const ggml_compute_params * params, const ggml_tensor * src,
                     const ggml_tensor * weight, ggml_tensor * dst, float eps, bool parallel_sum);
