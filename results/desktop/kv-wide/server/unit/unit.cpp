#include "ggml-cpu.h"
#include "ggml-cpu-impl.h"
#include "cpu.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
extern "C" bool llmcpu_use_f32();
extern "C" bool llmcpu_kv_chunk(const ggml_compute_params *, ggml_tensor *, int64_t, int64_t,
                                float *, int64_t, bool);
#include "paired_attention.inc"
int main() {
    ggml_cpu_init();
    check_paired_attention();
}
