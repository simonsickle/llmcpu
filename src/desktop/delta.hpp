#pragma once
#include "rows.h"

// Same graph, switchable implementation for bitwise tests.
bool llmcpu_delta_run(const ggml_compute_params *, ggml_tensor *, bool pipeline);
