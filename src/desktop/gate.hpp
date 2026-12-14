#pragma once

// Build a process-local index only on explicit request. The caller must
// use separate buffers, with n a positive multiple of 8 and at most 128.
bool llmcpu_gate_ready();
void llmcpu_gate_values(int n, float * output, const float * input);
