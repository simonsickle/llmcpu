#pragma once
#include "mxrows_512.hpp"
#include <cstdint>

extern "C" int mxscale65_try(int pairs, float * out, const void * w, const void * panel, size_t pitch);
extern "C" decltype(llmcpu_mxprepare512) __real_llmcpu_mxprepare512;
extern "C" decltype(llmcpu_mxrows_1) __real_llmcpu_mxrows_1;

namespace mxscale65 {
constexpr int pairs = 45, blocks = 2*pairs, row = 17*blocks;
constexpr int panel_bytes = pairs*192;
enum Arm : unsigned { current, candidate, trace_current, trace_candidate };
struct Counts {
    uint64_t prepares, ready, rejected, tiles, hits, replays, ordinary;
};
// Change arm only when every previous invocation has completed. Each call
// resets the trace and requires another prepare before use on every worker.
void select(Arm arm);
bool enabled();
Counts counts();
}
