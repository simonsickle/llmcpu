#pragma once
#include "ggml.h"
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <string>
#include <utility>
#include <vector>

extern "C" int llmcpu_pack_upper(int, uint16_t *, const void *);
extern "C" void llmcpu_upper_product(int, float *, const uint16_t *, const float *, int, int);

namespace llmcpu {
// Attached only to plain CPU weights with an unused backend slot. The
// original GGUF mapping remains readable by all other kernels. The bank
// belongs to the model, not the process or a worker thread.
struct UpperMatrix {
    const ggml_tensor * owner;
    const void * original;
    std::unique_ptr<uint16_t[]> words;
};

const uint16_t * upper_words(const ggml_tensor * weight);

class UpperBank {
    std::deque<UpperMatrix> matrices;
public:
    bool add(ggml_tensor * t);
    void prepare(const std::vector<std::pair<std::string, ggml_tensor *>> & tensors);
};
} // namespace llmcpu
