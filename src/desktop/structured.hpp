#pragma once
#include "llama.h"
#include <vector>

struct llama_grammar;
struct llama_sampler;
struct llama_vocab;
struct ggml_tensor;
struct llmcpu_selection;

// These hooks are only for one direct, greedy sequence on the CPU server.
const llama_grammar * llmcpu_grammar_state(const llama_sampler * sampler);
void llmcpu_grammar_watch(const void * owner, const llama_sampler * sampler);
void llmcpu_grammar_clear(const void * owner);
const llmcpu_selection * llmcpu_grammar_plan(const ggml_tensor * output, const llama_vocab * vocab);

// The plan is borrowed by one synchronous target evaluation. A batch
// requires the original sampled anchor followed by exactly these IDs.
void llmcpu_stage_grammar(const void * owner, const llama_sampler * sampler,
                          llama_token anchor, const std::vector<llama_token> & draft);
const llmcpu_selection * llmcpu_grammar_batch(const ggml_tensor * output, const llama_vocab * vocab,
                                             const llama_token * ids, int count);

// Suggest ordinary token IDs for a predictable literal. Only the target
// sampler may advance the real grammar or accept these IDs.
bool llmcpu_schema_ready(const llama_grammar * g, llama_token last);
std::vector<llama_token> llmcpu_literal_draft(const llama_grammar * g, llama_token last, int limit,
                                              const std::vector<llama_token> & recent = {});
