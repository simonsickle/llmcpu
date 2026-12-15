#pragma once
#include "llama.h"
#include "hash/hash.h"
#include <cstdio>
#include <stdexcept>
#include "slots.hpp"

namespace llmcpu_slots {
// Test-only. Compare pre-sampling FP32 rows without retaining their values.
template<class Batch>
void view(const Batch & batch, int off, policy mode) {
    const auto & first=batch.tokens[off];
    int outputs=0, prompts=0;
    const int n=batch.view.size();
    for (int i=off; i<off+n; ++i) {
        outputs+=batch.tokens[i].output;
        prompts+=batch.tokens[i].is_prompt;
    }
    std::fprintf(stderr,"llmcpu slots view %d %d %d %d %d %d %d\n",
            int(mode),n,first.id_slot,int(first.pos[0]),int(first.is_prompt),outputs,prompts);
}
template<class Batch>
void scores(llama_context * ctx, const Batch & batch, int off) {
    const int width=llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    for (int i=0; i<batch.view.size(); ++i) {
        const auto & row=batch.tokens[off+i];
        if (!row.output) continue;
        const float * values=llama_get_logits_ith(ctx,i);
        if (!values || width<=0) throw std::runtime_error("Missing slot logits");
        const auto digest=hash_sha256_hex(values,size_t(width)*sizeof(float));
        std::fprintf(stderr,"llmcpu slots scores %d %d %d %d %s\n",
                row.id_slot,int(row.pos[0]),int(row.is_prompt),width,digest.c_str());
    }
}
} // namespace llmcpu_slots
