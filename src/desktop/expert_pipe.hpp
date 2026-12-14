#pragma once
#include "ggml.h"

namespace llmcpu {

bool can_pipe(const ggml_tensor * x, const ggml_tensor * ids,
              const ggml_tensor * gate, const ggml_tensor * up, const ggml_tensor * down);
void expert_rows(ggml_tensor * dst, int worker, int workers,
                 const ggml_tensor * gate, const ggml_tensor * up, const ggml_tensor * down);

// The layer is owned by the model and outlives its graphs. These three
// read-only CPU_REPACK buffers support MUL_MAT_ID but cannot be scheduled
// as the activations of a custom op. Keep only the live inputs in src[].
template<class Layer>
ggml_tensor * expert_pipe(ggml_context * ctx, ggml_tensor * x, ggml_tensor * ids, const Layer & layer) {
    if (!can_pipe(x, ids, layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps)) return nullptr;
    ggml_tensor * args[] = {x, ids};
    return ggml_custom_4d(ctx, GGML_TYPE_F32, x->ne[0], ids->ne[0], ids->ne[1], 1, args, 2,
        [](ggml_tensor * dst, int ith, int nth, void * userdata) {
            const auto & l = *static_cast<const Layer *>(userdata);
            expert_rows(dst, ith, nth, l.ffn_gate_exps, l.ffn_up_exps, l.ffn_down_exps);
        }, GGML_N_TASKS_MAX, const_cast<Layer *>(&layer));
}

} // namespace llmcpu
