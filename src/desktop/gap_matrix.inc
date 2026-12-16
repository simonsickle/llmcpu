// Included by the private copy of llama-graph.cpp. Each sparse flash
// attention query traverses exactly the same 256 masked positions, in
// the same order. Only the indices used to read K and V are different.
#include "gap_plan.hpp"
namespace llmcpu_slots {
static ggml_tensor * slab(ggml_context * ctx, ggml_tensor * x, const gap_plan & plan) {
    GGML_ASSERT(x && x->type == GGML_TYPE_F16 && ggml_is_contiguous(x) &&
                x->ne[2]==gap_plan::cells && x->ne[3]==plan.span());
    return ggml_reshape_4d(ctx,x,x->ne[0],x->ne[1],x->ne[2]*x->ne[3],1);
}
} // namespace llmcpu_slots
