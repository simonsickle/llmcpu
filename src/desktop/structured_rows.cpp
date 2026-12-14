#include "repack.h"
#include "rows.h"
#include "ggml-cpu-impl.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

extern "C" void ggml_compute_forward_mul_mat(const ggml_compute_params *, ggml_tensor *);
extern "C" bool llmcpu_vnni();

// Direct greedy sampling or ordered verification. Use the ordinary
// GGML activation quantizer and the AVX-VNNI row dot. No approximation,
// additional quantization or renormalization of the retained scores.
extern "C" bool llmcpu_structured_rows(const ggml_compute_params * params, ggml_tensor * dst) {
    const auto range=llmcpu_get_verify();
    const auto * plan=range.selection;
    const int columns=range.tokens ? range.tokens : 1;
    const auto * w = dst->src[0], * x = dst->src[1];
    if (!plan || plan->weight != w || params->use_ref || !ggml_is_matrix(dst) ||
        columns<1 || columns>16 || dst->ne[1]!=columns || x->ne[1]!=columns ||
        plan->count < 1 || plan->count > plan->vocab || dst->src[2] || dst->src[3] ||
        !ggml_is_matrix(w) || !ggml_is_matrix(x) || w->op != GGML_OP_NONE || w->view_src ||
        w->ne[0] != x->ne[0] || w->ne[1] != dst->ne[0] || w->ne[1] < plan->vocab ||
        w->ne[1] > 1048576 || w->ne[0] < 256 || w->ne[0] > 8192 || w->ne[0]%256 ||
        (w->type != GGML_TYPE_Q8_0 && w->type != GGML_TYPE_Q6_K) ||
        x->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(x) || !ggml_is_contiguous(dst) ||
        !w->buffer || !ggml_backend_buffer_is_host(w->buffer)) return false;
    const auto * type = ggml_backend_buffer_name(w->buffer);
    if (std::strcmp(type,"CPU") && std::strcmp(type,"CPU_Mapped")) return false;
    static const bool enabled = llmcpu_vnni();
    if (!enabled) return false;
    const int worker = params->ith, nth = params->nth, width = int(w->ne[0]);
    if (plan->check) {
        ggml_compute_forward_mul_mat(params,dst);
        ggml_barrier(params->threadpool);
    }
    const auto * t = ggml_get_type_traits_cpu(w->type);
    alignas(64) unsigned char bytes[8192/256*sizeof(block_q8_K)];
    static_assert(sizeof(block_q8_0)*256 <= sizeof bytes);
    for (int column=0; column<columns; ++column) {
        const auto & sel=plan[column];
        const int begin=sel.count*worker/nth, end=sel.count*(worker+1)/nth;
        auto * out=static_cast<float *>(dst->data)+size_t(column)*dst->ne[0];
        if (!sel.check && sel.ids) {
            // Partition both the selected rows and the intervals between
            // them at the same boundary. No worker can erase another's dot.
            const int start=worker==0 ? 0 : sel.ids[begin];
            const int stop=end==sel.count ? int(dst->ne[0]) : sel.ids[end];
            std::fill(out+start,out+stop,-INFINITY);
        }
        if (begin<end) {
            const auto * in=static_cast<const float *>(x->data)+size_t(column)*width;
            ggml_get_type_traits_cpu(t->vec_dot_type)->from_float(in,bytes,width);
            for (int j=begin; j<end; ++j) {
                const int i=sel.ids ? sel.ids[j] : j;
                GGML_ASSERT(i>=0 && i<sel.vocab);
                const auto * row=static_cast<const char *>(w->data)+size_t(i)*w->nb[1];
                float score;
                t->vec_dot(width,&score,0,row,0,bytes,0,1);
                if (sel.check) {
                    GGML_ASSERT(std::memcmp(out+i,&score,sizeof(score))==0);
                } else {
                    out[i]=score;
                }
            }
        }
        if (!worker && sel.ids && std::getenv("LLMCPU_TRACE"))
            std::fprintf(stderr,"llmcpu grammar %s %d %d\n",sel.check ? "verified" : "rows",sel.vocab,sel.count);
    }
    if (!worker && columns>1 && std::getenv("LLMCPU_TRACE"))
        std::fprintf(stderr,"llmcpu schema rows %s %d %d\n",plan->check ? "verified" : "timed",
                     columns,int(!plan[columns-1].ids));
    return true;
}
