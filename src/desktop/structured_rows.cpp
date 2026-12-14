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

// Direct single-output grammar sampling only. Use exactly the ordinary
// GGML activation quantizer and the AVX-VNNI row dot. No approximation,
// additional quantization or renormalization of the retained scores.
extern "C" bool llmcpu_structured_rows(const ggml_compute_params * params, ggml_tensor * dst) {
    const auto * plan = llmcpu_get_verify().selection;
    const auto * w = dst->src[0], * x = dst->src[1];
    if (!plan || plan->weight != w || params->use_ref || !ggml_is_vector(dst) ||
        plan->count < 1 || plan->count > plan->vocab || dst->src[2] || dst->src[3] ||
        !ggml_is_matrix(w) || !ggml_is_vector(x) || w->op != GGML_OP_NONE || w->view_src ||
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
    const int begin = plan->count*worker/nth, end = plan->count*(worker+1)/nth;
    auto * out = static_cast<float *>(dst->data);
    if (plan->check) {
        ggml_compute_forward_mul_mat(params,dst);
        ggml_barrier(params->threadpool);
    } else {
        // Partition both the selected rows and the intervals between
        // them at the same boundary. No worker can erase another's dot.
        const int start = worker == 0 ? 0 : plan->ids[begin];
        const int stop = end == plan->count ? int(dst->ne[0]) : plan->ids[end];
        std::fill(out+start,out+stop,-INFINITY);
    }
    if (begin < end) {
        const auto * t = ggml_get_type_traits_cpu(w->type);
        alignas(64) unsigned char bytes[8192/256*sizeof(block_q8_K)];
        static_assert(sizeof(block_q8_0)*256 <= sizeof bytes);
        ggml_get_type_traits_cpu(t->vec_dot_type)->from_float(static_cast<const float *>(x->data),bytes,width);
        for (int j=begin; j<end; ++j) {
            int i = plan->ids[j];
            GGML_ASSERT(i>=0 && i<plan->vocab);
            const auto * row = static_cast<const char *>(w->data)+size_t(i)*w->nb[1];
            float score;
            t->vec_dot(width,&score,0,row,0,bytes,0,1);
            if (plan->check) {
                GGML_ASSERT(std::memcmp(out+i,&score,sizeof(score)) == 0);
            } else {
                out[i] = score;
            }
        }
    }
    if (!worker && std::getenv("LLMCPU_TRACE"))
        std::fprintf(stderr,"llmcpu grammar %s %d %d\n",plan->check ? "verified" : "rows",plan->vocab,plan->count);
    return true;
}
