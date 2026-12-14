#include "ggml-cpu-impl.h"
#include "delta.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static_assert(offsetof(llmcpu_delta_step, decay) == 24 && offsetof(llmcpu_delta_step, beta) == 28 &&
              offsetof(llmcpu_delta_step, scale) == 32 && offsetof(llmcpu_delta_step, previous) == 40);

namespace {
struct DeltaPass {
    const float * k;
    const float * q;
    const float * v;
    float next_decay, beta, scale;
    const float * next_k;
    float * products;
};
static_assert(offsetof(DeltaPass,next_decay)==24 && offsetof(DeltaPass,beta)==28 &&
              offsetof(DeltaPass,scale)==32 && offsetof(DeltaPass,next_k)==40 && offsetof(DeltaPass,products)==48);
extern "C" {
void llmcpu_delta_begin(int, float *, float *, const llmcpu_delta_step *);
void llmcpu_delta_next(int, float *, float *, const DeltaPass *);
void llmcpu_delta_end(int, float *, float *, const DeltaPass *);
void llmcpu_delta_repeat(int, float *, float *, const DeltaPass *);
void llmcpu_delta_commit(int, float *, float *, const DeltaPass *);
}

// At entry to an interior pass, work holds decay[t]*state[t-1] and
// products holds its row dots with k[t]. At exit these are the same two
// objects for t+1. An end pass writes the unscaled state. It never reads
// a token beyond the committed prefix, even on speculative rollback.
template<bool Replay, class Get>
void sequence(int rows, int count, float * out, size_t stride, float * work,
              const float * prior, Get step_at) {
    alignas(64) float products[128];
    auto current = step_at(0);
    current.previous = prior;
    llmcpu_delta_begin(rows/2,products,work,&current);
    for (int t=1; t<count; ++t) {
        const auto next = step_at(t);
        const DeltaPass pass = {current.k,current.q,current.v,next.decay,current.beta,current.scale,
                                next.k,products};
        if constexpr (Replay) llmcpu_delta_repeat(rows/2,products,work,&pass);
        else {
            llmcpu_delta_next(rows,out,work,&pass);
            out += stride;
        }
        current = next;
    }
    const DeltaPass last = {current.k,current.q,current.v,0,current.beta,current.scale,nullptr,products};
    if constexpr (Replay) llmcpu_delta_commit(rows/2,nullptr,work,&last);
    else llmcpu_delta_end(rows/2,out,work,&last);
}
} // namespace

extern "C" bool llmcpu_delta(const ggml_compute_params * params, ggml_tensor * dst) {
    static const bool pipeline = [] {
        const auto * value = std::getenv("LLMCPU_DELTA_PIPE");
        return value && !std::strcmp(value,"1");
    }();
    return llmcpu_delta_run(params,dst,pipeline);
}

// Successive tokens depend on the previous state, but its rows have no
// cross-dependencies. Give one worker only a strip of a head for all the
// tokens. A strip of 16 rows occupies 8 KiB and can remain in L1.
bool llmcpu_delta_run(const ggml_compute_params * params, ggml_tensor * dst, bool pipeline) {
    constexpr int width = 128;
    static const int strip = [] {
        const char * stock = std::getenv("LLMCPU_STOCK");
        const char * choice = std::getenv("LLMCPU_DELTA");
        if (stock && !std::strcmp(stock, "1")) return 0;
        const int rows = choice ? std::atoi(choice) : 32;
        return rows == 16 || rows == 32 || rows == 64 || rows == 128 ? rows : 0;
    }();
    if (!strip || !params->threadpool || params->use_ref || dst->op_params[0] != 1 ||
        dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst)) return false;
    const auto * q = dst->src[0], * k = dst->src[1], * v = dst->src[2];
    const auto * gate = dst->src[3], * beta = dst->src[4], * state = dst->src[5];
    const int64_t heads = v->ne[1], tokens = v->ne[2];
    if (heads < 1 || heads > 65536 || tokens < 1 || tokens > INT32_MAX ||
        q->ne[0] != width || k->ne[0] != width || v->ne[0] != width || gate->ne[0] != 1 ||
        beta->ne[0] != 1 || gate->ne[1] != heads || beta->ne[1] != heads ||
        q->ne[1] < 1 || k->ne[1] < 1 || state->ne[0] != width || state->ne[1] != width ||
        state->ne[2] != heads || state->ne[3] != 1 || state->type != GGML_TYPE_F32 || !ggml_is_contiguous(state))
        return false;
    for (int i = 0; i < 5; ++i) {
        const auto * t = dst->src[i];
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float) || t->ne[2] != tokens || t->ne[3] != 1)
            return false;
    }
    static const bool traced = [] {
        if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr, "llmcpu gated delta AVX2-FMA\n");
        return true;
    }();
    (void)traced;

    const auto * pk = dst->src[6], * pv = dst->src[7], * pgb = dst->src[8];
    const int pending = pk ? dst->op_params[1] : 0;
    const bool keep = pk && dst->op_params[2];
    int repeat = 0;
    if (pk) {
        static const bool replay = !std::getenv("LLMCPU_NO_REPLAY_KERNEL");
        // ggml_gated_delta_net_ext stores gates and beta in two consecutive
        // banks. Replay the accepted prefix only. Keep the block's committed
        // state separate when some of the next tokens are still speculative.
        if (!replay || !pv || !pgb || !dst->src[9] || pending < 1 ||
            pending != pk->ne[2] || pgb->ne[0] != 1 || dst->src[9]->type != GGML_TYPE_I32)
            return false;
        repeat = *static_cast<const int32_t *>(dst->src[9]->data);
        if (repeat < 0 || repeat > pending) return false;
        static const bool replay_traced = [] {
            if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr, "llmcpu gated delta replay AVX2-FMA\n");
            return true;
        }();
        (void)replay_traced;
    }
    const int rows = tokens+repeat < 4 ? 128 : strip;
    const size_t scratch = size_t(rows)*width;
    if (keep && (!params->wdata || params->wsize < scratch*params->nth*sizeof(float))) return false;
    const int parts = width/rows;
    const float scale = 1.0f / std::sqrt(float(width));
    auto output = static_cast<float *>(dst->data);
    auto new_state = output + heads*tokens*width;
    auto old_state = static_cast<const float *>(state->data);
    auto at = [](const ggml_tensor * t, int64_t head, int64_t token) {
        return reinterpret_cast<const float *>(static_cast<const char *>(t->data) + head*t->nb[1] + token*t->nb[2]);
    };
    if (!params->ith) ggml_threadpool_chunk_set(params->threadpool, params->nth);
    ggml_barrier(params->threadpool);
    for (int i = params->ith; i < heads*parts; i = ggml_threadpool_chunk_add(params->threadpool, 1)) {
        const int head = i/parts;
        const int start = (i%parts)*rows;
        const int64_t offset = (int64_t(head)*width+start)*width;
        const float * prior = old_state+offset;
        auto committed = new_state+offset;
        auto replay_step = [&](int t) -> llmcpu_delta_step {
            return {at(pk,head%k->ne[1],t),nullptr,at(pv,head,t)+start,
                    std::exp(*at(pgb,head,t)),*at(pgb,head,pending+t),scale,nullptr};
        };
        if (pipeline && repeat >= 4) {
            sequence<true>(rows,repeat,nullptr,0,committed,prior,replay_step);
            prior = committed;
        } else {
            for (int t=0; t<repeat; ++t) {
                auto step = replay_step(t);
                step.previous = prior;
                llmcpu_delta128(rows/2,nullptr,committed,&step);
                prior = committed;
            }
        }
        if (keep && !repeat) std::memcpy(committed,prior,scratch*sizeof(float));
        // The tentative state is scratch. Keep it away from committed
        // state until the model knows how many proposals to accept.
        auto * work = keep ? static_cast<float *>(params->wdata)+scratch*params->ith : committed;
        auto * out = output+head*width+start;
        auto next_step = [&](int t) -> llmcpu_delta_step {
            return {at(k,head%k->ne[1],t),at(q,head%q->ne[1],t),at(v,head,t)+start,
                    std::exp(*at(gate,head,t)),*at(beta,head,t),scale,nullptr};
        };
        if (pipeline && tokens >= 4) {
            static const bool traced_pipe = [] {
                if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr,"llmcpu pipelined delta AVX2-FMA\n");
                return true;
            }();
            (void) traced_pipe;
            sequence<false>(rows,int(tokens),out,heads*width,work,prior,next_step);
        } else {
            for (int t=0; t<tokens; ++t) {
                auto step = next_step(t);
                step.previous = t ? work : prior;
                llmcpu_delta128(rows/2,out+int64_t(t)*heads*width,work,&step);
            }
        }
    }
    return true;
}

// Qwen4 injects the same output into four separate residual streams.
// Take contiguous spans, avoiding per-element division, coefficient
// reloads and type branches. General mixing stays on ggml's path.
extern "C" bool llmcpu_hc_post(const ggml_compute_params * params, ggml_tensor * dst) {
    static const bool use = [] {
        const auto stock = std::getenv("LLMCPU_STOCK");
        return !(stock && !std::strcmp(stock, "1")) && !std::getenv("LLMCPU_NO_HC_POST");
    }();
    if (!use || params->use_ref || dst->src[3] || dst->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(dst) || dst->ne[3] != 1) return false;
    const int64_t width = dst->ne[0], streams = dst->ne[1], tokens = dst->ne[2];
    const auto * x = dst->src[0], * res = dst->src[1], * post = dst->src[2];
    if (width < 32 || width > INT32_MAX || width%32 || streams < 1 || tokens < 1 ||
        x->ne[0] != width || x->ne[1] != tokens || post->ne[0] != streams || post->ne[1] != tokens ||
        !ggml_are_same_shape(res, dst)) return false;
    for (const auto * t : {x, res, post})
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) return false;
    static const bool traced = [] {
        if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr, "llmcpu residual injection AVX2\n");
        return true;
    }();
    (void)traced;

    const auto out = static_cast<float *>(dst->data);
    const auto base = static_cast<const float *>(x->data);
    const auto residual = static_cast<const float *>(res->data);
    const auto coefficient = static_cast<const float *>(post->data);
    const int64_t groups = width/32, total = groups*streams*tokens;
    const int64_t share = (total+params->nth-1)/params->nth;
    const int64_t end = std::min(total, share*(params->ith+1));
    for (int64_t pos = share*params->ith; pos < end;) {
        const int64_t row = pos/groups, offset = pos%groups;
        const int chunk = int(std::min(groups-offset, end-pos));
        llmcpu_hc_row(chunk, out+32*pos, base+width*(row/streams)+32*offset,
                      residual+32*pos, coefficient+row);
        pos += chunk;
    }
    return true;
}
