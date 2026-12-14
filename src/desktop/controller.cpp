#include "controller.hpp"
#include "gate.hpp"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "rms.hpp"
#include "rows.h"
#include "upper.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

extern "C" {
bool llmcpu_use_f32();
void llmcpu_ctrl_merge(int, float *, const float *, const float *, const float *, const float *);
void llmcpu_ctrl1(int, float *, const float *, const float *, int);
void llmcpu_ctrl2(int, float *, const float *, const float *, int);
void llmcpu_ctrl3(int, float *, const float *, const float *, int);
void llmcpu_ctrl_upper(int, float *, const uint16_t *, const float *);
void llmcpu_f32_short(int, float *, const float *, const float *, int);
}

namespace {
constexpr int rank = 64;
constexpr int strip = 32;
const float * data(const ggml_tensor * t) {
    return static_cast<const float *>(t->data);
}

bool host(const ggml_tensor * w) {
    if (!w || !w->buffer || !ggml_backend_buffer_is_host(w->buffer)) return false;
    const char * name = ggml_backend_buffer_name(w->buffer);
    return !std::strcmp(name,"CPU") || !std::strcmp(name,"CPU_Mapped");
}

bool plane(const ggml_tensor * t, int64_t width, int64_t cols) {
    return t && t->type == GGML_TYPE_F32 && ggml_is_matrix(t) && ggml_is_contiguous(t) &&
           t->ne[0] == width && t->ne[1] == cols;
}

// Two independent norms per token. Stream each source directly to
// its half of the projection's input without materializing the concat.
void normalize_pair(ggml_tensor * dst, int ith, int nth, void *) {
    static const bool traced = [] {
        if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr,"llmcpu paired RMS AVX2\n");
        return true;
    }();
    (void)traced;
    const int width = int(dst->ne[0]/2);
    const int64_t rows = 2*dst->ne[1];
    auto * y = static_cast<float *>(dst->data);
    for (int64_t i=rows*ith/nth, end=rows*(ith+1)/nth; i<end; ++i) {
        const auto * s = dst->src[i%2];
        const auto * x = reinterpret_cast<const float *>(static_cast<const char *>(s->data)+(i/2)*s->nb[1]);
        llmcpu_rms_vector(width,y+i*width,x,nullptr,1e-6f,true);
    }
}

// Keep projection inputs alive until all fallback calls have completed.
// With fused projections gain==g and forget==f.
template<bool indexed>
void apply(ggml_tensor * dst, int64_t pos, int n, float * g, float * f,
           const float * gain, const float * forget) {
    if constexpr (indexed) {
        static const bool traced=[] {
            if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr,"llmcpu indexed tanh AVX2\n");
            return true;
        }();
        (void)traced;
        alignas(64) float a[128],b[128];
        llmcpu_gate_values(n,a,gain);
        llmcpu_gate_values(n,b,forget);
        llmcpu_ctrl_merge(n/8,static_cast<float *>(dst->data)+pos,
                          data(dst->src[0])+pos,data(dst->src[1])+pos,a,b);
        return;
    }
    for (int i=0; i<n; ++i) {
        g[i] = tanhf(gain[i]);
        f[i] = tanhf(forget[i]);
    }
    llmcpu_ctrl_merge(n/8,static_cast<float *>(dst->data)+pos,
                      data(dst->src[0])+pos,data(dst->src[1])+pos,g,f);
}

template<int mode>
void trace() {
    static const bool traced = [] {
        if (std::getenv("LLMCPU_TRACE"))
            std::fprintf(stderr,"llmcpu controller AVX2 mode %d\n",mode);
        return true;
    }();
    (void)traced;
}

// Evaluate the usual projections. Fuse the six subsequent nodes and
// partition each vector across workers even when there is one token.
template<bool indexed>
void merge(ggml_tensor * dst, int ith, int nth, void *) {
    trace<1>();
    constexpr int size = 128;
    alignas(64) float g[size], f[size];
    const auto groups = ggml_nelements(dst)/16;
    const int64_t end = groups*(ith+1)/nth*16;
    for (int64_t pos=groups*ith/nth*16; pos<end; pos+=size) {
        const int n = int(std::min<int64_t>(end-pos,size));
        apply<indexed>(dst,pos,n,g,f,data(dst->src[2])+pos,data(dst->src[3])+pos);
    }
}

template<bool compact, bool indexed>
void project(ggml_tensor * dst, int ith, int nth, void *) {
    const int width = int(dst->ne[0]), tokens = int(dst->ne[1]);
    const auto * w0 = dst->src[3], * w1 = dst->src[4];
    // During speculative verification use precisely the single-token
    // FMA chains, even when a graph contains several columns.
#if GGML_USE_LLAMAFILE
    const bool single = tokens == 1 || llmcpu_stable(tokens,2);
#else
    const bool single = true;
#endif
    const auto * a = compact && single ? llmcpu::upper_words(w0) : nullptr;
    const auto * b = compact && single ? llmcpu::upper_words(w1) : nullptr;
    if (compact && single && a && b) trace<3>();
    if (!compact) trace<2>();
    alignas(64) float g[strip*3], f[strip*3];
    const int blocks = width/strip;
    const int step = single ? 1 : 3;
    const int groups = (tokens+step-1)/step;
    const int64_t count = int64_t(blocks)*groups;
    // Each 32-row pair of projections occupies 16 KiB. Run successive
    // triples on the same core while both weight strips are still hot.
    for (int64_t job=count*ith/nth, end=count*(ith+1)/nth; job<end; ++job) {
        const int row = int(job/groups)*strip;
        const int token = int(job%groups)*step;
        const int cols = std::min(tokens-token,step);
        const auto * x = data(dst->src[2])+token*rank;
        if (single && a && b) {
            llmcpu_ctrl_upper(strip/4,g,a+row*rank,x);
            llmcpu_ctrl_upper(strip/4,f,b+row*rank,x);
        } else if (single) {
            llmcpu_f32_short(strip/2,g,data(w0)+row*rank,x,rank*4);
            llmcpu_f32_short(strip/2,f,data(w1)+row*rank,x,rank*4);
        } else {
            const auto fn = cols == 3 ? llmcpu_ctrl3 : cols == 2 ? llmcpu_ctrl2 : llmcpu_ctrl1;
            fn(strip/4,g,data(w0)+row*rank,x,strip*4);
            fn(strip/4,f,data(w1)+row*rank,x,strip*4);
        }
        for (int j=0; j<cols; ++j) {
            const auto pos = int64_t(token+j)*width+row;
            apply<indexed>(dst,pos,strip,g+j*strip,f+j*strip,g+j*strip,f+j*strip);
        }
    }
}
} // namespace

bool llmcpu_rms_pair_enabled(const ggml_tensor * down) {
    const char * mode = std::getenv("LLMCPU_PAIR");
    return mode && std::atoi(mode)==1 && llmcpu_use_f32() && host(down);
}

ggml_tensor * llmcpu_rms_pair(ggml_context * ctx, ggml_tensor * cur, ggml_tensor * message) {
    if (!cur || !message || !ggml_are_same_shape(cur,message) || !ggml_is_matrix(cur)) return nullptr;
    const auto width=cur->ne[0], tokens=cur->ne[1];
    if (width<32 || width>65536 || width%32 || tokens<1 || tokens>65536) return nullptr;
    ggml_tensor * args[] = {cur,message};
    for (const auto * t : args) {
        if (t->type!=GGML_TYPE_F32 || t->nb[0]!=sizeof(float) ||
            t->nb[1]%sizeof(float) || t->nb[1]<size_t(width)*sizeof(float)) return nullptr;
    }
    return ggml_custom_4d(ctx,GGML_TYPE_F32,2*width,tokens,1,1,args,2,
                          normalize_pair,GGML_N_TASKS_MAX,nullptr);
}

int llmcpu_controller_mode(const ggml_tensor * gain, const ggml_tensor * forget) {
    const char * setting = std::getenv("LLMCPU_CTRL");
    const int mode = setting ? std::atoi(setting) : 0;
    return mode >= 1 && mode <= 3 && llmcpu_use_f32() && host(gain) && host(forget) ? mode : 0;
}

bool llmcpu_gate_enabled() {
    const char * setting=std::getenv("LLMCPU_GATE_INDEX");
    return setting && std::atoi(setting)==1;
}

ggml_tensor * llmcpu_controller(ggml_context * ctx, ggml_tensor * cur, ggml_tensor * message,
                               ggml_tensor * gain, ggml_tensor * forget, int mode, bool indexed) {
    if (!cur || mode < 1 || mode > 3) return nullptr;
    const auto width = cur->ne[0], tokens = cur->ne[1];
    if (width < strip || width > 65536 || width%strip || tokens < 1 || tokens > 65536 ||
        !plane(cur,width,tokens) || !plane(message,width,tokens) ||
        !plane(gain,width,tokens) || !plane(forget,width,tokens)) return nullptr;
    indexed = indexed && llmcpu_gate_ready();
    if (mode == 1) {
        ggml_tensor * args[] = {cur,message,gain,forget};
        return ggml_custom_4d(ctx,GGML_TYPE_F32,width,tokens,1,1,args,4,
                              indexed ? merge<true> : merge<false>,GGML_N_TASKS_MAX,nullptr);
    }
    // Only substitute two direct products with a shared input, no
    // output/input scale tensors, no extra addends and no adapter.
    if (gain->op != GGML_OP_MUL_MAT || forget->op != GGML_OP_MUL_MAT ||
        gain->src[2] || gain->src[3] || forget->src[2] || forget->src[3] ||
        gain->src[1] != forget->src[1] || !plane(gain->src[1],rank,tokens) ||
        !plane(gain->src[0],rank,width) || !plane(forget->src[0],rank,width)) return nullptr;
    ggml_tensor * args[] = {cur,message,gain->src[1],gain->src[0],forget->src[0]};
    const auto callback = mode==3 ? (indexed ? project<true,true> : project<true,false>)
                                  : (indexed ? project<false,true> : project<false,false>);
    return ggml_custom_4d(ctx,GGML_TYPE_F32,width,tokens,1,1,args,5,callback,GGML_N_TASKS_MAX,nullptr);
}
