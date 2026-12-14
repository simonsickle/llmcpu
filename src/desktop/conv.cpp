#include "conv.hpp"
#include "ggml-cpu-impl.h"
#include "ggml-backend.h"
#include "ops.h"
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>

extern "C" {
bool llmcpu_use_f32();
void llmcpu_conv4_separate(int, float *, const void *, const float *, int);
void llmcpu_conv4_fused(int, float *, const void *, const float *, int);
}

namespace {
struct Window {
    const float * cur;
    const float * taps;
    size_t step;
    float scale;
    int padding;
    float past[3][8];
};
static_assert(offsetof(Window,taps)==8 && offsetof(Window,step)==16 &&
              offsetof(Window,scale)==24 && offsetof(Window,past)==32 && sizeof(Window)==128);

using Kernel=decltype(&llmcpu_conv4_separate);

// Match the pinned compiler's accumulation for a four-term dot. The
// dynamic products in the original graph are separate operators, so
// only the static convolution can have a contracted multiply-add.
Kernel detect() {
    ggml_compute_params params{};
    params.nth=1;
    ggml_tensor x{},w{},out{};
    float a[4*8]{},b[4*8]{},y[8]{};
    for (auto * t : {&x,&w,&out}) {
        t->type=GGML_TYPE_F32;
        t->ne[0]=t==&out ? 8 : 4;
        t->ne[1]=t==&out ? 1 : 8;
        t->ne[2]=t->ne[3]=1;
        t->nb[0]=sizeof(float);
        for (int j=1; j<4; ++j) t->nb[j]=t->nb[j-1]*t->ne[j-1];
    }
    x.data=a;
    w.data=b;
    out.data=y;
    out.src[0]=&x;
    out.src[1]=&w;
    for (int i=0; i<8; ++i) {
        a[4*i]=-0x1.000004p0f;
        b[4*i]=1.f;
        const int j=4*i+1+i%3;
        a[j]=b[j]=0x1.000002p0f;
    }
    ggml_compute_forward_ssm_conv(&params,&out);
    for (float v : y) if (v!=y[0]) return nullptr;
    if (y[0]==0.f) return llmcpu_conv4_separate;
    if (y[0]==0x1p-46f) return llmcpu_conv4_fused;
    return nullptr;
}

Kernel kernel() {
    static const auto selected=detect();
    return selected;
}

void convolve(ggml_tensor * dst, int ith, int nth, void *) {
    const auto * cur=dst->src[0];
    const auto * history=dst->src[1];
    const auto * weight=dst->src[2];
    const auto * dynamic=dst->src[3];
    const int width=int(cur->ne[0]);
    const int tokens=int(history->ne[0])-3;
    const int group=dynamic ? width/int(dynamic->ne[0]/4) : width;
    const int64_t jobs=history->ne[2]*(width/8);
    const auto apply=kernel();
    auto * out=static_cast<float *>(dst->data);
    Window v{};
    v.scale=1.f/std::sqrt(dynamic ? 9.f : 5.f);
    v.step=dynamic ? dynamic->nb[1] : 0;
    for (int64_t j=jobs*ith/nth, end=jobs*(ith+1)/nth; j<end; ++j) {
        const int64_t seq=j/(width/8);
        const int c=int(8*j%width);
        const int64_t offset=seq*tokens*width+c;
        const auto * prefix=static_cast<const float *>(history->data)+(seq*width+c)*(tokens+3);
        // Read the concatenation that also fed ggml's normal state
        // store. The recurrent cache itself has already been updated.
        for (int lane=0; lane<8; ++lane) for (int t=0; t<3; ++t)
            v.past[t][lane]=prefix[lane*(tokens+3)+t];
        v.cur=static_cast<const float *>(cur->data)+offset;
        if (dynamic)
            v.taps=static_cast<const float *>(dynamic->data)+seq*tokens*dynamic->ne[0]+4*(c/group);
        apply(tokens,out+offset,&v,static_cast<const float *>(weight->data)+4*c,4*width);
    }
}
} // namespace

bool llmcpu_conv_enabled(const ggml_tensor * weight) {
    const char * mode=std::getenv("LLMCPU_CONV4");
    if (!mode || std::atoi(mode)!=1 || !weight || !weight->buffer ||
        !ggml_backend_buffer_is_host(weight->buffer) || !llmcpu_use_f32()) return false;
    const auto * name=ggml_backend_buffer_name(weight->buffer);
    return !std::strcmp(name,"CPU") || !std::strcmp(name,"CPU_Mapped");
}

ggml_tensor * llmcpu_conv4(ggml_context * ctx, ggml_tensor * cur, ggml_tensor * history,
                          ggml_tensor * weight, ggml_tensor * dynamic) {
    if (!cur || !history || !weight || !ggml_is_matrix(cur) || !ggml_is_matrix(weight) ||
        !ggml_is_3d(history) || cur->ne[0]<8 || cur->ne[0]>65536 || cur->ne[0]%8 ||
        history->ne[1]!=cur->ne[0] || history->ne[0]<4 || history->ne[0]>65539 ||
        history->ne[2]<1 || history->ne[2]>65536 ||
        cur->ne[1]!=(history->ne[0]-3)*history->ne[2] ||
        weight->ne[0]!=4 || weight->ne[1]!=cur->ne[0]) return nullptr;
    if (dynamic && (!ggml_is_matrix(dynamic) || dynamic->ne[1]!=cur->ne[1] ||
        dynamic->ne[0]<4 || dynamic->ne[0]%4 || cur->ne[0]%(dynamic->ne[0]/4) ||
        cur->ne[0]/(dynamic->ne[0]/4)%8)) return nullptr;
    ggml_tensor * args[]={cur,history,weight,dynamic};
    for (auto * t : args)
        if (t && (t->type!=GGML_TYPE_F32 || !ggml_is_contiguous(t))) return nullptr;
    if (!kernel()) return nullptr;
    static const bool traced=[] {
        if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr,"llmcpu four-tap convolution AVX2\n");
        return true;
    }();
    (void)traced;
    if (dynamic) {
        static const bool traced_dynamic=[] {
            if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr,"llmcpu dynamic taps AVX2\n");
            return true;
        }();
        (void)traced_dynamic;
    }
    return ggml_custom_4d(ctx,GGML_TYPE_F32,cur->ne[0],cur->ne[1],1,1,
                          args,dynamic ? 4 : 3,convolve,GGML_N_TASKS_MAX,nullptr);
}
