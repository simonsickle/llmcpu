#include "depth.hpp"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

extern "C" {
bool llmcpu_use_f32();
void llmcpu_depth_score(int, float *, const float *, const float *);
void llmcpu_depth_linear(int, float *, const float * const *, const float *, int);
void llmcpu_depth_tree(int, float *, const float * const *, const float *, int);
}

namespace {
constexpr int limit = 8;
static_assert(limit+1 < GGML_MAX_SRC);

// The pinned ggml uses either a sequential scalar remainder or a masked
// SGEMM for these short dots. MSVC and GCC can contract different terms
// of the remainder. A cancellation test distinguishes them exactly:
// (1+2^-23)^2 - (1+2^-22) gives 2^-46 with an FMA and zero otherwise.
int contraction(int depth) {
    const auto dot = ggml_get_type_traits_cpu(GGML_TYPE_F32)->vec_dot;
    int mask = 0;
    for (int i=1; i<depth; ++i) {
        float a[limit] = {-0x1.000004p0f}, b[limit] = {1.f}, v;
        a[i] = b[i] = 0x1.000002p0f;
        dot(depth,&v,0,a,0,b,0,1);
        if (v == 0x1p-46f) mask |= 1 << i;
        else if (v != 0.f) return -1;
    }
    // Decline the optimization if the linked implementation also changes
    // the order of addition. Exercise many adjacent cancellation patterns.
    unsigned seed = 0x317abd05;
    auto sample = [&] {
        seed = 1664525u*seed+1013904223u;
        return float(int(seed >> 8)-8388608) * 0x1.12970ap-21f;
    };
    for (int trial=0; trial<256; ++trial) {
        float a[limit], b[limit], v, sum=0.f;
        for (int i=0; i<depth; ++i) {
            a[i]=sample();
            b[i]=sample();
            if (mask & (1 << i)) sum=std::fma(a[i],b[i],sum);
            else {
                volatile float product=a[i]*b[i];
                sum+=product;
            }
        }
        dot(depth,&v,0,a,0,b,0,1);
        if (std::memcmp(&v,&sum,sizeof(v))) return -1;
    }
    return mask;
}

struct Rounding {
    int bits[limit+1]{};
    Rounding() {
        for (int d=1; d<=limit; ++d) bits[d]=contraction(d);
    }
};

int rounding(int depth) {
    static const Rounding config;
    return config.bits[depth];
}

bool gemm(int rows, int cols) {
#if GGML_USE_LLAMAFILE
    return !(rows%4) && cols >= 2;
#else
    (void)rows;
    (void)cols;
    return false;
#endif
}

const float * data(const ggml_tensor * t) {
    return static_cast<const float *>(t->data);
}

void scores(ggml_tensor * dst, int ith, int nth, void *) {
    auto * out = static_cast<float *>(dst->data);
    const int d=int(dst->ne[0]), q=int(dst->ne[1]), k=int(dst->src[d]->ne[0]);
    const auto * queries=data(dst->src[d]);
    const auto dot=ggml_get_type_traits_cpu(GGML_TYPE_F32)->vec_dot;
    const auto count=ggml_nelements(dst);
    const bool tiled=gemm(d,q);
    for (int64_t j=count*ith/nth, end=count*(ith+1)/nth; j<end; ++j) {
        const auto * x=data(dst->src[j%d])+k*(j/(d*q));
        const auto * y=queries+k*((j/d)%q);
        if (tiled) llmcpu_depth_score(k,out+j,x,y);
        else dot(k,out+j,0,x,0,y,0,1);
    }
}

template<bool planes>
void combine(ggml_tensor * dst, int ith, int nth, void *) {
    auto * out = static_cast<float *>(dst->data);
    const int width=int(dst->ne[0]), q=int(dst->src[0]->ne[1]);
    const int64_t tokens=dst->src[0]->ne[2];
    const int d=int(dst->src[0]->ne[0]);
    const auto * weights=data(dst->src[0]);
    const bool tiled=gemm(q,width);
    const int mask=rounding(d);
    // Split complete channel groups between workers even for one query
    // at batch size one. Views of the original states stay unit stride.
    const auto groups=ggml_nelements(dst)/32;
    const int64_t end=groups*(ith+1)/nth*32;
    for (int64_t pos=groups*ith/nth*32; pos<end;) {
        const int64_t index=pos/width;
        const int col=int(pos%width);
        const int n=int(std::min<int64_t>(width-col,end-pos));
        const int64_t offset=width*(index/q)+col;
        const float * rows[limit+1];
        for (int i=0; i<d; ++i) rows[i]=data(dst->src[i+1])+offset;
        rows[d]=nullptr;
        // Visit queries of one token together while its input is hot.
        // For the plane layout, send each result to its final column
        // matrix. Consumers then need only a contiguous storage view.
        auto * y=out+(planes ? ((index%q)*tokens+index/q)*width+col : pos);
        if (tiled) llmcpu_depth_tree(n,y,rows,weights+index*d,d);
        else llmcpu_depth_linear(n,y,rows,weights+index*d,mask);
        pos+=n;
    }
}
} // namespace

bool llmcpu_depth_enabled(const ggml_tensor * query) {
    const char * mode=std::getenv("LLMCPU_DEPTH_MIX");
    if (!mode || std::atoi(mode)!=1 || !query || !query->buffer ||
        !ggml_backend_buffer_is_host(query->buffer) || !llmcpu_use_f32()) return false;
    const char * name=ggml_backend_buffer_name(query->buffer);
    return !std::strcmp(name,"CPU") || !std::strcmp(name,"CPU_Mapped");
}

bool llmcpu_depth_planes() {
    const char * setting=std::getenv("LLMCPU_DEPTH_PLANES");
    return setting && std::atoi(setting)==1;
}

ggml_tensor * llmcpu_depth_mix(ggml_context * ctx, ggml_tensor * const * states,
                              int depth, ggml_tensor * query, float scale, bool planes) {
    if (depth<1 || depth>limit || !query || !states || !states[0] ||
        !ggml_is_matrix(query) || query->type!=GGML_TYPE_F32 || !ggml_is_contiguous(query) ||
        query->ne[0]<32 || query->ne[0]>8192 || query->ne[0]%32 ||
        query->ne[1]<1 || query->ne[1]>4 || rounding(depth)<0) return nullptr;
    const int64_t k=query->ne[0], q=query->ne[1], tokens=states[0]->ne[2];
    if (tokens<1 || tokens>65536) return nullptr;
    ggml_tensor * args[limit+1];
    for (int i=0; i<depth; ++i) {
        auto * t=states[i];
        if (!t || t->ne[0]!=k || t->ne[1]!=1 || t->ne[2]!=tokens || t->ne[3]!=1 ||
                t->type!=GGML_TYPE_F32 || !ggml_is_contiguous(t)) return nullptr;
        args[i]=t;
    }
    args[depth]=query;
    auto * logits=ggml_custom_4d(ctx,GGML_TYPE_F32,depth,q,tokens,1,args,depth+1,
                                scores,GGML_N_TASKS_MAX,nullptr);
    for (int i=depth; i>0; --i) args[i]=args[i-1];
    args[0]=ggml_soft_max_ext(ctx,logits,nullptr,scale,0.f);
    auto * mixed=ggml_custom_4d(ctx,GGML_TYPE_F32,k,planes ? tokens : q,planes ? q : tokens,1,
                               args,depth+1,planes ? combine<true> : combine<false>,GGML_N_TASKS_MAX,nullptr);
    static const bool traced=[] {
        if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr,"llmcpu depth mix AVX2-FMA\n");
        return true;
    }();
    (void)traced;
    // Keep the graph's public shape. Each downstream query view can
    // now read contiguous channels, without an interleaved store here.
    if (q==1) return ggml_reshape_3d(ctx,mixed,1,k,tokens);
    if (planes) {
        static const bool reported=[] {
            if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr,"llmcpu depth planes AVX2\n");
            return true;
        }();
        (void)reported;
        return ggml_permute(ctx,mixed,1,2,0,3);
    }
    return ggml_transpose(ctx,mixed);
}

ggml_tensor * llmcpu_depth_column(ggml_context * ctx, ggml_tensor * mix, int column) {
    const int64_t width=mix->ne[1], tokens=mix->ne[2];
    GGML_ASSERT(column>=0 && column<mix->ne[0]);
    if (mix->op==GGML_OP_PERMUTE && mix->src[0]->op==GGML_OP_CUSTOM &&
        mix->nb[1]==sizeof(float) && mix->nb[2]==size_t(width)*sizeof(float))
        return ggml_view_2d(ctx,mix->src[0],width,tokens,mix->nb[2],column*mix->nb[0]);
    if (mix->op==GGML_OP_TRANSPOSE && mix->src[0]->op==GGML_OP_CUSTOM) {
        // ggml requires a view to start at an element-contiguous axis.
        // Address the plane before the logical transpose.
        auto * src=mix->src[0];
        auto * plane=ggml_view_2d(ctx,src,width,tokens,src->nb[2],column*src->nb[1]);
        return ggml_is_contiguous(plane) ? plane : ggml_cont(ctx,plane);
    }
    if (mix->op==GGML_OP_RESHAPE && mix->src[0]->op==GGML_OP_CUSTOM && mix->ne[0]==1)
        return ggml_reshape_2d(ctx,mix,width,tokens);
    auto * view=ggml_view_3d(ctx,mix,1,width,tokens,mix->nb[1],mix->nb[2],column*mix->nb[0]);
    return ggml_reshape_2d(ctx,ggml_cont(ctx,view),width,tokens);
}
