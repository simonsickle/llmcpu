// Pilot restricted to Granite-3.0-1B-A400M Q4_K_M on three AVX-512 workers.
#pragma once
#include "cpu.hpp"
#include "repack.h"
#include "ggml-cpu.h"
#include "rows.h"
#include "routes.hpp"
#include <algorithm>
#include <cstdint>
#include <cstring>

namespace strips {
constexpr int fan=8, experts=32, group=16;
enum Product { gate_or_up, down4, down6, other };
inline Product product(const ggml_tensor * w) {
    if (w->ne[2]!=experts || w->ne[3]!=1) return other;
    if (w->ne[0]==1024 && w->ne[1]==512 && w->type==GGML_TYPE_Q4_K) return gate_or_up;
    if (w->ne[0]!=512 || w->ne[1]!=1024) return other;
    return w->type==GGML_TYPE_Q4_K ? down4 : w->type==GGML_TYPE_Q6_K ? down6 : other;
}

// Split the selected *rows*, not each expert. Contiguous 16-row groups keep
// Q4_Kx8 records whole and avoid sharing output cache lines for aligned dst.
template <class F> inline void visit(int rows,int worker,int workers,F span) {
    const int groups=fan*(rows/group);
    const int end=group*(groups*(worker+1)/workers);
    for (int at=group*(groups*worker/workers);at<end;) {
        const int rank=at/rows;
        const int stop=std::min(end,(rank+1)*rows);
        span(rank,at-rank*rows,stop-at);
        at=stop;
    }
}

struct Work { int products=0, pieces=0, rows=0, conversions=0; };

// Entered from the same use_ref, token and repack-layout gates as
// llmcpu_direct_experts. No worker-specific decision may precede a fallback.
inline bool compute(ggml_tensor * dst,int worker,int workers,bool repacked,Work & work) {
    const auto * w=dst->src[0];
    const auto * x=dst->src[1];
    const auto * ids=dst->src[2];
    const Product kind=product(w);
    if (kind==other || workers!=3 || !llmcpu_avx512() || !llmcpu_vnni() ||
        (repacked && kind==down6) || !w->data || !ids->data || !x->data || !dst->data ||
        w->nb[0]!=ggml_type_size(w->type) || w->nb[1]!=ggml_row_size(w->type,w->ne[0]) ||
        w->nb[2]!=size_t(w->ne[1])*w->nb[1] || ids->type!=GGML_TYPE_I32 ||
        !ggml_is_vector(ids) || ids->ne[0]!=fan || ids->nb[0]!=sizeof(int32_t) ||
        x->type!=GGML_TYPE_F32 || !ggml_is_matrix(x) || x->ne[0]!=w->ne[0] ||
        x->ne[1]!=(kind==gate_or_up ? 1 : fan) || x->nb[0]!=sizeof(float) ||
        x->nb[1]<sizeof(float)*x->ne[0] || x->nb[1]%sizeof(float) ||
        dst->type!=GGML_TYPE_F32 || !ggml_is_matrix(dst) || dst->ne[0]!=w->ne[1] ||
        dst->ne[1]!=fan || dst->nb[0]!=sizeof(float) ||
        dst->nb[1]!=sizeof(float)*dst->ne[0]) return false;
    const int k=int(w->ne[0]), rows=int(w->ne[1]);
    if (!repacked && kind!=down6 && !llmcpu_use_pairs(w->type,k,w->nb[1],group,1)) return false;

    // Sort only eight small integer IDs. Keep the original score rank for
    // activation selection, output placement and the untouched FFN reduction.
    int id[fan], slot[fan];
    uint32_t selected=0;
    for (int i=0;i<fan;++i) {
        int32_t expert;
        std::memcpy(&expert,static_cast<const char *>(ids->data)+i*ids->nb[0],sizeof expert);
        if (expert<0 || expert>=experts || (selected&(1u<<expert))) return false;
        selected|=1u<<expert;
        int j=i;
        while (j>0 && id[j-1]>expert) {
            id[j]=id[j-1]; slot[j]=slot[j-1]; --j;
        }
        id[j]=expert; slot[j]=i;
    }
    if (worker==0) {
        int64_t counts[experts]{};
        for (int expert:id) counts[expert]=1;
        llmcpu_hint(w,counts,experts,x);
    }
    const auto quant=ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float;
    const auto dot=ggml_get_type_traits_cpu(GGML_TYPE_Q6_K)->vec_dot;
    alignas(64) char activation[4*sizeof(block_q8_K)];
    int cached=-1;
    ++work.products;
    visit(rows,worker,workers,[&](int rank,int start,int count) {
        const int s=slot[rank];
        const int column=kind==gate_or_up ? 0 : s;
        if (column!=cached) {
            const char * src=static_cast<const char *>(x->data)+column*x->nb[1];
            quant(reinterpret_cast<const float *>(src),activation,k);
            cached=column;
            ++work.conversions;
        }
        auto * out=static_cast<float *>(dst->data)+s*rows+start;
        const char * weights=static_cast<const char *>(w->data)+id[rank]*w->nb[2]+start*w->nb[1];
        if (repacked) {
            ggml_gemv_q4_K_8x8_q8_K(k,out,rows,weights,activation,1,count);
        } else if (kind==down6) {
            for (int i=0;i<count;++i) dot(k,out+i,0,weights+i*w->nb[1],0,activation,0,1);
        } else {
            const llmcpu_row v{activation,out};
            llmcpu_pairs(w->type,k,weights,w->nb[1],count,&v,1);
        }
        ++work.pieces;
        work.rows+=count;
    });
    return true;
}
} // namespace strips
