// Private Linux experiment. The production AVX-512 kernels and row plan are linked unchanged.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <climits>
#include "ggml-cpu.h"
#include "ggml-cpu-impl.h"
#include "ggml-backend.h"
#include "rows.h"
#include "rows_512.hpp"
#include "tiles.hpp"

namespace single62 {
enum Arm { original=0, reuse=1, longer=2, combined=3 };
constexpr int normal=128, wide=512, max_blocks=128;
struct Inputs {
    const ggml_compute_params *p;
    int64_t m,n,k;
    const void *a;
    int64_t lda;
    const void *x;
    int64_t ldb;
    void *y;
    int64_t ldc;
    int at,bt,ct;
    const void *extra;
};
struct alignas(64) Panel { unsigned char bytes[96*max_blocks]; };

inline bool available() {
#if !defined(__AVX2__) || !defined(__FMA__) || !defined(__F16C__)
    return false;
#else
    static const bool use=[] {
        const char *stock=std::getenv("LLMCPU_STOCK");
        return llmcpu_avx512() && llmcpu_vnni() && (!stock || !std::strcmp(stock,"0")) &&
               !std::getenv("LLMCPU_STREAM_ROWS") && !std::getenv("LLMCPU_NO_GROUPS") &&
               !std::getenv("LLMCPU_NO_OFFSETS") && !std::getenv("LLMCPU_NO_SGEMM") &&
               !std::getenv("LLMCPU_NO_PAIRS") &&
               llmcpu::Q8RowPlan::parse_grain(std::getenv("LLMCPU_Q8_ONE_GRAIN"))==normal;
    }();
    return use;
#endif
}

inline bool valid(const Inputs &z) {
    const auto *p=z.p;
    return available() && p && p->threadpool && !p->use_ref && p->nth>1 && p->ith>=0 && p->ith<p->nth &&
           !ggml_is_numa() && !llmcpu_get_verify().flags &&
           z.at==GGML_TYPE_Q8_0 && z.bt==GGML_TYPE_Q8_0 && z.ct==GGML_TYPE_F32 &&
           z.a && z.x && z.y && !z.extra && z.n==1 && z.m%4==0 && z.m<=INT32_MAX &&
           z.m>=2LL*p->nth*normal && z.k>=16 && z.k<=max_blocks && z.lda==z.k &&
           z.ldb>=z.k && z.ldb<=INT32_MAX/34 && z.ldc>=z.m && z.ldc<=INT32_MAX/4 &&
           size_t(z.m)<=SIZE_MAX/(34*size_t(z.k)) &&
           llmcpu_use_pairs(GGML_TYPE_Q8_0,z.k*32,size_t(z.k)*34,z.m,1);
}

inline bool has_minimum(const char *x,int k) {
    for (int i=0;i<k;++i)
        if (std::memchr(x+34*i+2,0x80,32)) return true;
    return false;
}

inline void prepared_rows(int k,const char *w,size_t stride,int rows,const llmcpu_row &v,const Panel &panel) {
    const int length=rows/8;
    for (int i=0;i<length;++i) {
        alignas(64) float values[32];
        llmcpu_rows8_1(k,values,w+size_t(i)*stride,panel.bytes,size_t(length)*stride);
        for (int r=0;r<8;++r) v.output[i+r*length]=values[r];
    }
    for (int i=8*length;i<rows;++i)
        llmcpu_q8(k,v.output+i,w+size_t(i)*stride,v.input);
}

// No output or queue side effect is possible before every precondition passes.
// The caller allocates fresh automatic storage for each worker invocation.
// No cache tag, pointer comparison or retained activation survives a projection.
template<class Ticket>
bool attempt(const Inputs &z,Panel *panel,bool prepare,int grain,Ticket ticket) {
    if (!valid(z) || (prepare && !panel) || (!prepare && grain!=wide) ||
        (grain!=normal && grain!=wide) || z.m<2LL*z.p->nth*grain) return false;
    const auto *p=z.p;
    const int k=int(z.k);
    const auto *x=static_cast<const char *>(z.x);
    auto *y=static_cast<float *>(z.y);
    const size_t stride=size_t(k)*34;
    const llmcpu_row v{x,y};
    const llmcpu::Q8RowPlan plan(int(z.m),p->nth,8,grain);
    if (plan.jobs<=p->nth) return false;
    // The grain-only arm retains the original per-ticket packing. It also
    // preflights the entire activation before selecting a different schedule.
    if (prepare ? bool(llmcpu_prepare_rows512(k,panel->bytes,&v,1,128)) : has_minimum(x,k)) return false;
    for (int j=p->ith;j<plan.jobs;j=ggml_threadpool_chunk_add(p->threadpool,1)) {
        const auto s=plan[j];
        const auto *w=static_cast<const char *>(z.a)+size_t(s.first)*stride;
        const llmcpu_row column{x,y+s.first};
        if (prepare) {
            ticket(s.first);
            prepared_rows(k,w,stride,s.rows,column,*panel);
        } else {
            llmcpu_matrix_rows(GGML_TYPE_Q8_0,32*k,w,stride,s.rows,&column,1,true);
        }
    }
    return true;
}
} // namespace single62
