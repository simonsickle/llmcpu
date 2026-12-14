#pragma once
#include "ggml.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>

extern "C" int llmcpu_last_max(int,const float *);
extern "C" bool llmcpu_vnni();

namespace llmcpu {

// Set only while building the Markov graph for a single, permanently
// greedy drafter. Its context never reuses that graph for sampled draws.
inline thread_local int spark_chain=0;
struct SparkScope {
    int saved;
    explicit SparkScope(bool greedy):saved(spark_chain) {
        const char * mode=std::getenv("LLMCPU_DSPARK_CHAIN");
        spark_chain=!greedy || !mode || !llmcpu_vnni() ? 0 :
            !std::strcmp(mode,"1") ? 1 : !std::strcmp(mode,"check") ? 2 : 0;
    }
    ~SparkScope() { spark_chain=saved; }
};

inline void spark_winner(ggml_tensor * dst,int ith,int,void *) {
    if (ith) return;
    const auto * col=dst->src[0];
    const int n=int(col->ne[0]);
    const auto * scores=static_cast<const float *>(col->data);
    int id=llmcpu_last_max(n,scores);
    if (id<0) {
        // Match the pinned scalar MAX update exactly for unordered
        // inputs, including the choice of the latest equal value.
        float best=-std::numeric_limits<float>::infinity();
        id=0;
        for (int j=0; j<n; ++j) {
            best=best>scores[j] ? best : scores[j];
            if (best==scores[j]) id=j;
        }
    }
    if (dst->src[1]) {
        const auto original=*static_cast<const int32_t *>(dst->src[1]->data);
        GGML_ASSERT(id==original);
        id=original;
        if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr,"llmcpu DSpark transition checked %d\n",n);
    } else {
        static const bool logged=[] {
            if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr,"llmcpu DSpark greedy AVX2\n");
            return true;
        }();
        (void)logged;
    }
    *static_cast<int32_t *>(dst->data)=id;
}

inline ggml_tensor * spark_next(ggml_context * ctx,ggml_tensor * col,ggml_tensor * original) {
    GGML_ASSERT(ggml_is_vector(col) && ggml_is_contiguous(col) && col->type==GGML_TYPE_F32);
    GGML_ASSERT(!original || (original->type==GGML_TYPE_I32 && ggml_nelements(original)==1));
    ggml_tensor * src[]={col,original};
    return ggml_custom_4d(ctx,GGML_TYPE_I32,1,1,1,1,src,original ? 2 : 1,spark_winner,1,nullptr);
}
} // namespace llmcpu
