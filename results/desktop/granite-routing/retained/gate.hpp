#pragma once
#include "cpu.hpp"
#include "ggml-cpu.h"
#include "rows.h"
#include <cstdint>
#include <cstdlib>
#include <cstring>

#ifndef LLMCPU_TEST_AVX2_ONLY
extern "C" void llmcpu_q6_fixed512(int rows,float * dst,const void * weights,const void * activation);
#endif

namespace retained {
inline bool eligible(ggml_type type,int64_t width,size_t stride,int64_t rows,int64_t count) {
#ifdef LLMCPU_TEST_AVX2_ONLY
    (void)type; (void)width; (void)stride; (void)rows; (void)count;
    return false;
#else
    if (type!=GGML_TYPE_Q6_K || width!=512 || stride!=420 || count!=1 ||
        rows<4 || rows>INT32_MAX || size_t(rows)>SIZE_MAX/stride) return false;
    static const bool use=[] {
        auto * opt=std::getenv("LLMCPU_Q6_RETAIN");
        auto * stock=std::getenv("LLMCPU_STOCK");
        return opt && !std::strcmp(opt,"1") && (!stock || std::strcmp(stock,"1")) &&
            !std::getenv("LLMCPU_NO_PAIRS") && !std::getenv("LLMCPU_NO_Q6_PAIR") &&
            llmcpu_avx512() && llmcpu_vnni();
    }();
    return use;
#endif
}

inline bool compute(ggml_type type,int64_t width,const char * weights,size_t stride,
                    int64_t rows,const llmcpu_row * vec,int count) {
    if (!weights || !vec || !vec->input || !vec->output ||
        !eligible(type,width,stride,rows,count)) return false;
#ifndef LLMCPU_TEST_AVX2_ONLY
    const int n=int(rows)&~3;
    llmcpu_q6_fixed512(n,vec->output,weights,vec->input);
    if (n<rows) {
        const auto dot=ggml_get_type_traits_cpu(GGML_TYPE_Q6_K)->vec_dot;
        for (int64_t i=n;i<rows;++i)
            dot(512,vec->output+i,0,weights+i*stride,0,vec->input,0,1);
    }
    return true;
#else
    return false;
#endif
}
} // namespace retained
