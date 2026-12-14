// A grammar can reject the highest raw score. Select a small set that
// contains the whole upper level set, including cutoff ties. Only the
// original grammar decides legality. Never change the parser here.
#pragma once
#include "llama.h"
#include <cmath>
#include <cstdint>

extern "C" int llmcpu_legal_candidates(int n, const float *, int32_t *, float * cutoff);

namespace llmcpu {
struct LegalChoice {
    llama_token id = LLAMA_TOKEN_NULL;
    int checked = 0;
};

template<class Filter>
inline LegalChoice legal_choice(int n, const float * scores, Filter filter) {
    if (!scores || n<32 || n>1048576) return {};
    const int body=n&~31;
    int32_t ids[256+31];
    float cutoff;
    int count=llmcpu_legal_candidates(body,scores,ids,&cutoff);
    if (count<0 || !std::isfinite(cutoff)) return {};
    // Inkling has a partial last vector. The cutoff is valid for it too
    // as long as we include every extra score at or above that value.
    for (int i=body; i<n; ++i)
        if (!(scores[i]<cutoff)) ids[count++]=i;
    if (!count) return {};
    llama_token_data data[256+31];
    for (int j=0; j<count; ++j) {
        const int id=ids[j];
        if (!std::isfinite(scores[id])) return {};
        data[j]={id,scores[id],0.f};
    }
    llama_token_data_array list{data,size_t(count),-1,false};
    filter(list);
    if (list.data!=data || list.size!=size_t(count)) return {};
    int best=-1;
    bool tie=false;
    for (int j=0; j<count; ++j) {
        const auto & d=data[j];
        if (d.logit==-INFINITY) continue;
        // Checking a grammar may only remove rows.
        if (d.id!=ids[j] || d.logit!=scores[d.id]) return {};
        if (best<0 || d.logit>data[best].logit) {
            best=j;
            tie=false;
        } else if (d.logit==data[best].logit) {
            tie=true;
        }
    }
    // Every omitted score is strictly below cutoff. Any surviving
    // winner, even one exactly on the threshold, is therefore certified.
    return {best<0 || tie ? LLAMA_TOKEN_NULL : data[best].id,count};
}
} // namespace llmcpu
