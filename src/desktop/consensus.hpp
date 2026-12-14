#pragma once
#include "suffix.hpp"
#include <array>
#include <cstdint>
#include <vector>

extern "C" size_t llmcpu_equal_suffix(const int32_t * a_end, const int32_t * b_end, size_t count);

namespace llmcpu {

// The search key ends with a newly sampled ID, optionally followed by
// a small neural draft. Only committed tokens may supply continuations.
// Retain every equally long match in a bounded recent sample. A vote is
// for an entire *prefix*. Independent per-column majorities can splice
// together a sequence no previous occurrence ever contained.
inline Match consensus(const std::vector<int32_t> & prompt, int32_t last,
                       const std::vector<int32_t> & guesses, size_t limit) {
    constexpr size_t window = 32, max_hits = 64;
    if (!limit || prompt.size() < 3 || guesses.size() > 7) return {};
    const auto * ids = prompt.data();
    const size_t n = prompt.size(), extra = guesses.size()+1;
    const size_t tail = std::min(n,window-extra);
    int32_t key[window];
    std::copy_n(ids+n-tail,tail,key);
    key[tail] = last;
    std::copy(guesses.begin(),guesses.end(),key+tail+1);
    const int32_t * end = key+tail+extra;
    // When adding to a neural draft require two matching committed
    // tokens, including the sampled ID, before its first proposal.
    size_t best = std::max<size_t>(2,extra+1), hits = 0;
    std::array<size_t,max_hits> starts;
    size_t pos = n-1;
    for (size_t seen = 0; seen < max_hits && pos >= best; ++seen) {
        pos = llmcpu_previous(ids,pos,end[-1]);
        if (pos < best) break;
        const size_t length = 1+llmcpu_equal_suffix(ids+pos-1,end-1,std::min(pos,tail+extra)-1);
        if (length >= best) {
            if (length > best) { best=length; hits=0; }
            starts[hits++] = pos;
        }
        --pos;
    }
    if (!hits || (best == 2 && hits < 2)) return {};
    // One example can justify a short guess. Multiple independent
    // matches buy a longer budget only while their prefixes agree.
    size_t budget = best <= 5 ? best-2 : 2*best-5;
    if (hits > 1) budget = std::max(budget,2*best-2);
    if (!guesses.empty()) {
        if (best < 4) return {};
        // Earlier neural errors make the rest of this draft worthless.
        budget = std::min<size_t>(budget,8);
    }
    const size_t count = std::min(limit,budget);
    if (hits == 1) return {starts[0],std::min(count,n-starts[0])};
    const size_t quorum = (3*hits+3)/4; // >= 75% of the original support
    size_t stop = 0;
    for (; stop < count; ++stop) {
        int32_t winner=0;
        size_t balance=0;
        for (size_t i=0; i<hits; ++i) {
            if (stop >= n-starts[i]) continue;
            const int32_t id = ids[starts[i]+stop];
            if (!balance) winner=id;
            if (winner == id) ++balance;
            else --balance;
        }
        if (!balance) break;
        size_t keep=0;
        for (size_t i=0; i<hits; ++i) {
            if (stop < n-starts[i] && ids[starts[i]+stop] == winner)
                starts[keep++] = starts[i];
        }
        if (keep < quorum) break;
        hits = keep;
    }
    return stop ? Match{starts[0],stop} : Match{};
}

// Called only for a single-sequence, greedy hybrid request. The size
// must fit both the lookup speculator and the remaining context.
inline size_t extend_neural(const std::vector<int32_t> & prompt, int32_t last,
                            std::vector<int32_t> & guesses, size_t limit) {
    if (guesses.empty() || limit <= guesses.size()) return 0;
    const auto match=consensus(prompt,last,guesses,limit-guesses.size());
    if (match.count) guesses.insert(guesses.end(),prompt.begin()+match.start,
                                  prompt.begin()+match.start+match.count);
    return match.count;
}

} // namespace llmcpu
