#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

struct llama_context;
extern "C" void llmcpu_recent_pages(int, int32_t *, const float *);
extern "C" float llmcpu_score_gap(int, const float *);
float llmcpu_recent_gap();
void llmcpu_recent_begin(llama_context * target);
void llmcpu_recent_observe(llama_context * ctx, int index);
void llmcpu_recent_publish(const std::vector<int32_t> * prompt, int32_t last, bool eligible);

namespace llmcpu {
struct RecentRows {
    int vocab=0, keep=0, observations=0;
    // The prefix and last 512 rows are implicit. A repacked Q4_0
    // projection can only access complete tiles of eight neighbors.
    std::vector<int> single, tiled;

    const std::vector<int> & selected(int group) const {
        return group==1 ? single : tiled;
    }
    int count(int group) const {
        return (keep+512)/group+int(selected(group).size());
    }
    int row(int i, int group) const {
        if (i<keep/group) return i*group;
        i-=keep/group;
        const auto & ids=selected(group);
        if (i<int(ids.size())) return ids[i];
        return vocab-512+(i-int(ids.size()))*group;
    }
};

// Keep only candidates that may serve a later draft in this same request.
// Use scores actually computed by the target. With bounded greedy
// scoring many rows may be absent. A collision, a tie or a missing row
// can affect draft recall but cannot accept a token.
struct RecentHistory {
    static constexpr int cols=1024, picks=192, rounds=16, words=2048;
    using Page=std::array<int32_t,cols>;
    std::array<std::array<int,picks>,rounds> history{};
    int vocab=0, keep=0, used=0, cursor=0;

    bool reset(int n, int prefix, bool raw=false) {
        *this={};
        if (n<2*cols || n>cols*cols || (!raw && n%8) || prefix<0 || prefix%8 ||
            prefix>n-512-cols) return false;
        vocab=n;
        keep=prefix;
        return true;
    }

    static int32_t key(float score, int page) {
        int32_t bits;
        std::memcpy(&bits,&score,4);
        return ((bits^(bits<0 ? INT32_MAX : 0))&-cols)|page;
    }

    void collect(const float * scores, Page & winners) const {
        winners.fill(INT32_MIN);
        const int n=vocab-keep-512;
        llmcpu_recent_pages(n/cols,winners.data(),scores+keep);
        for (int i=n/cols*cols; i<n; ++i) {
            auto & best=winners[i%cols];
            best=std::max(best,key(scores[keep+i],i/cols));
        }
    }

    void observe(const float * scores, float floor=-std::numeric_limits<float>::infinity()) {
        if (!vocab || !scores) return;
        alignas(64) Page winners;
        collect(scores,winners);
        // A soft cap can fall inside a key bucket. Resolve its ties
        // before the top-k selection, so empty columns cannot crowd
        // out a surviving winner. Exactly aligned caps (and -inf)
        // are already at the upper boundary of their bucket.
        const auto lower=key(floor,cols-1);
        int32_t bits;
        std::memcpy(&bits,&floor,4);
        if (bits&(cols-1)) for (int i=0; i<cols; ++i) {
            auto & winner=winners[i];
            if ((winner|(cols-1))==lower && !(scores[keep+i+(winner&(cols-1))*cols]>floor))
                winner=INT32_MIN;
        }
        // Include the column in the low half of the ordering key to
        // break all ties deterministically across C++ implementations.
        std::array<uint64_t,cols> ordered;
        for (int i=0; i<cols; ++i)
            ordered[i]=(uint64_t(uint32_t(winners[i])^0x80000000u)<<10)|i;
        std::nth_element(ordered.begin(),ordered.begin()+picks,ordered.end(),
                         [](auto a, auto b){return a>b;});
        // A column with no retained scores still picks a page. Reject
        // those IDs using the keys already in cache.
        const auto exclude=(bits&(cols-1)) ? key(floor,0)-1 : lower;
        const auto upper=key( std::numeric_limits<float>::infinity(),0);
        for (int i=0; i<picks; ++i) {
            const auto winner=winners[ordered[i]&(cols-1)];
            const int id=keep+int(ordered[i]&(cols*cols-1));
            history[cursor][i]=winner>exclude && winner<upper ? id : -1;
        }
        used=std::min(used+1,rounds);
        cursor=(cursor+1)%rounds;
    }

    RecentRows build(const std::vector<int32_t> & context, int32_t last) const {
        RecentRows out;
        if (!vocab) return out;
        out.vocab=vocab;
        out.keep=keep;
        out.observations=used;
        auto & ids=out.single;
        ids.reserve(used*picks+std::min<size_t>(words,context.size())+1);
        auto add=[&](int id) {
            if (id>=keep && id<vocab-512) ids.push_back(id);
        };
        add(last);
        for (auto i=context.end()-std::min<size_t>(words,context.size()); i!=context.end(); ++i) add(*i);
        for (int j=0; j<used; ++j) for (int id : history[j]) add(id);
        std::sort(ids.begin(),ids.end());
        ids.erase(std::unique(ids.begin(),ids.end()),ids.end());
        // Inkling has a partial final page and a non-tiled Q6_K head.
        // Never make the last 512 control slots straddle a packed tile.
        if (vocab%8) return out;
        for (int id : ids) if (out.tiled.empty() || out.tiled.back()!=(id&~7))
            out.tiled.push_back(id&~7);
        return out;
    }
};
} // namespace llmcpu
