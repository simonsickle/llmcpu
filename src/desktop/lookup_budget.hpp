#pragma once
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <vector>

namespace llmcpu {

// Per-request prefix selection for greedy lookup, without a draft head.
// As in STBLarge §4.4 compare expected progress per pass, including the
// target's own token. Estimate cost and survival from this request only.
struct LookupBudget {
    using Tokens=std::vector<int32_t>;
    using Clock=std::chrono::steady_clock;
    static constexpr size_t limit=511;
    struct History {
        double hit=0, miss=0;
        int pause=0;
    } fallback, rejoined;
    double direct=0, slope=0;
    size_t position=0, offered=0;
    bool pending=false, source=false, aligned=false;
    std::array<int32_t,limit+1> sent{};
    Clock::time_point start{};

    void observe(size_t n,size_t kept,double us,bool replay,bool plan,bool exact) {
        if (n>limit || kept>n || !(us>0) || !std::isfinite(us) || (replay && kept==n)) return;
        if (!n) {
            direct=direct ? .8*direct+.2*std::clamp(us,.6*direct,1.4*direct) : us;
            return;
        }
        // A checkpoint restore includes another forward pass. Do not
        // attribute it to the marginal cost of ordinary verification.
        if (direct && !replay) {
            const double extra=std::clamp((us/direct-1)/n,.01,1.);
            slope=slope ? .75*slope+.25*extra : extra;
        }
        if (exact) return;
        auto & h=plan ? rejoined : fallback;
        // One mismatch, regardless of how much work followed it. A clean
        // probe reopens long windows instead of locking in a short cap.
        if (kept==n) { h={}; return; }
        h.hit=.5*h.hit+kept;
        h.miss=.5*h.miss+1;
    }

    size_t choose(size_t n,bool plan,bool exact) {
        n=std::min(n,limit);
        auto & h=plan ? rejoined : fallback;
        if (!n || exact || !h.miss || !slope) return n;
        if (h.pause) return --h.pause ? 0 : std::min<size_t>(3,n);
        const double p=(1+h.hit)/(2+h.hit+h.miss);
        double alive=1, progress=1, best=1;
        size_t width=0;
        for (size_t i=1; i<=n; ++i) {
            alive*=p;
            progress+=alive;
            if (progress<=best*(1+slope*i)) break;
            width=i;
            best=progress/(1+slope*i);
        }
        // Sample again after at most two weak matches. An aligned plan
        // always bypasses a pause and an empty lookup consumes none.
        if (!width) h.pause=3;
        return width;
    }

    // A normal step advances the committed prompt by anchor + accepted.
    // Replay also commits the first mismatch. Compare actual IDs so the
    // replacement cannot be counted as an accepted guess. Ignore shifts.
    void finish(const Tokens & ids,double us) {
        if (!pending) return;
        pending=false;
        if (ids.size()<=position || ids[position]!=sent[0]) return;
        const size_t added=ids.size()-position-1;
        if (added>offered) return;
        size_t k=0;
        while (k<added && ids[position+1+k]==sent[1+k]) ++k;
        if (added-k>1) return;
        observe(offered,k,us,k<added,source,aligned);
    }

    void submit(const Tokens & ids,int32_t last,Tokens & guess,int maximum,bool plan,bool exact,
                Clock::time_point now=Clock::now()) {
        finish(ids,std::chrono::duration<double,std::micro>(now-start).count());
        start=now;
        source=plan;
        aligned=exact;
        position=ids.size();
        sent[0]=last;
        offered=choose(maximum>=0 ? std::min(guess.size(),size_t(maximum)) : guess.size(),plan,exact);
        guess.resize(offered);
        std::copy(guess.begin(),guess.end(),sent.begin()+1);
        pending=true;
    }
};
} // namespace llmcpu
