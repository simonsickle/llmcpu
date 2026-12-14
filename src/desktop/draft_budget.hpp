#pragma once
#include <algorithm>
#include <array>
#include <cmath>

namespace llmcpu {

// One request only. All estimates affect suggestions, never acceptance.
// Time is in microseconds. The priors approximate the observed shape on
// the reference desktop, including the anchor and verification overhead.
struct DraftBudget {
    enum Model { off=0, qwen4=1, qwen38=2, inkling=3 };
    static constexpr int block_limit=7, limit=15;
    // The block head is trained for at most seven guesses. MTP can
    // keep stepping, but each additional proposal costs a draft pass.
    static constexpr int capacity(Model which) {
        return which==inkling ? block_limit : which==off ? 0 : limit;
    }
    struct Evidence {
        int hits=0, seen=0;
        void add(bool yes) { hits+=int(yes); ++seen; }
        double estimate(double prior,double weight) const {
            return (hits+weight*prior)/(seen+weight);
        }
    };
    Model model=off;
    std::array<Evidence,8> confidence{};
    std::array<Evidence,limit> position{};
    std::array<int,limit> buckets{};
    std::array<double,limit+1> reward{1.};
    double prefix=1., progress=1., scale=1., draft=0.;
    int used=0, samples=0;

    void reset(Model which) {
        *this={};
        model=which;
        draft=which==inkling ? 18200. : which==qwen38 ? 6500. : 4900.;
    }
    void begin() {
        prefix=progress=1.;
        used=0;
        reward[0]=1.;
    }
    double verification(int n) const {
        // Anchor alone, then 1..7 guesses. Four-input tiles mean marginal
        // cost need not increase monotonically. The second half is a
        // prior extrapolated from 8- and 16-position verification.
        static constexpr int ms[3][16]={
            {47,60,72,80,89,96,106,116,126,135,144,152,163,171,179,186},
            {205,236,258,266,291,313,340,365,390,412,433,452,476,498,518,533},
            {54,82,95,116,129,145,157,170}
        };
        return ms[model-1][n]*1000.;
    }
    double cost(int n) const {
        // DSpark already paid for the block when scoring its first ID.
        return scale*verification(n)+draft*(model==inkling ? 1 : n);
    }
    // Once a guess exists, discarding it saves verification but none of
    // the work already spent drafting. Include that same elapsed time
    // in every denominator. The target always supplies the anchor.
    int best_mtp(int count,int minimum,double paid) const {
        if ((model!=qwen4 && model!=qwen38) || count<=0 || count>limit ||
            count!=used || minimum>count || !(paid>=0) || !std::isfinite(paid)) return count;
        int best=std::max(0,minimum);
        for (int j=best+1; j<=count; ++j) {
            if (reward[j]*(paid+scale*verification(best)) >
                reward[best]*(paid+scale*verification(j))) best=j;
        }
        return best;
    }
    bool stop(double mass, int n, int minimum, int cap, bool block=false, bool trim=false) {
        if (model==off || n!=used+1 || n>capacity(model) || n<=0 || !(mass>=0 && mass<=1)) return false;
        const int bucket=std::min(7,int(8*mass));
        buckets[used++]=bucket;
        const double calibrated=confidence[bucket].estimate(.025+.95*mass,8.);
        prefix*=calibrated;
        progress+=prefix;
        reward[n]=progress;
        if (n<minimum) return false;
        cap=cap>0 ? std::min(cap,capacity(model)) : capacity(model);
        if (n>=cap) return true;
        if (block && model==inkling) return false;

        // Explore *all* longer lengths. One costly position may lead to
        // a much cheaper tile boundary. Compare expected committed tokens
        // per microsecond by cross multiplication, with no divide.
        double next=prefix, projected=progress;
        const int best=trim ? best_mtp(n,minimum,n*draft) : n;
        const double now=best==n ? cost(n) : scale*verification(best)+n*draft;
        for (int j=n+1; j<=cap; ++j) {
            // A clean run of seven is informative about the next token.
            // Retain the short-window prior for the first tile. Beyond
            // it, borrow only confidence observed within this request.
            const double prior=j<=block_limit ? .72-.022*(j-1) : .55+.36*prefix;
            const double base=position[j-1].estimate(prior,6.);
            // Use the current margin as weak short-range evidence,
            // tapering its contribution with distance.
            const double alpha=.5/(j-n);
            next*=base+alpha*(calibrated-base);
            projected+=next;
            if (projected*now>reward[best]*cost(j)) return false;
        }
        return true;
    }
    // The whole DSpark graph ran before the first confidence arrived.
    // We can now score *every* measured prefix with the same block cost.
    // The zero-length choice still pays for the graph and one target
    // token. Prefer the shorter wait on a tie. Ignore unscored samples.
    int best_prefix(int count,int minimum) const {
        if (model!=inkling || count<1 || count>block_limit || count!=used || minimum>count) return count;
        int best=std::max(0,minimum);
        for (int j=best+1; j<=count; ++j) {
            if (reward[j]*cost(best)>reward[best]*cost(j)) best=j;
        }
        return best;
    }
    void observe(int offered, int accepted, double draft_us, double target_us, bool trimmed=false) {
        if (model==off || offered<=0 || offered>used || accepted<0 || accepted>offered) return;
        // After the first rejection, no later token was tested on its
        // committed prefix. It is censored data, not a negative example.
        for (int j=0; j<std::min(offered,accepted+1); ++j) {
            confidence[buckets[j]].add(j<accepted);
            position[j].add(j<accepted);
        }
        observe_time(offered,trimmed ? used : offered,draft_us,target_us);
    }
    void observe_time(int offered,int made,double draft_us,double target_us) {
        if (model==off || offered<0 || offered>made || made<=0 || made>capacity(model) ||
            !(draft_us>0 && target_us>0) || !std::isfinite(draft_us) || !std::isfinite(target_us)) return;
        const double gain=samples<3 ? .45 : .16;
        const double per=draft_us/(model==inkling ? 1 : made);
        draft+=gain*(std::clamp(per,.4*draft,1.8*draft)-draft);
        const double ratio=target_us/verification(offered);
        scale+=gain*(std::clamp(ratio,.7*scale,1.3*scale)-scale);
        ++samples;
    }
};

} // namespace llmcpu
