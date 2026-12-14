#pragma once
#include "llama.h"
#include "draft_budget.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace llmcpu {

// Estimate the probability of a *prefix*, not just its last token. The
// common drafter already has the top ten logits. The product is a proxy
// for agreement with a different model, never an acceptance criterion.
inline float top_mass(const llama_token_data_array & top) {
    if (!top.size || !std::isfinite(top.data[0].logit)) return 1.f;
    float sum = 1.f;
    for (size_t i=1; i<std::min<size_t>(10, top.size); ++i) {
        const float diff = top.data[i].logit - top.data[0].logit;
        if (std::isnan(diff) || diff > 0) return 1.f;
        sum += std::exp(diff);
    }
    return 1.f / sum;
}

// One request, one active sequence. Debit a rejected proposal by its
// observed time in units of direct decode steps. The bonus token also
// counts as progress. Two direct steps establish the local time scale.
// A pause still feeds each committed state to the drafter's KV cache.
struct DraftCost {
    double direct = 0, debt = 0;
    int samples = 0, attempts = 0, pause = 0, backoff = 0, streak = 0;

    void observe_direct(double us) {
        if (!(us > 0)) return;
        if (samples < 2) direct = samples == 0 ? us : std::min(direct, us);
        else direct += .2*(std::clamp(us, direct*.65, direct*1.35)-direct);
        ++samples;
    }
    void observe_draft(double us, int accepted, bool margin=false) {
        if (direct <= 0 || !(us > 0) || accepted < 0) return;
        const double loss = std::clamp(us/direct - (1+accepted), -3., 2.);
        debt = std::max(-2., .8*debt + loss);
        if (loss < -.5) backoff = 0;
        ++attempts;
        // Stop a losing run sooner if the direct target can tell us
        // when to try again. Debit the whole interval in direct tokens.
        if (margin ? (debt>=1. || (attempts>=2 && debt>=.5)) : (attempts>=3 && debt>=1.25)) {
            pause = (margin ? 8 : 5) << backoff;
            backoff = std::min(backoff+1, margin ? 3 : 2);
            attempts = 0;
            debt = 0;
        }
    }
    bool skip(bool margin=false, float gap=-1.f) {
        if (samples < 2) return true;
        if (!pause) return false;
        // Three consecutive decisive direct steps can end a pause
        // early. Never use a gap as evidence of an accepted guess.
        if (margin) {
            streak=gap>=2.f && std::isfinite(gap) ? streak+1 : 0;
            if (streak>=3) {
                streak=pause=0;
                return false;
            }
        }
        if (!--pause) streak=0;
        return true;
    }
};

struct DraftWindow {
    using Clock = std::chrono::steady_clock;
    using Us = std::chrono::duration<double, std::micro>;
    float threshold = 0.f;
    bool trace = false, adaptive = false, margin = false, block = false, trim = false, abstained = false;
    float mass = 1.f;
    int proposed = 0, accepted = -1;
    enum class Step { none, direct, neural };
    Step previous = Step::none;
    DraftCost cost;
    DraftBudget budget;
    int max_guesses=DraftBudget::limit;
    Clock::time_point start, ready;

    bool configure_budget(int code) {
        // Preserve the original two-digit model/count encoding.
        const int base=code>=100 ? 100 : 10;
        const int which=code/base, count=code%base;
        if (which<1 || which>3 || count<1 || ((base==100)!=(count>7))) return false;
        const auto model=static_cast<DraftBudget::Model>(which);
        if (count>DraftBudget::capacity(model)) return false;
        budget.reset(model);
        max_guesses=count;
        return true;
    }
    void reset() {
        previous = Step::none;
        abstained = false;
        cost = {};
        budget.reset(budget.model);
        accepted = -1;
        proposed = 0;
    }
    void begin() {
        mass = 1.f;
        if (trace || adaptive || budget.model) {
            const auto now = Clock::now();
            if (previous != Step::none) {
                const auto elapsed = Us(now-start).count();
                if (previous == Step::direct) cost.observe_direct(elapsed);
                else if (proposed) cost.observe_draft(elapsed, accepted, margin);
                else if (abstained) {
                    cost.observe_draft(elapsed,0,margin);
                    if (trim) budget.observe_time(0,budget.used,Us(ready-start).count(),Us(now-ready).count());
                }
            }
            start = now;
        }
        budget.begin();
        previous = Step::none;
        abstained = false;
        proposed = 0;
        accepted = -1;
    }
    bool skip(float gap=-1.f) {
        if (!adaptive) {
            if (budget.model) previous=Step::neural;
            return false;
        }
        const bool defer = cost.skip(margin,gap);
        if (margin && std::getenv("LLMCPU_TRACE"))
            std::fprintf(stderr,"llmcpu draft margin %d %d %d\n",int(defer),cost.pause,cost.streak);
        previous = defer ? Step::direct : Step::neural;
        if (trace) std::fprintf(stderr, "llmcpu adaptive %d %.0f %.3f %d\n",
                                int(defer), cost.direct, cost.debt, cost.pause);
        return defer;
    }
    bool done(const llama_token_data_array & top, int count, int minimum, int limit) {
        if (!threshold && !trace && !budget.model) return false;
        const float p=top_mass(top);
        mass *= p;
        if (budget.model && previous==Step::neural) {
            const int cap=limit>0 ? std::min(limit,max_guesses) : max_guesses;
            const bool stop=budget.stop(p,count,minimum,cap,block,trim);
            if (count==8) {
                static const bool long_run=[] {
                    if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr,"llmcpu MTP passed seven\n");
                    return true;
                }();
                (void)long_run;
            }
            static const bool active=[] {
                if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr,"llmcpu draft cost window\n");
                return true;
            }();
            (void)active;
            return stop;
        }
        if (threshold <= 0 || count < minimum) return false;
        return (limit > 0 && count >= limit) || mass < threshold;
    }
    int trim_mtp(int count,int minimum) {
        if (!trim || previous!=Step::neural || !count || budget.used!=count) return count;
        ready=Clock::now();
        const int keep=budget.best_mtp(count,minimum,Us(ready-start).count());
        abstained=keep==0;
        if (std::getenv("LLMCPU_TRACE"))
            std::fprintf(stderr,"llmcpu MTP prefix %d %d\n",count,keep);
        return keep;
    }
    int trim_block(int count,int minimum) {
        if (!block || previous!=Step::neural || !count || budget.used!=count) return count;
        const int keep=budget.best_prefix(count,minimum);
        abstained=keep==0;
        if (std::getenv("LLMCPU_TRACE"))
            std::fprintf(stderr,"llmcpu block prefix %d %d\n",count,keep);
        return keep;
    }
    void submit(int n) {
        proposed = n;
        if (trace || budget.model) ready = Clock::now();
    }
    void accept(int kept) {
        accepted = kept;
        if ((!trace && !budget.model) || !proposed) return;
        const auto now = Clock::now();
        if (budget.model && previous==Step::neural) {
            budget.observe(proposed,kept,Us(ready-start).count(),Us(now-ready).count(),trim);
        }
        if (!trace) return;
        std::fprintf(stderr, "llmcpu window %d %d %.6f %.0f %.0f\n", proposed, kept, mass,
                     Us(ready-start).count(), Us(now-ready).count());
    }
};

// The desktop server uses one slot. Other configurations never enter
// this path. No history, tokens, timing data or decisions cross prompts.
inline DraftWindow & window() {
    static thread_local DraftWindow w = [] {
        DraftWindow state;
        state.trace = std::getenv("LLMCPU_TRACE_DRAFT") != nullptr;
        const auto * adaptive=std::getenv("LLMCPU_DRAFT_ADAPTIVE");
        state.adaptive = adaptive!=nullptr;
        state.margin = adaptive && adaptive[0]=='2' && !adaptive[1] && std::getenv("LLMCPU_DRAFT_RECENT");
        if (const auto * value=std::getenv("LLMCPU_DRAFT_BUDGET")) {
            if (state.configure_budget(std::atoi(value))) {
                if (state.max_guesses>7 && std::getenv("LLMCPU_TRACE"))
                    std::fprintf(stderr,"llmcpu MTP cost cap %d\n",state.max_guesses);
                const char * trim=std::getenv("LLMCPU_DRAFT_TRIM");
                state.trim=state.budget.model!=DraftBudget::inkling && trim && trim[0]=='1' && !trim[1];
                const char * block=std::getenv("LLMCPU_DRAFT_BLOCK");
                state.block=state.budget.model==DraftBudget::inkling && block && block[0]=='1' && !block[1];
            }
        }
        if (state.adaptive && std::getenv("LLMCPU_TRACE"))
            std::fprintf(stderr, "llmcpu adaptive neural draft\n");
        if (const char * value = std::getenv("LLMCPU_DRAFT_JOINT")) {
            const int points = std::atoi(value);
            if (points > 0 && points <= 1000) {
                state.threshold = points / 1000.f;
                if (std::getenv("LLMCPU_TRACE"))
                    std::fprintf(stderr, "llmcpu draft joint %d\n", points);
            }
        }
        return state;
    }();
    return w;
}
} // namespace llmcpu
