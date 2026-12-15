#include "lookup_budget.hpp"

static void check_lookup_budget() {
    using Budget=llmcpu::LookupBudget;
    using Tokens=Budget::Tokens;
    Budget b;
    const auto now=Budget::Clock::time_point{};
    Tokens guess;
    b.submit({4},5,guess,10,false,false,now);
    b.finish({4,5},100);
    if (b.direct!=100 || b.pending || b.choose(512,false,false)!=511) std::exit(1);
    guess={7,8,9,10,11};
    b.submit({4,5},6,guess,3,false,false,now);
    if (guess!=Tokens{7,8,9}) std::exit(1);
    b.finish({4,5,6,7},145);
    if (b.fallback.hit!=1 || b.fallback.miss!=1 ||
        b.choose(31,false,false)!=2 || b.choose(31,true,false)!=31) std::exit(1);
    const double slope=b.slope;
    b.submit({4},5,guess,3,true,false,now);
    b.finish({4,5,7,8,99},400); // checkpoint replay, two real hits
    b.finish({4,5,7,8,99},400);
    if (b.rejoined.hit!=2 || b.rejoined.miss!=1 || b.slope!=slope) std::exit(1);
    b.submit({4},5,guess,1,true,false,now);
    b.finish({4,5,7},120);
    if (guess.size()!=1 || b.rejoined.miss || b.choose(127,true,false)!=127) std::exit(1);
    b.submit({4},5,guess,0,true,true,now);
    if (!guess.empty() || b.offered) std::exit(1);
    b.finish({4,5},100);
    guess={11};
    b.submit({4,5},6,guess,-1,false,true,now);
    if (guess.size()!=1 || b.offered!=1) std::exit(1);
    b={};
    b.submit({4},5,guess,1,false,false,now);
    b.finish({4,5,99},200); // replay of the correction only, zero matches
    if (b.fallback.hit || b.fallback.miss!=1 || b.pending) std::exit(1);
    b.submit({4},5,guess,1,false,false,now);
    b.finish({4,7,11},200); // different anchor, ignore the observation
    if (b.fallback.miss!=1 || b.pending) std::exit(1);
    b={};
    b.observe(0,0,100,false,false,false);
    b.observe(5,0,450,false,false,false);
    if (b.choose(31,false,false)!=0 || b.choose(0,false,false)!=0 ||
        b.choose(511,true,true)!=511 || b.choose(7,false,false)!=0 ||
        b.choose(7,false,false)!=0 || b.choose(7,false,false)!=3) std::exit(1);
    b.observe(3,3,200,false,false,false);
    if (b.choose(127,false,false)!=127) std::exit(1);
    b.observe(0,1,500,false,false,false);
    b.observe(5,2,NAN,false,false,false);
    if (b.fallback.miss || b.direct!=100) std::exit(1);
    // Independent exhaustive check of the stopping rule, including
    // widths that tie for best expected progress per direct step.
    for (int h=1; h<120; ++h) for (int s=1; s<70; ++s) {
        Budget grid;
        grid.slope=s/87.;
        grid.fallback.hit=h/3.;
        grid.fallback.miss=1;
        const auto selected=grid.choose(511,false,false);
        const double p=(1+h/3.)/(3+h/3.);
        double alive=1, progress=1, best=1, chosen=1;
        for (size_t k=1; k<=511; ++k) {
            alive*=p;
            progress+=alive;
            const double utility=progress/(1+grid.slope*k);
            if (k==selected) chosen=utility;
            best=std::max(best,utility);
        }
        if (best-chosen>1e-11) std::exit(1);
    }
    std::puts("Lookup budget, replay, censored misses and recovery passed.");
}
