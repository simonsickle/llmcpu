// Real route masks, synthetic addresses and page states. No weight access.
#include "raw_recent.hpp"
#include <array>
#include <cassert>
#include <cstdint>
#include <iostream>

using Recent=llmcpu::RawRecent;
using Runs=llmcpu::RawRuns;
using Counts=std::array<int64_t,32>;
struct Graph {
    uint64_t routes=0, projections=0, demand=0, hinted=0, fallback=0;
};
static constexpr uint64_t token_bytes=24*4*3*Recent::stride;

static Runs ranges(Counts & counts,uint32_t mask,unsigned skew) {
    for (unsigned i=0;i<32;++i) counts[i]=(mask>>i)&1;
    Runs r(counts.data(),32);
    for (unsigned i=0;i<3;++i)
        r.planes[i]={uintptr_t(i+1)*(1u<<28)+skew+352*i,Recent::stride};
    r.count=3;
    return r;
}

static void controls() {
    static_assert(token_bytes==1269043200);
    assert(Recent::now_us()>=0 && Recent::faults()>=0);
    auto seed=[] {
        Recent::State s;
        s.mask.fill(0x8000000b);
        s.serial=9; s.seq=3; s.pos=22; s.us=100; s.faults=7; s.valid=true;
        Recent::last()=s;
    };
    for (unsigned i=0;i<8;++i) {
        seed();
        Recent r;
        if (i==6) Recent::last().valid=false;
        assert(r.start(Recent::observe,i==1 ? 11 : 10,i==2 ? 4 : 3,i==3 ? 0 : 23,
                       i==4 ? 500101 : i==7 ? 99 : 500100,i==5 ? 8 : 7));
        assert(r.follow==(i==0));
        assert(!Recent::last().valid);
    }
    for (unsigned i=0;i<11;++i) {
        Recent r;
        Counts counts{};
        auto run=ranges(counts,0x8000000b,0);
        if (i==1) run.planes[1].stride--;
        if (i==2) run.count=2;
        if (i==3) run.planes[1]=run.planes[0];
        if (i==4) run.planes[0].address=UINTPTR_MAX-99;
        if (i==5) counts[31]=0;
        if (i==6) counts[3]=2;
        if (i==7) counts[10]=-1;
        if (i==8) run.experts=31;
        if (i==9) run.active=nullptr;
        assert(!r.record(i==10 ? 2 : 0,run,i!=0));
        assert(!r.valid);
    }
    for (unsigned i=0;i<8;++i) {
        Recent r;
        Recent::clock_id()=10;
        seed();
        assert(r.start(Recent::observe,10,3,23,200,7));
        assert(r.follow);
        Graph g{24,72,token_bytes,0,0};
        r.layers=24;
        if (i==1) r.layers--;
        if (i==2) g.projections--;
        if (i==3) g.demand--;
        if (i==4) ++g.fallback;
        if (i==5) ++g.hinted;
        if (i==6) ++Recent::clock_id();
        if (i==7) r.valid=false;
        assert(!r.finish(g,i!=0));
        assert(!Recent::last().valid);
    }
    for (auto mode : {Recent::observe,Recent::issue}) {
        seed();
        Recent r;
        assert(r.start(mode,10,3,23,200,7));
        assert(r.follow);
        Counts counts{};
        // Expert 2 is new. Its entire merged run (0,1,2) must be checked.
        auto run=ranges(counts,0x80000007,4095);
        assert(r.record(0,run,true));
        Graph g;
        auto cold=[&](uintptr_t,size_t,size_t payload) {
            g.demand+=payload;
            g.hinted+=payload;
            return true;
        };
        assert(r.scan(run,g,cold));
        assert(g.demand==12*Recent::stride && r.available==3*Recent::stride && r.eligible==3);
        if (mode==Recent::observe) {
            assert(g.hinted==g.demand && r.missed==r.candidates && r.lost==r.available && !r.bypass);
        } else {
            assert(g.hinted==g.demand-r.available && r.bypass==r.candidates && !r.missed);
        }
        assert(!r.finish(g,true));
    }
    Recent::last()={};
}

int main(int argc,char ** argv) {
    assert(argc==3);
    const auto mode=Recent::configured();
    assert(std::strtoul(argv[1],nullptr,10)==unsigned(mode));
    assert(!Recent::graph());
    Recent::context();
    if (!mode) {
        assert(!Recent::graph());
        return 0;
    }
    controls();
    const auto skew=unsigned(std::strtoul(argv[2],nullptr,10));
    uint64_t covered=0,candidates=0,windows=0,total=0,checked=0,skipped=0;
    for (unsigned pos=0;pos<64;++pos) {
        Recent r;
        const auto id=Recent::graph();
        assert(r.start(mode,id,0,pos,100000*pos,0));
        assert(r.follow==(pos>0));
        Graph g;
        for (unsigned l=0;l<24;++l) {
            uint32_t mask=0;
            std::cin >> std::hex >> mask;
            assert(std::cin);
            Counts counts{};
            auto run=ranges(counts,mask,skew);
            assert(r.record(l,run,true));
            auto warm=[&](uintptr_t a,size_t n,size_t payload) {
                assert(a%4096==0 && payload && payload<=n && n<=(2u<<20));
                g.demand+=payload;
                ++checked;
                return true;
            };
            assert(r.scan(run,g,warm));
            ++g.routes;
            g.projections+=3;
        }
        assert(r.finish(g,true));
        assert(!r.lost && !r.missed);
        assert(r.bypass==(mode==Recent::issue ? r.candidates : 0));
        total+=g.demand; covered+=r.available; candidates+=r.candidates;
        skipped+=r.bypass; windows+=r.windows;
    }
    assert(total==64*token_bytes && checked+skipped==windows);
    std::cout<<total<<" "<<covered<<" "<<windows<<" "<<candidates<<" "<<checked<<" "<<skipped<<"\n";
    Recent::context();
    assert(!Recent::graph());
}
