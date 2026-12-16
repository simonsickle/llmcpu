#pragma once
// Linux pilot. Remember only the route masks for the preceding singleton.
// The ordinary consumer always retains access to its original mapped bytes.
#include "raw_demand.hpp"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <sys/resource.h>
#include <unistd.h>

namespace llmcpu {

struct RawRecent {
    enum Mode { disabled, observe, issue };
    static constexpr size_t stride=2880u*2880/32*17, page=4096;
    static constexpr int64_t max_us=500000;
    using Masks=std::array<uint32_t,24>;
    struct State {
        Masks mask{};
        uint64_t serial=0;
        int64_t us=-1, faults=-1, pos=-1, seq=-1;
        bool valid=false;
    };
    // A second context ever constructed in this process disables the pilot.
    // Switching submitter threads also loses history. No pointer is stored.
    static inline std::atomic<uint64_t> contexts{0};
    static uint64_t & clock_id() {
        static thread_local uint64_t id=0;
        return id;
    }
    static State & last() {
        static thread_local State cache;
        return cache;
    }
    static Mode configured() {
        static const Mode m=[] {
            const auto * s=std::getenv("LLMCPU_RAW_RECENT");
            if (!s || !raw_demand_enabled() || sysconf(_SC_PAGESIZE)!=long(page)) return disabled;
            for (const auto * k : {"LLMCPU_RAW_NEXT","LLMCPU_RAW_META","LLMCPU_RAW_READY","LLMCPU_RAW_TEAM"}) {
                const auto * v=std::getenv(k);
                if (v && std::strcmp(v,"0")) return disabled;
            }
            for (const auto * k : {"LLMCPU_PACK_DIR","LLMCPU_MX_STRIP","LLMCPU_GRAMMAR_ROWS","LLMCPU_SCREEN",
                                  "LLMCPU_SIMPLE_REQUIRED","LLMCPU_NO_PAIRS","LLMCPU_NO_MXFP4"})
                if (std::getenv(k)) return disabled;
            return !std::strcmp(s,"observe") ? observe : !std::strcmp(s,"1") ? issue : disabled;
        }();
        return m;
    }
    static void context() {
        if (configured()) contexts.fetch_add(1);
    }
    static uint64_t graph() {
        return configured() && contexts.load()==1 ? ++clock_id() : 0;
    }
    static long faults() {
        struct rusage s{};
        return getrusage(RUSAGE_SELF,&s)==0 ? s.ru_majflt : -1;
    }
    static int64_t now_us() {
        using namespace std::chrono;
        return duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count();
    }

    Mode mode=disabled;
    State next;
    bool follow=false, valid=true;
    unsigned layers=0, eligible=0, windows=0, candidates=0, bypass=0, missed=0;
    uint64_t available=0, lost=0;
    bool start(Mode requested,uint64_t id,int64_t seq,int64_t pos,int64_t time,long major) {
        if (!requested || !id || seq<0 || pos<0 || time<0 || major<0) return false;
        auto & prev=last();
        mode=requested;
        follow=prev.valid && prev.serial+1==id && prev.seq==seq && pos>0 && pos-1==prev.pos &&
               prev.faults==major && time>=prev.us && time-prev.us<=max_us;
        prev.valid=false;
        next.serial=id;
        next.seq=seq;
        next.pos=pos;
        next.us=time;
        next.faults=major;
        return true;
    }

    // select() has already checked all mapped ranges and sibling owners.
    // Also require each of the 24 layers exactly once, three equal-size
    // planes per layer and one route per active expert.
    bool record(size_t layer,const RawRuns & runs,bool layout) {
        if (!valid || !layout || layer!=layers || layer>=next.mask.size() ||
                runs.count!=3 || runs.experts!=32 || !runs.active) return valid=false;
        for (const auto & p : runs.planes)
            if (!p.address || p.stride!=stride || UINTPTR_MAX-p.address<32*stride) return valid=false;
        for (size_t i=0;i<3;++i) for (size_t j=0;j<i;++j) {
            const auto a=runs.planes[i].address, b=runs.planes[j].address;
            if ((a>b ? a-b : b-a)<32*stride) return valid=false;
        }
        unsigned count=0;
        for (unsigned e=0;e<32;++e) {
            if (runs.active[e]<0 || runs.active[e]>1) return valid=false;
            if (!runs.active[e]) continue;
            next.mask[layer]|=uint32_t(1)<<e;
            ++count;
        }
        if (count!=4) return valid=false;
        ++layers;
        return true;
    }

    // A merged run containing even one new expert keeps every original
    // check. This also keeps every demand range and its page boundaries.
    bool covered(const RawRuns & runs,uintptr_t addr,size_t bytes) const {
        if (!follow || !valid || !layers || !bytes || bytes%stride || bytes>32*stride) return false;
        for (const auto & p : runs.planes) {
            if (addr<p.address || addr-p.address>32*stride-bytes || (addr-p.address)%stride) continue;
            const size_t start=(addr-p.address)/stride, end=start+bytes/stride;
            for (size_t e=start;e<end;++e)
                if (!(last().mask[layers-1]&(uint32_t(1)<<e))) return false;
            return true;
        }
        return false;
    }

    template<class Graph,class Advise>
    bool scan(const RawRuns & runs,Graph & g,Advise advise) {
        return runs.each([&](uintptr_t addr,size_t bytes) {
            const bool warm=covered(runs,addr,bytes);
            if (warm) ++eligible;
            return raw_page_runs(addr,bytes,page,[&](uintptr_t p,size_t length,size_t payload) {
                ++windows;
                if (!warm) return advise(p,length,payload);
                ++candidates;
                available+=payload;
                if (mode==issue) {
                    g.demand+=payload;
                    ++bypass;
                    return true;
                }
                const auto before=g.hinted;
                const bool ok=advise(p,length,payload);
                if (!ok || g.hinted!=before) {
                    ++missed;
                    lost+=payload;
                }
                return ok;
            });
        });
    }

    template<class Graph>
    bool finish(const Graph & g,bool ok) {
        next.valid=ok && mode && valid && layers==24 && contexts.load()==1 && next.serial==clock_id() &&
                   g.routes==24 && g.projections==72 && g.demand==24*4*3*stride && !g.hinted && !g.fallback;
        last()=next;
        return next.valid;
    }
    void report() const {
        std::fprintf(stderr,"llmcpu raw GGUF recent mode %u follow %u keep %u layers %u runs %u windows %u"
            " candidates %u skip %u missed %u candidate_bytes %llu missed_bytes %llu\n",
            unsigned(mode),unsigned(follow),unsigned(next.valid),layers,eligible,windows,candidates,bypass,
            missed,(unsigned long long)available,(unsigned long long)lost);
    }
};
} // namespace llmcpu
