// Simulated page residency, actual serial and cooperative window selection.
// No weight memory is accessed. The pool synchronizes three native threads.
#include "raw_team.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <numeric>
#include <pthread.h>
#include <thread>
#include <tuple>
#include <vector>

struct ggml_threadpool {
    pthread_barrier_t barrier;
    std::atomic<unsigned> arrivals{0};
};

namespace {
using Queue=llmcpu::RawTeamQueue;
using Group=llmcpu::RawTeamGroup;
using Counts=std::array<int64_t,32>;
using Window=std::tuple<uintptr_t,size_t,size_t>;
constexpr size_t stride=4406400, page=4096;
thread_local int lane=0;

void require(bool ok,int line) {
    if (!ok) { std::fprintf(stderr,"Check failed on worker %d at line %d\n",lane,line); std::abort(); }
}
#define CHECK(expr) require(bool(expr),__LINE__)

void wait_all(ggml_threadpool * pool) {
    ++pool->arrivals;
    int result=pthread_barrier_wait(&pool->barrier);
    CHECK(result==0 || result==PTHREAD_BARRIER_SERIAL_THREAD);
}

llmcpu::RawRuns planes(const Counts & counts,int layer,int skew,int first) {
    llmcpu::RawRuns runs(counts.data(),counts.size());
    for (int i : {first,1-first,2}) {
        uintptr_t base=uintptr_t(4*layer+i+1)<<28;
        runs.planes[runs.count++]={base+skew,stride};
    }
    return runs;
}

void reject(const llmcpu::RawRuns & runs,size_t step=page) {
    Queue q;
    CHECK(!q.prepare(runs,step) && q.size()==0);
    for (int i=0;i<3;++i) q.run(i,[](uintptr_t,size_t,size_t){ CHECK(false); return -1; });
    CHECK(q.totals().windows==0);
}

void guards() {
    Counts c{};
    c.fill(1);
    auto runs=planes(c,0,0,0);
    reject(runs,8192);
    for (int i=0;i<8;++i) {
        auto bad=runs;
        switch (i) {
            case 0: bad.count=2; break;
            case 1: bad.experts=31; break;
            case 2: bad.active=nullptr; break;
            case 3: bad.planes[2].stride++; break;
            case 4: bad.planes[1].address=0; break;
            case 5: bad.planes[2].address=UINTPTR_MAX-stride; break;
            case 6: bad.planes[1]=bad.planes[0]; break;
            case 7: bad.planes[2].address=bad.planes[1].address+32*stride-1; break;
        }
        reject(bad);
    }
    for (int v : {-1,65}) { c.back()=v; reject(runs); }
    c.fill(0);
    reject(runs);
    std::fill_n(c.begin(),15,1);
    reject(runs);
}

int verdict(const Window & item,int state) {
    uintptr_t addr=std::get<0>(item);
    if (state<2) return state; // warm or cold
    return (addr/page+addr/(2u<<20))%7<3;
}

struct Summary { unsigned cases=0, probes=0, advice=0; };
Summary stats;

void replay(const llmcpu::RawRuns & runs,int state,int fail=-1) {
    std::vector<Window> serial;
    CHECK(runs.each([&](uintptr_t start,size_t length) {
        return llmcpu::raw_page_runs(start,length,page,[&](uintptr_t a,size_t n,size_t b) {
            serial.emplace_back(a,n,b);
            return true;
        });
    }));
    Queue q;
    CHECK(q.prepare(runs,page) && q.size()==serial.size());
    CHECK(!q.prepare(runs,page) && q.size()==serial.size());
    for (int i : {-1,3}) q.run(i,[](uintptr_t,size_t,size_t){ CHECK(false); return -1; });
    std::array<std::vector<Window>,3> records;
    ggml_threadpool pool;
    CHECK(pthread_barrier_init(&pool.barrier,nullptr,3)==0);
    alignas(void *) char mailbox[sizeof(void *)]{};
    Group owner(mailbox,&pool,wait_all);
    auto run=[&](int worker) {
        CHECK(worker==lane && Group::current==(worker ? nullptr : &owner));
        q.run(worker,[&](uintptr_t addr,size_t bytes,size_t payload) {
            auto & list=records[worker];
            list.emplace_back(addr,bytes,payload);
            if (list.size()==1) std::this_thread::yield();
            if (fail>=0 && (fail==3 || worker==fail) && list.size()==1) return -1;
            return verdict(list.back(),state);
        });
    };
    auto helper=[&](int worker) {
        lane=worker;
        Group g(mailbox,&pool,wait_all);
        g.assist(worker);
        g.assist(worker); // empty dispatch after a populated mailbox
        CHECK(!Group::current);
    };
    Group * parent=Group::current;
    CHECK(!owner.apply(run));
    std::thread one(helper,1),two(helper,2);
    owner.submit([&] {
        // Nest a second team before a failing outer dispatch. The child
        // cannot publish into the still-waiting workers of its parent.
        if (fail==3) replay(runs,0);
        CHECK(Group::current==&owner);
        if (parent) CHECK(!parent->apply(run));
        CHECK(owner.apply(run));
        CHECK(!owner.apply(run));
    });
    CHECK(Group::current==parent);
    owner.submit([] {});
    one.join();
    two.join();
    CHECK(Group::current==parent && pool.arrivals==12 && pthread_barrier_destroy(&pool.barrier)==0);

    // Claim order must increase per worker. Completion order across workers
    // is arbitrary. An advice error must not duplicate or fabricate ranges.
    std::vector<bool> seen(serial.size());
    size_t windows=0, advice=0, selected=0, hinted=0, errors=0;
    for (int i=0;i<3;++i) {
        const auto & list=records[i];
        CHECK(!list.empty() && list.front()==serial[i]);
        size_t next=0;
        for (const auto & item : list) {
            auto it=std::find(serial.begin()+next,serial.end(),item);
            CHECK(it!=serial.end());
            size_t index=size_t(it-serial.begin());
            CHECK(!seen[index]);
            seen[index]=true;
            next=index+1;
            ++windows;
            selected+=std::get<2>(item);
            if (index<3 && (fail==3 || i==fail)) { ++errors; continue; }
            if (verdict(item,state)) { ++advice; hinted+=std::get<2>(item); }
        }
        if (fail==3 || fail==i) CHECK(list.size()==1);
    }
    auto t=q.totals();
    CHECK(t.windows==windows && t.helper_windows==windows-records[0].size());
    CHECK(t.errors==errors && t.hint_bytes==hinted && t.selected_bytes==selected);
    if (fail<0) {
        CHECK(windows==serial.size() && !errors);
        ++stats.cases;
        stats.probes+=windows;
        stats.advice+=advice;
    } else CHECK(errors==(fail==3 ? 3u : 1u));
}
} // namespace

int main(int argc,char ** argv) {
    CHECK(argc==2 && (!std::strcmp(argv[1],"off") || !std::strcmp(argv[1],"on")));
    CHECK(llmcpu::raw_team_enabled()==!std::strcmp(argv[1],"on"));
    if (!llmcpu::raw_team_enabled()) { std::puts("PASS disabled"); return 0; }
    guards();
    Counts counts{};
    unsigned eligible=0;
    for (int row=0;row<1560;++row) {
        for (auto & n : counts) CHECK(std::cin>>n);
        CHECK(std::accumulate(counts.begin(),counts.end(),0)==(row<23 ? 128 : 4));
        if (row>=23) { reject(planes(counts,row%24,0,0)); continue; }
        ++eligible;
        for (int skew : {0,4095}) for (int first : {0,1}) for (int state : {0,1,2})
            replay(planes(counts,row,skew,first),state);
    }
    int extra;
    CHECK(!(std::cin>>extra) && std::cin.eof());
    CHECK(eligible==23 && stats.cases==276);
    std::printf("PASS 1560 routes, %u eligible, %u cases, %u windows, %u advised ranges per policy\n",
                eligible,stats.cases,stats.probes,stats.advice);
    counts.fill(64);
    for (int fail : {-1,0,1,2,3}) replay(planes(counts,0,4095,0),1,fail);
    for (int i=0;i<32;i+=2) counts[i]=0;
    replay(planes(counts,23,63,1),2);
    std::puts("PASS dense and alternating selections, advice failures, malformed inputs and mailbox reuse");
}
