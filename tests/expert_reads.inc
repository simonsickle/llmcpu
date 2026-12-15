#include "expert_reads.hpp"

// Drain a sequence manually, then stall the advisory thread and submit a
// different route. The computation thread must never wait for disk work.
static void check_expert_reads() {
    using namespace llmcpu;
    auto check=[](bool ok) {
        if (!ok) {
            std::fputs("Expert read-ahead check failed.\n",stderr);
            std::exit(2);
        }
    };
    constexpr size_t chunk=256u<<10, bytes=32*chunk;
    ReadLayer a,b;
    check(!a.add(bytes,bytes,1,4) && !a.add(bytes,size_t(-1),1,4));
    check(!a.add(bytes,17,0,4) && !a.add(bytes,17,SIZE_MAX,4));
    check(a.add(bytes,0,chunk+1,4) && a.add(bytes,8*chunk,chunk,4));
    check(!a.add(bytes,17,1,5) && !a.add(bytes,17,1,1025));
    check(b.add(bytes,16*chunk,3*chunk,4));
    const int64_t first[]={1,0,1,0}, second[]={0,1,0,0}, miss[]={1,0,0,0}, batch[]={1,2,1,0};
    ExpertReads plan(true);
    ReadSpan span{};
    bool pred=false;
    check(!plan.take(span,pred) && !plan.select(a,2,first,4) && !plan.select(a,0,first,3));
    auto drain=[&](size_t demand, size_t forecast) {
        size_t selected=0, predicted=0;
        while (plan.take(span,pred)) {
            check(span.bytes>0 && span.bytes<=chunk && span.offset<=bytes-span.bytes);
            if (pred) predicted+=span.bytes;
            else {
                check(!predicted);
                selected+=span.bytes;
            }
        }
        check(selected==demand && predicted==forecast);
    };
    for (int pass=0;pass<2;++pass) {
        check(plan.select(a,1,first,4));
        check(!plan.select(a,0,first,4));
        check(plan.take(span,pred) && !pred && span.offset==8*chunk && span.bytes==chunk);
        drain(3*chunk+2,0);
        check(plan.select(b,0,second,4));
        drain(3*chunk,0);
    }
    check(plan.select(a,0,first,4));
    drain(4*chunk+2,2*chunk);
    check(plan.select(b,0,second,4) && plan.stats.matched==1);
    check(plan.take(span,pred) && !pred && span.offset==19*chunk);
    // There are two more pieces of current work plus a forecast. A new
    // routing replaces both. A mismatching prediction must not leak in.
    check(plan.select(a,0,second,4) && plan.stats.replaced==1 && plan.stats.matched==1);
    drain(2*chunk+1,2*chunk);
    check(plan.select(b,0,miss,4));
    drain(3*chunk,0);
    check(plan.select(a,0,batch,4));
    drain(6*chunk+3,0);

    // Three batches with disjoint per-token routes must still read the
    // selected experts without training single-token history.
    ReadLayer p,q;
    check(p.add(bytes,0,chunk,4) && q.add(bytes,4*chunk,chunk,4));
    ExpertReads batched(1);
    for (int pass=0; pass<3; ++pass) {
        check(batched.select(p,0,first,4,false) && batched.has_demand());
        check(batched.select(q,0,first,4,false) && batched.has_demand());
    }
    check(!batched.stats.predicted && !p.streak[0] && !q.streak[2]);

    std::mutex lock;
    std::condition_variable wake;
    bool release=false;
    std::vector<ReadSpan> issued;
    auto hint=[&](ReadSpan s) {
        std::unique_lock<std::mutex> l(lock);
        issued.push_back(s);
        wake.notify_all();
        wake.wait(l,[&]{return release;});
        return issued.size()==1;
    };
    ExpertReader<decltype(hint)> worker(false,hint);
    auto wait_for=[&](size_t n) {
        std::unique_lock<std::mutex> l(lock);
        check(wake.wait_for(l,std::chrono::seconds(10),[&]{return issued.size()>=n;}));
    };
    worker.select(a,0,first,4);
    wait_for(1);
    worker.select(b,0,second,4);
    {
        std::lock_guard<std::mutex> l(lock);
        release=true;
        wake.notify_all();
    }
    wait_for(4);
    const auto stats=worker.stop();
    check(stats.routes==2 && stats.replaced==1 && !stats.predicted && !stats.predicted_bytes);
    check(stats.selected_bytes==chunk && stats.skipped_bytes==3*chunk && issued.size()==4);
    check(issued[0].offset==0 && issued[1].offset==19*chunk && issued[3].offset==21*chunk);
    check(worker.stop().routes==2);

    // Stage a known next-layer router and race a stale estimate against
    // a newer actual selection. A guess must never outlive its route.
    float gates[4*64]{}, x[64]{};
    gates[64]=1.f;
    x[0]=1.f;
    check(b.gate.prepare(gates,64,4));
    a.following=&b;
    ExpertReads forecast(2);
    check(forecast.select(a,0,first,4) && forecast.waiting() && forecast.width()==64);
    const auto stale=forecast.stats.routes;
    check(forecast.select(b,0,miss,4));
    forecast.predict(1,stale);
    check(!forecast.stats.predicted && !forecast.waiting());
    check(forecast.select(a,0,first,4));
    forecast.predict(-1,forecast.stats.routes);
    check(!forecast.stats.predicted && !forecast.waiting());
    check(forecast.select(a,0,first,4));
    forecast.predict(forecast.router().guess(x),forecast.stats.routes);
    while (forecast.take(span,pred)) if (pred) check(span.offset>=19*chunk && span.offset<21*chunk);
    check(forecast.select(b,0,second,4) && forecast.stats.router_forecasts==1 &&
          forecast.stats.router_matches==1);

    // Mode 3 may choose a new expert only within the active group.
    ExpertReads sparse(3);
    std::array<uint8_t,1024> seen{};
    check(sparse.select(a,0,first,4) && sparse.snapshot_visits(seen)==2);
    check(seen[0] && seen[1] && !seen[2] && !seen[3]);
    check(sparse.router().guess(x,seen.data(),2)==-1);
    check(sparse.router().guess(x,seen.data(),3)==2);

    // The graph may reuse the input as soon as select() returns. Hold
    // the first advisory call until the underlying activation is changed.
    issued.clear();
    release=false;
    auto hint_and_predict=[&](ReadSpan s) {
        hint(s);
        return true;
    };
    ExpertReader<decltype(hint_and_predict)> router_worker(2,hint_and_predict);
    router_worker.select(a,1,first,4,x,64);
    wait_for(1);
    x[0]=-1.f;
    {
        std::lock_guard<std::mutex> l(lock);
        release=true;
        wake.notify_one();
    }
    wait_for(8); // six selected pieces, two guessed pieces
    const auto finished=router_worker.stop();
    check(finished.router_forecasts==1 && finished.predicted_bytes==2*chunk);
    check(issued[6].offset==19*chunk && issued[7].offset==20*chunk);

    // An eager submitter should finish the selected projections before
    // returning to the compute barrier, once per router invocation.
    const auto here=std::this_thread::get_id();
    unsigned calls=0;
    auto eager_hint=[&](ReadSpan s) {
        check(std::this_thread::get_id()==here && s.bytes<=chunk);
        ++calls;
        return true;
    };
    ExpertReader<decltype(eager_hint)> eager(0,eager_hint);
    eager.select(a,0,first,4,nullptr,0,true);
    check(calls==6);
    eager.select(a,1,first,4,nullptr,0,true);
    check(calls==6 && eager.stop().selected_bytes==4*chunk+2);
    std::puts("Expert read-ahead bounds, priorities, route changes and worker shutdown passed.");
}
