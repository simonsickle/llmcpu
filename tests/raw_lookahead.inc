#include "raw_lookahead.hpp"
#include <limits>
#include "raw_metadata.inc"

static void check_raw_lookahead() {
    check_raw_metadata();
    using Trial=llmcpu::RawLookahead;
    auto check=[](bool ok) {
        if (!ok) {
            std::fputs("Raw lookahead test failed.\n",stderr);
            std::exit(2);
        }
    };
    constexpr unsigned width=Trial::width;
    alignas(64) static float gate[32*width]{};
    float x[width]={}, a[width], b[width], bias[32]={};
    std::fill_n(a,width,1.f);
    std::fill_n(b,width,1.f);
    a[0]=2;
    b[0]=6;
    x[0]=1;
    gate[width]=1;
    bias[31]=2;
    unsigned votes[32]={};
    auto dot=ggml_get_type_traits_cpu(GGML_TYPE_F32)->vec_dot;
    check(dot && Trial::rank(x,1,a,b,gate,bias,votes,dot));
    check(votes[1]==4 && votes[31]==3 && votes[0]==2 && votes[2]==1);
    check(!Trial::rank(x,65,a,b,gate,bias,votes,dot));
    check(!Trial::rank(x,0,a,b,gate,bias,votes,dot));
    a[0]=0;
    check(!Trial::rank(x,1,a,b,gate,bias,votes,dot));
    a[0]=1;
    x[0]=std::numeric_limits<float>::infinity();
    check(!Trial::rank(x,1,a,b,gate,bias,votes,dot));

    const uintptr_t base=16*Trial::page+Trial::page-1;
    int64_t counts[32]={};
    counts[1]=1;
    llmcpu::RawRuns runs(counts,32);
    runs.count=3;
    runs.planes[0]={base,Trial::stride};
    auto missing=[](uintptr_t,size_t){return 0;};
    auto ready=[](uintptr_t,size_t){return 512;};
    auto failed=[](uintptr_t,size_t){return -1;};
    unsigned calls=0;
    auto advise=[&](uintptr_t p,size_t n) {
        check(!(p%Trial::page) && n==Trial::chunk && p>=base-base%Trial::page &&
              p+n<=base+32*Trial::stride);
        ++calls;
        return true;
    };
    Trial plan;
    plan.mode=Trial::observe;
    plan.arm(4*Trial::chunk-1);
    check(!plan.allowance);
    plan.arm(8*Trial::chunk);
    check(plan.allowance==2);
    plan.first=1;
    plan.expected=4;
    plan.submit(base,votes,4,true,missing,advise);
    check(plan.candidates==4 && !calls && !plan.sent);
    plan.settle(4,1,runs,ready);
    check(plan.selected==2 && plan.ready==2 && !plan.n && !plan.allowance);
    plan.mode=Trial::issue;
    votes[1]=4;
    plan.submit(base,votes,4,true,ready,advise);
    check(!plan.n && !calls);
    votes[1]=4;
    plan.submit(base,votes,1,true,missing,advise);
    check(plan.n==1 && plan.sent==1 && calls==1);
    plan.settle(5,1,runs,ready);
    check(!plan.n && plan.expired==1 && plan.ready==2);
    votes[1]=4;
    plan.submit(base,votes,1,true,failed,advise);
    check(!plan.n && plan.errors==1 && calls==1);
    votes[31]=4;
    plan.submit(base,votes,1,true,missing,[](uintptr_t,size_t){return false;});
    check(!plan.n && plan.errors==2 && plan.sent==1);

    Trial bad;
    bad.mode=Trial::issue;
    for (unsigned e=0;e<4;++e) votes[e]=4;
    bad.arm(UINT64_MAX);
    check(bad.allowance==8);
    bad.first=2;
    bad.expected=5;
    bad.submit(base,votes,bad.allowance,false,missing,advise);
    bad.settle(5,2,runs,missing);
    bad.arm(UINT64_MAX);
    check(bad.sent==8 && bad.selected==2 && !bad.ready && !bad.allowance && bad.suppressed==1);
}
