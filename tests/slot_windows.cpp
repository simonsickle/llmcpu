// Pure window fixtures. Does not link llama or load a model.
#include "../src/desktop/slots.hpp"
#include <array>
#include <cstdio>
#include <cstdlib>
#include <vector>
struct Row {
    int id_slot;
    std::array<int,1> pos;
    bool is_prompt=false, output=true;
};
struct Batch {
    std::vector<Row> tokens;
    void prompt(int id,int size) {
        for (int i=0;i<size;++i) tokens.push_back({id,{i},true,i==size-1});
    }
    void step(int id,int pos) { tokens.push_back({id,{pos},false,true}); }
};
static void expect(const Batch & b, llmcpu_slots::policy p, const std::vector<int> & plan) {
    int off=0;
    for (int wanted:plan) {
        const int limit=int(b.tokens.size())-off;
        const auto got=llmcpu_slots::window(b,off,limit,p);
        if (got!=wanted || got<1 || got>limit) std::abort();
        // Keeping the original retry budget must never overrun a view.
        for (int k=1;k<=limit;++k) {
            if (llmcpu_slots::window(b,off,k,p)!=(k<wanted?k:wanted)) std::abort();
        }
        off+=got;
    }
    if (off!=int(b.tokens.size())) std::abort();
}
int main() {
    using namespace llmcpu_slots;
    for (int n=-1; n<=257; ++n) {
        for (bool disabled : {false,true}) {
            if (worker_layout(n,n,false,disabled)!=(n>=1 && n<=256)) std::abort();
            if (worker_layout(n,n,true,disabled)!=(n>=1 && n<=16 && !disabled)) std::abort();
            if (worker_layout(n,n+1,false,disabled) || worker_layout(n,n+1,true,disabled)) std::abort();
        }
    }
    for (int n=0; n<=10; ++n) for (int ctx : {0,128,256,512,768,1024,2048}) {
        const bool old=(n==2 || n==4) && (ctx==256 || ctx==512);
        if (pool_layout(native,n,ctx) || pool_layout(exact,n,ctx)!=old ||
            pool_layout(serial,n,ctx)!=old || pool_layout(pool8,n,ctx)!=(n==8 && ctx==256)) std::abort();
    }
    Batch mixed;
    mixed.step(0,53); mixed.step(1,255); mixed.step(2,256);
    mixed.prompt(3,89); mixed.prompt(4,16); mixed.prompt(5,1);
    expect(mixed,exact,{2,1,89,16,1});
    expect(mixed,serial,{1,1,1,89,16,1});
    expect(mixed,native,{109});
    expect(mixed,pool8,{2,1,89,16,1});
    Batch refill;
    for (int i=0; i<7; ++i) refill.step(i,15+i);
    refill.prompt(7,123);
    expect(refill,pool8,{7,123});
    Batch absent;
    for (int i=0; i<8; ++i) absent.step(i,33+i);
    absent.tokens[2].output=false;
    expect(absent,pool8,{2,1,5});
    Batch too_many;
    for (int i=0; i<9; ++i) too_many.step(i,17);
    expect(too_many,pool8,{8,1});
    Batch gap;
    gap.step(0,8); gap.step(2,25); gap.step(3,12); gap.step(4,17);
    expect(gap,exact,{1,3});
    gap.tokens[1].output=false;
    expect(gap,exact,{1,1,2});
    Batch late;
    late.step(0,256); late.step(1,344); late.step(2,99); late.step(3,17);
    expect(late,exact,{1,1,2});
    for (int mask=1;mask<256;++mask) {
        Batch b;
        std::vector<int> plan;
        for (int i=0;i<8;++i) if ((mask>>i)&1) {
            b.step(i,100+i);
            if (i==0 || !((mask>>(i-1))&1)) plan.push_back(0);
            ++plan.back();
        }
        expect(b,exact,plan);
        if (allow_gaps()) expect(b,pool8,{int(b.tokens.size())});
        else expect(b,pool8,plan);
        gap_plan p;
        for (auto row : b.tokens) if (!p.push(row.id_slot)) std::abort();
        if (p.sparse()!=(plan.size()>1)) std::abort();
        const graph_binding binding{&b,&p};
        if (binding.lookup(&b)!=&p || binding.lookup(nullptr) || binding.lookup(&plan) ||
            graph_binding{}.lookup(&b) || graph_binding{}.lookup(nullptr)) std::abort();
        std::array<int32_t,2050> map;
        map.fill(-1);
        if (p.push(b.tokens.front().id_slot) || p.push(-1) || p.push(8) ||
            p.fill(map.data()+1,255,p.count) || p.fill(map.data()+1,256,p.count+1) ||
            p.fill(nullptr,256,p.count)) std::abort();
        if (p.fill(map.data()+1,256,p.count)!=p.sparse()) std::abort();
        for (int i=-1; i<=2048; ++i) {
            const int val=i>=0 && i<256*p.count && p.sparse()
                ? 256*(p.ids[i/256]-p.ids[0])+i%256 : -1;
            if (map[i+1]!=val) std::abort();
        }
    }
    Batch stale;
    for (int i : {1,3,3,0,5,7}) stale.step(i,250);
    if (allow_gaps()) expect(stale,pool8,{2,1,3});
    else expect(stale,pool8,{1,1,1,1,1,1});
    std::puts("window checks passed");
}
