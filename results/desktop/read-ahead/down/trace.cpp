// In-memory callback replay. This file does not open a model or call the OS page APIs.
#include "raw_demand.hpp"
#include "rows.h"
#include <array>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <tuple>
#include <vector>

// Model the seven metadata operations used by RawRuns::add. No weight
// pointer can be dereferenced, and every bounds check still runs.
struct ggml_backend_buffer {
    uintptr_t start;
    size_t size;
    bool host=true;
};
const char * ggml_backend_buffer_name(ggml_backend_buffer_t) { return "CPU_Mapped"; }
void * ggml_backend_buffer_get_base(ggml_backend_buffer_t b) { return reinterpret_cast<void *>(b->start); }
size_t ggml_backend_buffer_get_size(ggml_backend_buffer_t b) { return b->size; }
bool ggml_backend_buffer_is_host(ggml_backend_buffer_t b) { return b->host; }
enum ggml_backend_buffer_usage ggml_backend_buffer_get_usage(ggml_backend_buffer_t) {
    return GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
}
size_t ggml_nbytes(const ggml_tensor * t) { return size_t(t->ne[2])*t->nb[2]; }
bool ggml_is_contiguous(const ggml_tensor * t) {
    return t->nb[0]==17 && t->nb[1]==1530 && t->nb[2]==size_t(t->ne[1])*t->nb[1] &&
           t->nb[3]==size_t(t->ne[2])*t->nb[2];
}

namespace {
constexpr size_t page=4096, chunk=size_t(2)<<20, stride=4406400;
using Counts=std::array<int64_t,32>;
struct Layer {
    const ggml_tensor * ffn_gate_up_exps=nullptr;
    const ggml_tensor * ffn_up_exps=nullptr;
    const ggml_tensor * ffn_gate_exps=nullptr;
    const ggml_tensor * ffn_down_exps=nullptr;
};
using Graph=llmcpu::RawDemand<Layer>;
using Plan=llmcpu::DownAdvice;
using Probe=std::tuple<uintptr_t,size_t,size_t>;
using Probes=std::vector<Probe>;
enum class State {cold,warm,mixed};
void need(bool yes,int line) {
    if (!yes) { std::fprintf(stderr,"Invalid trace at line %d\n",line); std::exit(2); }
}
#define CHECK(test) need(bool(test),__LINE__)

struct Fixture {
    std::array<ggml_backend_buffer,3> buffers{};
    std::array<ggml_tensor,3> w{};
    ggml_tensor input{};
    std::vector<Layer> model=std::vector<Layer>(24);
    Fixture(int layer,int skew,unsigned tokens) {
        constexpr const char * parts[]={"gate","up","down"};
        for (unsigned i=0;i<3;++i) {
            auto & b=buffers[i];
            auto & t=w[i];
            b.start=(uintptr_t(layer)*4+i+1)<<28;
            b.size=stride*32+skew;
            t.type=GGML_TYPE_MXFP4;
            t.buffer=&b;
            t.op=GGML_OP_NONE;
            t.data=reinterpret_cast<void *>(b.start+skew);
            t.ne[0]=2880; t.ne[1]=2880; t.ne[2]=32; t.ne[3]=1;
            t.nb[0]=17; t.nb[1]=1530; t.nb[2]=stride; t.nb[3]=32*stride;
            std::snprintf(t.name,sizeof(t.name),"blk.%d.ffn_%s_exps.weight",layer,parts[i]);
        }
        input.type=GGML_TYPE_F32;
        input.ne[0]=2880; input.ne[1]=1; input.ne[2]=tokens; input.ne[3]=1;
        model[layer]={nullptr,&w[1],&w[0],&w[2]};
    }
};

bool miss(State s,uintptr_t address) {
    return s==State::cold || (s==State::mixed && (address/page+address/chunk)%7<3);
}
struct Record {
    Probes probes,advice;
    size_t before=0;
    unsigned moves=0;
    bool append(Graph & graph,const llmcpu::RawRuns & all,State state,bool fail=false) {
        return all.each([&](uintptr_t ptr,size_t bytes) {
            return llmcpu::raw_page_runs(ptr,bytes,page,[&](uintptr_t addr,size_t len,size_t payload) {
                probes.emplace_back(addr,len,payload);
                graph.demand+=payload;
                if (miss(state,addr)) {
                    advice.emplace_back(addr,len,payload);
                    if (fail) return false;
                    graph.hinted+=payload;
                }
                return true;
            });
        });
    }
};

// Independent reference. Coalesce adjacent IDs and partition each run
// in absolute page coordinates, without the implementation's visitors.
Record oracle(const Fixture & f,int first,const Counts & counts,State state) {
    Record out;
    for (int i : {first,1-first,2}) {
        const uintptr_t base=uintptr_t(f.w[i].data);
        for (size_t e=0;e<32;) {
            if (!counts[e]) { ++e; continue; }
            uintptr_t ptr=base+e*stride;
            while (e<32 && counts[e]) ++e;
            const uintptr_t stop=base+e*stride;
            while (ptr<stop) {
                const uintptr_t start=ptr&~uintptr_t(page-1);
                const uintptr_t end=std::min(start+chunk,stop);
                out.probes.emplace_back(start,end-start,end-ptr);
                if (miss(state,start)) out.advice.emplace_back(start,end-start,end-ptr);
                ptr=end;
            }
        }
    }
    return out;
}

Record replay(Fixture & f,int first,const Counts & counts,State state,Plan::Mode mode) {
    Graph graph(f.model);
    auto & plan=graph.down_advice;
    plan.mode=mode;
    Record out;
    auto submit=[&](const llmcpu::RawRuns & r){return out.append(graph,r,state);};
    const int64_t n=f.input.ne[2];
    const bool supported=llmcpu_down_shape(3,false,GGML_TYPE_MXFP4,32,2880,2880,1,n);
    for (int arm : {first,1-first,2}) {
        const auto * t=&f.w[arm];
        if (mode==Plan::off || !supported || arm==2) {
            CHECK(graph.select(t,counts.data(),32,submit));
        } else {
            uint64_t ticket=0;
            CHECK(plan.visit(graph,t,&f.input,counts.data(),0,ticket,submit));
            if (ticket) {
                CHECK(arm==first && graph.position()==SIZE_MAX && graph.routes==0);
                out.before=out.probes.size();
                uint64_t another=0;
                CHECK(plan.visit(graph,t,&f.input,counts.data(),ticket,another,submit) && !another);
            }
        }
    }
    const auto active=std::count_if(counts.begin(),counts.end(),[](int64_t n){return n>0;});
    const unsigned expected=mode!=Plan::off && supported && active>=16;
    CHECK(graph.routes==1 && graph.projections==3 && graph.demand==3*stride*size_t(active));
    CHECK(plan.eligible==expected && !plan.errors && plan.cold<=expected);
    CHECK(plan.down_bytes==expected*stride*size_t(active) && plan.down_hints<=plan.down_bytes);
    CHECK(!plan.first_ns && !plan.down_ns && plan.finished==plan.deferred);
    CHECK(plan.deferred==(mode==Plan::split ? plan.cold : 0));
    if (state==State::cold) CHECK(plan.cold==expected);
    if (state==State::warm) CHECK(!plan.deferred && !graph.hinted);
    if (plan.deferred) {
        CHECK(out.before*3==out.probes.size()*2);
        out.moves=unsigned(out.probes.size()-out.before);
    }
    return out;
}

Counts sparse(int n) {
    Counts row{};
    for (int i=0;i<n;++i) row[i]=1;
    row[0]+=32-n;
    for (int i=1;row[0]>8;++i) { const int64_t d=std::min<int64_t>(7,row[0]-8); row[i]+=d; row[0]-=d; }
    return row;
}

void negative() {
    CHECK(Plan::setting(nullptr)==Plan::off && Plan::setting("")==Plan::off);
    CHECK(Plan::setting("1")==Plan::off && Plan::setting("split!")==Plan::off);
    CHECK(Plan::setting("split")==Plan::split && Plan::setting("observe")==Plan::observe);
    CHECK(llmcpu_down_shape(3,false,GGML_TYPE_MXFP4,32,2880,2880,1,2));
    CHECK(llmcpu_down_shape(3,false,GGML_TYPE_MXFP4,32,2880,2880,1,64));
    for (int nth : {1,2,4}) CHECK(!llmcpu_down_shape(nth,false,GGML_TYPE_MXFP4,32,2880,2880,1,32));
    for (int n : {0,1,65}) CHECK(!llmcpu_down_shape(3,false,GGML_TYPE_MXFP4,32,2880,2880,1,n));
    CHECK(!llmcpu_down_shape(3,true,GGML_TYPE_MXFP4,32,2880,2880,1,32));
    CHECK(!llmcpu_down_shape(3,false,GGML_TYPE_F32,32,2880,2880,1,32));
    CHECK(!llmcpu_down_shape(3,false,GGML_TYPE_MXFP4,31,2880,2880,1,32));
    CHECK(!llmcpu_down_shape(3,false,GGML_TYPE_MXFP4,32,2880,2880,4,32));
    Fixture f(4,4095,8);
    const Counts yes=sparse(16),no=sparse(15);
    CHECK(!replay(f,0,no,State::cold,Plan::split).moves);
    CHECK(replay(f,0,yes,State::cold,Plan::split).moves);
    CHECK(!Graph::current);
    for (int bad=0;bad<10;++bad) {
        Graph g(f.model);
        auto & p=g.down_advice;
        p.mode=Plan::split;
        Record out;
        auto pre=[&](const llmcpu::RawRuns & r){return out.append(g,r,State::cold,bad==4);};
        auto post=[&](const llmcpu::RawRuns & r){return out.append(g,r,State::cold,bad==5);};
        if (bad==0) f.buffers[2].host=false;
        if (bad==1) --f.buffers[2].size;
        uint64_t tag=0;
        const bool ok=p.visit(g,&f.w[0],&f.input,yes.data(),0,tag,pre);
        f.buffers[2].host=true;
        if (bad==1) ++f.buffers[2].size;
        if (bad==0 || bad==1 || bad==4) {
            CHECK(!ok && !tag && p.errors==1 && !g.routes);
            if (bad!=4) CHECK(out.probes.empty());
            continue;
        }
        CHECK(ok && tag && !g.routes && g.position()==SIZE_MAX);
        if (bad==2) continue; // abort this operator
        if (bad==3) {
            { Graph nested(f.model); CHECK(Graph::current==&nested && !nested.routes); }
            CHECK(Graph::current==&g);
        }
        Counts second=yes;
        if (bad==6) std::swap(second[10],second[30]);
        if (bad==7) second[10]=-1;
        if (bad==8) f.buffers[2].host=false;
        uint64_t another=0;
        const bool done=p.visit(g,&f.w[bad==9 ? 1 : 0],&f.input,second.data(),tag,another,post);
        f.buffers[2].host=true;
        CHECK(!another && done==(bad==3));
        if (!done) {
            CHECK(p.errors==1 && !g.routes && g.position()==SIZE_MAX);
            const auto previous=out.probes.size();
            CHECK(g.select(&f.w[2],yes.data(),32,pre));
            CHECK(g.routes==1 && out.probes.size()>previous);
        }
    }
    CHECK(!Graph::current);
}
} // namespace

int main(int argc,char ** argv) {
    CHECK(argc==2 || (argc==3 && !std::strcmp(argv[2],"--guard")));
    CHECK(Plan::configured()==Plan::setting(argv[1]));
    negative();
    if (argc==3) {
        std::printf("PASS setting %s and rejection checks\n",argv[1]);
        return 0;
    }
    unsigned cases=0,rows=0,wide=0;
    uint64_t probes=0,advice=0,delayed=0;
    for (unsigned step=0;step<65;++step) for (int layer=0;layer<24;++layer) {
        Counts counts{};
        for (auto & count : counts) CHECK(std::cin>>count);
        const int tokens=(!step && layer!=23) ? 32 : 1;
        CHECK(std::accumulate(counts.begin(),counts.end(),int64_t(0))==tokens*4);
        ++rows;
        for (int skew : {0,4095}) for (int first : {0,1}) for (State state : {State::cold,State::warm,State::mixed}) {
            Fixture f(layer,skew,tokens);
            const Record reference=oracle(f,first,counts,state);
            const auto normal=replay(f,first,counts,state,Plan::off);
            const auto observed=replay(f,first,counts,state,Plan::observe);
            const auto moved=replay(f,first,counts,state,Plan::split);
            for (const auto * got : {&normal,&observed,&moved}) {
                CHECK(got->probes==reference.probes && got->advice==reference.advice);
            }
            if (!skew && !first && state==State::cold && !step) {
                delayed+=moved.moves;
                wide+=moved.moves!=0;
            }
            probes+=reference.probes.size();
            advice+=reference.advice.size();
            ++cases;
        }
    }
    int extra;
    CHECK(!(std::cin>>extra) && std::cin.eof());
    CHECK(rows==1560 && cases==18720 && wide==23 && delayed==1291);
    std::printf("PASS %u routes, %u cases, %llu probes and %llu advised ranges per policy, "
                "%u wide layers moving %llu down probes in cold prefill\n",
                rows,cases,(unsigned long long)probes,(unsigned long long)advice,wide,(unsigned long long)delayed);
}
