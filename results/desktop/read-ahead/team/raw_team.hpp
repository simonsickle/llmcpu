#pragma once
#include "raw_demand.hpp"
#include <atomic>

namespace llmcpu {

// The call can contain barriers. Every worker must see the same decision,
// independent of graph ownership, callback registration and page residency.
inline bool raw_team_enabled() {
    static const bool enabled=[] {
        const auto * flag=std::getenv("LLMCPU_RAW_TEAM");
        const auto * next=std::getenv("LLMCPU_RAW_NEXT");
        return flag && !std::strcmp(flag,"1") && (!next || !std::strcmp(next,"0")) &&
               raw_demand_enabled();
    }();
    return enabled;
}

// The mailbox is operation scratch, shared only until the ordinary chunk
// counters are initialized. Worker zero always publishes once, including on
// a skipped sibling, unsupported route or failed page-range validation.
class RawTeamGroup {
    struct Job {
        void * state;
        void (*call)(void *,int);
    };
    void * mailbox;
    ggml_threadpool * pool;
    void (*wait)(ggml_threadpool *);
    bool used=false;

    void publish(Job * job) {
        used=true;
        static_assert(sizeof(job)==sizeof(void *));
        std::memcpy(mailbox,&job,sizeof(job));
        wait(pool);
        if (job) job->call(job->state,0);
        wait(pool);
        std::memset(mailbox,0,sizeof(job));
    }
public:
    static inline thread_local RawTeamGroup * current=nullptr;

    RawTeamGroup(void * slot,ggml_threadpool * tp,void (*barrier)(ggml_threadpool *)):
        mailbox(slot),pool(tp),wait(barrier) {}

    template<class Submit>
    void submit(Submit fn) {
        struct Scope {
            RawTeamGroup * group;
            RawTeamGroup * parent;
            ~Scope() {
                current=parent;
                if (!group->used) group->publish(nullptr);
            }
        } scope{this,current};
        used=false;
        current=this;
        fn();
    }

    template<class Visit>
    bool apply(Visit visit) {
        if (current!=this || used) return false;
        Job job{&visit,[](void * state,int worker) { (*static_cast<Visit *>(state))(worker); }};
        publish(&job);
        return true;
    }

    void assist(int worker) {
        wait(pool);
        Job * job;
        std::memcpy(&job,mailbox,sizeof(job));
        if (job) job->call(job->state,worker);
        wait(pool);
    }
};

// Called from RawDemand::select after validation of the three mappings
// and before committing sibling suppression. A one-input graph stays on
// the ordinary path even if all four experts are missing.
template<class Layer>
bool raw_team_route(const RawDemand<Layer> & graph,const ggml_tensor * t,
                    const ggml_tensor * input,const RawRuns & runs) {
    if (!RawTeamGroup::current || graph.lookahead || graph.owner().size()!=24 ||
        !t || !input || input->type!=GGML_TYPE_F32 || input->ne[0]!=2880 ||
        input->ne[1]!=1 || input->ne[2]<2 || input->ne[2]>64 || input->ne[3]!=1 ||
        !runs.active || runs.experts!=32 || runs.count!=3) return false;
    const auto index=graph.index_of(t);
    if (index>=24) return false;
    const auto & layer=graph.owner()[index];
    const auto plane=[](const ggml_tensor * w) {
        return w && w->type==GGML_TYPE_MXFP4 && w->ne[0]==2880 && w->ne[1]==2880 &&
               w->ne[2]==32 && w->ne[3]==1 && w->nb[2]==4406400;
    };
    if (layer.ffn_gate_up_exps || (t!=layer.ffn_gate_exps && t!=layer.ffn_up_exps) ||
        !plane(layer.ffn_gate_exps) || !plane(layer.ffn_up_exps) ||
        !plane(layer.ffn_down_exps)) return false;
    int64_t total=0;
    for (unsigned i=0;i<32;++i) {
        if (runs.active[i]<0 || runs.active[i]>input->ne[2]) return false;
        total+=runs.active[i];
    }
    return total==4*input->ne[2];
}

// A route covers at most three windows per selected expert in each of
// three projections. Adjacent active experts retain the original merged
// windows, even when the first byte is off the page boundary.
class RawTeamQueue {
    static constexpr size_t stride=4406400;
    struct Window { uintptr_t address; size_t bytes,payload; };
    Window jobs[3*32*3];
    unsigned count=0;
    std::atomic<unsigned> next{3};
    std::atomic<bool> failed{false};

public:
    struct Totals {
        uint64_t windows=0, helper_windows=0, selected_bytes=0, hint_bytes=0, errors=0;
    };
private:
    struct alignas(64) Lane { Totals result; };
    Lane lanes[3]{};
public:
    // One queue per synchronous submission. Prepare only on worker zero.
    unsigned size() const { return count; }

    bool prepare(const RawRuns & runs,size_t page) {
        if (count || page!=4096 || !runs.active || runs.experts!=32 || runs.count!=3) return false;
        unsigned active=0;
        for (unsigned i=0;i<32;++i) {
            if (runs.active[i]<0 || runs.active[i]>64) return false;
            active+=runs.active[i]!=0;
        }
        if (active<16) return false;
        constexpr size_t plane_bytes=32*stride;
        for (unsigned i=0;i<3;++i) {
            const auto start=runs.planes[i].address;
            if (runs.planes[i].stride!=stride || start<page || start>UINTPTR_MAX-plane_bytes) return false;
            for (unsigned j=0;j<i;++j) {
                const auto other=runs.planes[j].address;
                if (start<other+plane_bytes && other<start+plane_bytes) return false;
            }
        }
        unsigned n=0;
        const bool ok=runs.each([&](uintptr_t base,size_t length) {
            return raw_page_runs(base,length,page,[&](uintptr_t addr,size_t bytes,size_t payload) {
                if (n>=sizeof(jobs)/sizeof(jobs[0])) return false;
                jobs[n++]={addr,bytes,payload};
                return true;
            });
        });
        if (!ok) return false;
        count=n;
        return n!=0;
    }

    // Call once per worker. The barrier publishes immutable jobs and joins
    // per-lane totals. The relaxed counter only allocates distinct tickets.
    template<class Visit>
    void run(int worker,Visit visit) {
        if (worker<0 || worker>=3) return;
        auto & out=lanes[worker].result;
        for (unsigned i=unsigned(worker);i<count;i=next.fetch_add(1,std::memory_order_relaxed)) {
            const auto & job=jobs[i];
            const int status=visit(job.address,job.bytes,job.payload);
            ++out.windows;
            out.helper_windows+=worker!=0;
            out.selected_bytes+=job.payload;
            if (status==1) out.hint_bytes+=job.payload;
            else if (status!=0) {
                ++out.errors;
                failed.store(true,std::memory_order_relaxed);
                break;
            }
            if (failed.load(std::memory_order_relaxed)) break;
        }
    }

    Totals totals() const {
        Totals out;
        for (const auto & lane : lanes) {
            out.windows+=lane.result.windows;
            out.helper_windows+=lane.result.helper_windows;
            out.selected_bytes+=lane.result.selected_bytes;
            out.hint_bytes+=lane.result.hint_bytes;
            out.errors+=lane.result.errors;
        }
        return out;
    }
};

} // namespace llmcpu
