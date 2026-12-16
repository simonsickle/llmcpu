#pragma once
#include "raw_demand.hpp"

namespace llmcpu {

// The same switch governs both ends of the existing worker barrier.
// The C wrapper also checks wide dispatch before enabling this experiment.
inline int raw_ready_mode() {
    static const int mode=[] {
        const auto * v=std::getenv("LLMCPU_RAW_READY");
        if (!v || !raw_demand_enabled()) return 0;
        for (const auto * key : {"LLMCPU_RAW_META","LLMCPU_RAW_NEXT","LLMCPU_STOCK"}) {
            const char * option=std::getenv(key);
            if (option && std::strcmp(option,"0")) return 0;
        }
        for (const auto * key : {"LLMCPU_MX_STRIP","LLMCPU_RAW_ROWS","LLMCPU_PACK_DIR",
                                "LLMCPU_RAW_TEAM","LLMCPU_GRAMMAR_ROWS","LLMCPU_SCREEN",
                                "LLMCPU_SIMPLE_REQUIRED","LLMCPU_NO_SGEMM","LLMCPU_NO_PAIRS",
                                "LLMCPU_NO_MXFP4"})
            if (std::getenv(key)) return 0;
        return !std::strcmp(v,"observe") ? 1 : !std::strcmp(v,"1") ? 2 : 0;
    }();
    return mode;
}

// Both orders list the same four experts. Eight zero bytes mean no
// change. No pointers, model state or counters pass through this slot.
struct RawOrder {
    unsigned char ids[2][4]{};

    static bool read(const void * mailbox, int worker, const int64_t * counts, unsigned char * out) {
        RawOrder plan;
        std::memcpy(&plan,mailbox,sizeof(plan));
        if (worker<0 || worker>=3 || plan.ids[0][0]==plan.ids[1][0]) return false;
        uint32_t expected=0;
        for (unsigned i=0;i<32;++i) {
            if (counts[i]<0 || counts[i]>1) return false;
            if (counts[i]) expected|=uint32_t(1)<<i;
        }
        for (const auto & row : plan.ids) {
            uint32_t seen=0;
            for (unsigned id : row) {
                if (id>=32 || (seen&(uint32_t(1)<<id))) return false;
                seen|=uint32_t(1)<<id;
            }
            if (seen!=expected) return false;
        }
        std::memcpy(out,plan.ids[worker!=0],4);
        return true;
    }
};
static_assert(sizeof(RawOrder)==8);

// Only the synchronous hint for this operation can supply an order.
// An absent reader, a suppressed sibling or a rejected route publishes
// an empty plan even when the operation scratch contains stale data.
class RawReady {
    static constexpr size_t stride=4406400, plane=32*stride, page=4096;
    static inline thread_local RawReady * current=nullptr;
    const ggml_tensor * tensor;
    const int64_t * counts;
    RawOrder plan{};
    unsigned char selected[4]{};
    bool cold[4]{};
    uintptr_t base=0;
    size_t next=0,used=0;
    bool error=false;

public:
    RawReady(const ggml_tensor * t,const int64_t * active):tensor(t),counts(active) {}

    template<class Fn>
    void hint(void * mailbox,Fn fn) {
        struct Restore {
            RawReady * previous;
            ~Restore() { current=previous; }
        } scope{current};
        current=this;
        fn();
        std::memcpy(mailbox,&plan,sizeof(plan));
    }

    // RawDemand::select has already checked all three CPU mappings and
    // their lifetimes. Restrict the snapshot to a single first gate/up.
    template<class Graph>
    static RawReady * begin(const Graph & graph,const ggml_tensor * t,const ggml_tensor * input,
                            const RawRuns & runs,size_t page_size) {
        RawReady * r=current;
        if (!r || r->base || !t || r->tensor!=t || page_size!=page || !runs.active ||
            runs.active!=r->counts || runs.experts!=32 || runs.count!=3 ||
            (graph.ready.mode!=1 && graph.ready.mode!=2) || graph.lookahead ||
            graph.owner().size()!=24 || !input || input->type!=GGML_TYPE_F32 ||
            input->ne[0]!=2880 || input->ne[1]!=1 || input->ne[2]!=1 || input->ne[3]!=1)
            return nullptr;
        const auto index=graph.index_of(t);
        if (index>=24) return nullptr;
        const auto & layer=graph.owner()[index];
        const auto * gate=layer.ffn_gate_exps;
        const auto * up=layer.ffn_up_exps;
        const auto * down=layer.ffn_down_exps;
        if (layer.ffn_gate_up_exps || (t!=up && t!=gate) || !gate || !up || !down ||
            gate==up || gate==down || down==up) return nullptr;
        const ggml_tensor * ordered[]={t,t==up ? gate : up,down};
        for (unsigned i=0;i<3;++i) {
            const auto & p=runs.planes[i];
            const auto * w=ordered[i];
            if (!p.address || p.address>UINTPTR_MAX-plane || p.stride!=stride ||
                p.address!=uintptr_t(w->data) || w->type!=GGML_TYPE_MXFP4 ||
                w->ne[0]!=2880 || w->ne[1]!=2880 || w->ne[2]!=32 || w->ne[3]!=1 ||
                w->nb[2]!=stride) return nullptr;
            for (unsigned j=0;j<i;++j) {
                const auto b=runs.planes[j].address;
                if (p.address<b+plane && b<p.address+plane) return nullptr;
            }
        }
        unsigned n=0;
        for (unsigned i=0;i<32;++i) {
            if (!r->counts[i]) continue;
            if (n==4 || r->counts[i]!=1) return nullptr;
            r->selected[n++]=static_cast<unsigned char>(i);
        }
        if (n!=4) return nullptr;
        r->base=runs.planes[0].address;
        return r;
    }

    // Reuse the exact pre-advice mincore result. An aligned window
    // may contain part of two adjacent experts. The page spanning their
    // boundary then belongs to both. Never infer readiness from a hint.
    void sample(uintptr_t addr,size_t bytes,size_t payload,const unsigned char * status,bool warm) {
        if (!status || !payload || bytes<payload || bytes-payload>=page || bytes>512*page ||
            addr%page || addr>UINTPTR_MAX-bytes) error=true;
        if (error || next==4) return;
        const auto end=addr+bytes;
        auto cursor=end-payload;
        while (cursor<end) {
            if (next==4 || cursor!=base+selected[next]*stride+used) { error=true; return; }
            const auto take=std::min(size_t(end-cursor),stride-used);
            if (!warm && !cold[next]) {
                const auto lo=(cursor-addr)/page;
                const auto hi=(cursor-addr+take-1)/page+1;
                cold[next]=take==payload || !std::all_of(status+lo,status+hi,
                                                         [](unsigned char v){return v&1;});
            }
            cursor+=take;
            used+=take;
            if (used==stride) { ++next; used=0; }
        }
    }

    template<class Stats>
    void finish(Stats & s,bool ok) {
        ++s.routes;
        if (!ok || error || next!=4) { ++s.errors; return; }
        const unsigned n=unsigned(std::count(cold,cold+4,false));
        s.ready_experts+=n;
        if (n==4) { ++s.warm; return; }
        if (!n) { ++s.cold; return; }
        ++s.mixed;
        if (s.mode!=2) return;
        // One worker can start a missing projection while both peers
        // process ready experts. Keep expert ID order within each group.
        for (unsigned worker=0;worker<2;++worker) {
            unsigned j=0;
            for (unsigned pass=0;pass<2;++pass)
                for (unsigned i=0;i<4;++i)
                    if (cold[i]==(worker==pass)) plan.ids[worker][j++]=selected[i];
        }
        ++s.reordered;
    }
};

} // namespace llmcpu
