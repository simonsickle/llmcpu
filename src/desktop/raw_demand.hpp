#pragma once
#include "ggml-backend.h"
#include "ggml.h"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace llmcpu {
struct RawLookahead;

inline bool raw_demand_enabled() {
    static const bool enabled=[] {
        const char * flag=std::getenv("LLMCPU_RAW_DEMAND");
        const char * mode=std::getenv("LLMCPU_PREFETCH");
        const char * stock=std::getenv("LLMCPU_STOCK");
        return flag && !std::strcmp(flag,"1") && mode && !std::strcmp(mode,"gguf") &&
            (!stock || std::strcmp(stock,"1")) && !std::getenv("LLMCPU_PACK_CREATE");
    }();
    return enabled;
}

// Addresses are borrowed for the duration of a synchronous visitor. No
// mapping or activation pointer is retained when it returns.
struct RawRuns {
    struct Plane { uintptr_t address; size_t stride; };
    std::array<Plane,3> planes{};
    size_t count=0;
    const int64_t * active;
    size_t experts;

    RawRuns(const int64_t * counts, size_t n): active(counts), experts(n) {}

    bool add(const ggml_tensor * w) {
        if (!w || !w->data || !w->buffer || w->view_src || w->extra || w->op!=GGML_OP_NONE ||
            w->ne[2]!=int64_t(experts) || w->ne[3]!=1 || !w->nb[2] ||
            ggml_backend_buffer_get_usage(w->buffer)!=GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
            !ggml_backend_buffer_is_host(w->buffer) ||
            std::strcmp(ggml_backend_buffer_name(w->buffer),"CPU_Mapped") ||
            !ggml_is_contiguous(w) || count>=planes.size()) return false;
        // A CPU_Mapped buffer may cover only part of one GGUF shard.
        const uintptr_t base=uintptr_t(ggml_backend_buffer_get_base(w->buffer));
        const uintptr_t addr=uintptr_t(w->data);
        const size_t length=ggml_backend_buffer_get_size(w->buffer);
        if (!base || addr<base || length>UINTPTR_MAX-base || addr-base>=length ||
            experts>(length-(addr-base))/w->nb[2] || ggml_nbytes(w)!=experts*w->nb[2]) return false;
        planes[count++]={addr,w->nb[2]};
        return true;
    }

    template<class Visitor>
    bool each(Visitor visit) const {
        for (size_t i=0; i<count; ++i) {
            const auto & p=planes[i];
            for (size_t e=0; e<experts;) {
                if (!active[e]) { ++e; continue; }
                const size_t begin=e++;
                while (e<experts && active[e]) ++e;
                if (!visit(p.address+begin*p.stride,(e-begin)*p.stride)) return false;
            }
        }
        return true;
    }
};

// Split on absolute page boundaries. Neither the tensor nor the beginning
// of a CPU_Mapped buffer is necessarily page-aligned.
template<class Visitor>
bool raw_page_runs(uintptr_t addr, size_t bytes, size_t page, Visitor visit) {
    constexpr size_t window=2u<<20;
    if (!addr || !bytes || bytes>UINTPTR_MAX-addr || page<4096 || window%page) return false;
    while (bytes) {
        const size_t skip=addr%page;
        const size_t take=std::min(bytes,window-skip);
        if (!visit(addr-skip,take+skip,take)) return false;
        addr+=take;
        bytes-=take;
    }
    return true;
}

// CPU worker zero runs on the graph submitter. In a different thread or
// outside this scope callers fall back to the ordinary per-tensor hint.
template<class Layer>
class RawDemand {
    const std::vector<Layer> & layers;
    RawDemand * previous;
    static constexpr size_t limit=1024;
    using Set=std::array<uint64_t,limit/64>;
    Set selected{};
    size_t last=SIZE_MAX;
    unsigned seen=0;

    static size_t layer_id(const char * name) {
        if (std::strncmp(name,"blk.",4)) return SIZE_MAX;
        const char * p=name+4;
        size_t i=0;
        while (*p>='0' && *p<='9') {
            const size_t digit=size_t(*p++-'0');
            if (i>(SIZE_MAX-digit)/10) return SIZE_MAX;
            i=i*10+digit;
        }
        return p!=name+4 && !std::strncmp(p,".ffn_",5) ? i : SIZE_MAX;
    }
public:
    static inline thread_local RawDemand * current=nullptr;
    RawLookahead * lookahead=nullptr;
    const std::vector<Layer> & owner() const { return layers; }
    size_t position() const { return last; }
    static size_t index_of(const ggml_tensor * t) { return layer_id(t->name); }
    uint64_t routes=0, projections=0, demand=0, hinted=0, fallback=0;

    explicit RawDemand(const std::vector<Layer> & owner): layers(owner), previous(current) { current=this; }
    ~RawDemand() { current=previous; }
    RawDemand(const RawDemand &)=delete;
    RawDemand & operator=(const RawDemand &)=delete;

    template<class Submit>
    bool select(const ggml_tensor * t, const int64_t * counts, int experts, Submit submit) {
        if (!t || !counts || experts<2 || size_t(experts)>limit) return false;
        const auto index=layer_id(t->name);
        if (index>=layers.size()) return false;
        const auto & layer=layers[index];
        const auto * merged=layer.ffn_gate_up_exps;
        const auto * up=layer.ffn_up_exps;
        const auto * gate=layer.ffn_gate_exps;
        const auto * down=layer.ffn_down_exps;
        if (!down || (merged ? (up || gate) : !up)) return false;
        const unsigned bit=t==down ? 4 : t==gate ? 2 : (t==merged || t==up) ? 1 : 0;
        if (!bit) return false; // a separate model, view, or remapped cache slot
        Set actual{};
        for (int i=0; i<experts; ++i) {
            if (counts[i]<0) return false;
            if (counts[i]) actual[i/64]|=uint64_t(1)<<(i%64);
        }
        if (last==index && !(seen&bit) && actual==selected) {
            seen|=bit;
            return true;
        }
        last=SIZE_MAX;
        // Validate every sibling before submitting anything. Visit the
        // projection currently blocking the graph first, in any graph order.
        RawRuns runs(counts,size_t(experts));
        if (!runs.add(t)) return false;
        for (const auto * w : {merged,up,gate,down})
            if (w && w!=t && !runs.add(w)) return false;
        if (!submit(runs)) return false;
        last=index;
        selected=actual;
        seen=bit;
        ++routes;
        projections+=runs.count;
        return true;
    }
};

} // namespace llmcpu
