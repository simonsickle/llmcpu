#pragma once
// Included by raw_demand.hpp after RawRuns and raw_page_runs.
#include <chrono>
#include <cstdio>

namespace llmcpu {
struct DownAdvice {
    enum Mode { off, observe, split };
    Mode mode=off;
    bool clocks=false;
    uint64_t first_ns=0, down_ns=0, down_bytes=0, down_hints=0;
    unsigned eligible=0, cold=0, deferred=0, finished=0, errors=0;
    using Clock=std::chrono::steady_clock;

    static Mode setting(const char * flag) {
        if (flag && !std::strcmp(flag,"observe")) return observe;
        if (flag && !std::strcmp(flag,"split")) return split;
        return off;
    }
    static Mode configured() {
        static const auto selected=[] {
            if (!raw_demand_enabled() || std::getenv("LLMCPU_RAW_NEXT") ||
                std::getenv("LLMCPU_MX_STRIP") || std::getenv("LLMCPU_PACK_DIR") ||
                std::getenv("LLMCPU_SCREEN") || std::getenv("LLMCPU_GRAMMAR_ROWS") ||
                std::getenv("LLMCPU_SIMPLE_REQUIRED")) return off;
            return setting(std::getenv("LLMCPU_RAW_DOWN"));
        }();
        return selected;
    }

    static bool plane(const ggml_tensor * t) {
        return t && t->type==GGML_TYPE_MXFP4 && t->ne[0]==2880 && t->ne[1]==2880 &&
               t->ne[2]==32 && t->ne[3]==1 && t->nb[2]==4406400;
    }

    template<class Graph>
    static uint64_t tag(const Graph & graph,const ggml_tensor * t,const ggml_tensor * input,
                        const int64_t * counts) {
        if (!plane(t) || !counts || graph.lookahead || graph.owner().size()!=24 ||
            !input || input->type!=GGML_TYPE_F32 || input->ne[0]!=2880 || input->ne[1]!=1 ||
            input->ne[2]<2 || input->ne[2]>64 || input->ne[3]!=1) return 0;
        const size_t index=graph.index_of(t);
        if (index>=24) return 0;
        const auto & layer=graph.owner()[index];
        if (layer.ffn_gate_up_exps || layer.ffn_up_exps==layer.ffn_gate_exps ||
            (t!=layer.ffn_up_exps && t!=layer.ffn_gate_exps) ||
            !plane(layer.ffn_gate_exps) || !plane(layer.ffn_up_exps) || !plane(layer.ffn_down_exps) ||
            layer.ffn_up_exps==layer.ffn_down_exps || layer.ffn_gate_exps==layer.ffn_down_exps) return 0;
        unsigned active=0;
        uint32_t bits=0;
        int64_t total=0;
        for (unsigned i=0;i<32;++i) {
            if (counts[i]<0 || counts[i]>input->ne[2]) return 0;
            if (counts[i]) { bits|=uint32_t(1)<<i; ++active; }
            total+=counts[i];
        }
        if (active<16 || total!=4*input->ne[2]) return 0;
        return bits | ((uint64_t(index)*2+unsigned(t==layer.ffn_up_exps))<<32);
    }

    // Only worker zero calls this, twice in the same operator if it returns
    // a tag. Keep no tensor, count or mapping pointers across the barrier.
    // RawDemand::select validates all three CPU_Mapped siblings on each call.
    template<class Graph,class Submit>
    bool visit(Graph & graph,const ggml_tensor * t,const ggml_tensor * x,const int64_t * counts,
               uint64_t after,uint64_t & pending,Submit submit) {
        pending=0;
        const uint64_t current=mode!=off ? tag(graph,t,x,counts) : 0;
        if (after && (after!=current || mode!=split)) { ++errors; return false; }
        bool seen=false;
        const bool ok=graph.select(t,counts,32,[&](const RawRuns & all) {
            if (!current) return submit(all);
            if (all.count!=3) return false;
            if (!after) {
                ++eligible;
                auto pair=all;
                pair.count=2;
                const uint64_t before=graph.hinted;
                const auto start=clocks ? Clock::now() : Clock::time_point{};
                if (!submit(pair)) return false;
                if (clocks) first_ns+=elapsed(start);
                if (graph.hinted>before) {
                    ++cold;
                    if (mode==split) { ++deferred; pending=current; return true; }
                }
            }
            auto down=all;
            down.planes[0]=all.planes[2];
            down.count=1;
            const uint64_t bytes=graph.demand,hints=graph.hinted;
            const auto start=clocks ? Clock::now() : Clock::time_point{};
            const bool sent=submit(down);
            if (clocks) down_ns+=elapsed(start);
            down_bytes+=graph.demand-bytes;
            down_hints+=graph.hinted-hints;
            seen=true;
            if (after && sent) ++finished;
            return sent;
        },&pending);
        if (!ok || (after && !seen)) { ++errors; return false; }
        return true;
    }

    static uint64_t elapsed(Clock::time_point start) {
        return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count());
    }

    void report() const {
        std::fprintf(stderr,"llmcpu raw down %s clocks %u eligible %u cold %u deferred %u finished %u"
                            " errors %u down_bytes %llu down_hints %llu first_ns %llu down_ns %llu\n",
                     mode==split ? "split" : "observe",unsigned(clocks),eligible,cold,deferred,finished,errors,
                     (unsigned long long)down_bytes,(unsigned long long)down_hints,
                     (unsigned long long)first_ns,(unsigned long long)down_ns);
    }
};
} // namespace llmcpu
