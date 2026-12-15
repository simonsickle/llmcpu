#pragma once
// Linux-only experiment for the original mapped GPT-OSS 20B layout.
// The graph owns this bookkeeping. All addresses are borrowed per call.
#include "raw_demand.hpp"
#include "ggml-cpu.h"
#include <cmath>
#include <cstdio>
#include <sys/mman.h>
#include <unistd.h>

namespace llmcpu {
// A contiguous matrix has one plane. Reuse the mapped-buffer and bounds
// checks from the layer reader without retaining its tensor or address.
inline bool raw_matrix(const ggml_tensor * t) {
    const int64_t active=1;
    RawRuns matrix(&active,1);
    return t && ggml_is_matrix(t) && matrix.add(t);
}

struct RawLookahead {
    static constexpr size_t width=2880, experts=32, page=4096, chunk=2u<<20;
    static constexpr size_t stride=width*width/32*17;
    static_assert(stride>2*chunk+page,"The forecast must stay within a projection.");
    enum Mode { disabled, observe, issue };
    static bool compatible() {
        if (sysconf(_SC_PAGESIZE)!=4096) return false;
        for (const auto * key : {"LLMCPU_MX_STRIP","LLMCPU_PACK_DIR","LLMCPU_GRAMMAR_ROWS",
                                 "LLMCPU_SIMPLE_REQUIRED","LLMCPU_SCREEN"})
            if (std::getenv(key)) return false;
        return true;
    }
    static Mode configured() {
        static const Mode m=[] {
            const auto * v=std::getenv("LLMCPU_RAW_NEXT");
            if (!v || !compatible()) return disabled;
            return !std::strcmp(v,"observe") ? observe : !std::strcmp(v,"issue") ? issue : disabled;
        }();
        return m;
    }
    Mode mode=disabled;
    struct Candidate { unsigned expert, part; };
    std::array<Candidate,8> pending{};
    size_t expected=SIZE_MAX;
    unsigned n=0, first=0, allowance=0;
    unsigned cold=0, waiting=0, metadata=0, scores=0, candidates=0, selected=0, ready=0;
    unsigned sent=0, errors=0, expired=0, suppressed=0;
    unsigned unavailable[4]={};

    // An expert starts on an arbitrary byte. Its first two aligned 2 MiB
    // windows fit entirely before the next expert, even for maximum skew.
    static uintptr_t window(uintptr_t base, unsigned id, unsigned part) {
        const auto x=base+stride*id;
        return x-x%page+chunk*part;
    }
    static int resident(uintptr_t addr, size_t bytes) {
        unsigned char state[512];
        if (!addr || addr%page || !bytes || bytes>chunk || bytes>UINTPTR_MAX-addr ||
            mincore(reinterpret_cast<void *>(addr),bytes,state)) return -1;
        return int(std::count_if(state,state+(bytes+page-1)/page,[](unsigned char v){return v&1;}));
    }
    static bool mapped(const ggml_tensor * w, size_t cols, size_t rows) {
        if (!w || w->type!=GGML_TYPE_F32 || w->ne[0]!=int64_t(cols) || w->ne[1]!=int64_t(rows) ||
            !raw_matrix(w) || uintptr_t(w->data)%alignof(float)) return false;
        const auto x=uintptr_t(w->data), skip=x%page, bytes=skip+ggml_nbytes(w);
        return resident(x-skip,bytes)==int((bytes+page-1)/page);
    }
    static bool plane(const ggml_tensor * t) {
        return t && t->type==GGML_TYPE_MXFP4 && t->ne[0]==int64_t(width) &&
               t->ne[1]==int64_t(width) && t->ne[2]==int64_t(experts) && t->nb[2]==stride;
    }

    // x is already RMS-normalized and scaled by layer L's post-attention
    // norm. Rescale into L+1's coordinates. Ignore the FFN and attention
    // changes for I/O guesses only. Include the next router's learned bias.
    template<class Dot>
    static bool rank(const float * x, size_t rows, const float * norm, const float * next,
                     const float * gate, const float * bias, unsigned * votes, Dot dot) {
        if (!rows || rows>64) return false;
        const size_t samples=std::min<size_t>(8,rows);
        alignas(64) float proxy[width];
        for (size_t j=0;j<samples;++j) {
            const size_t r=((2*j+1)*rows)/(2*samples);
            for (size_t k=0;k<width;++k) {
                if (!std::isfinite(norm[k]) || std::abs(norm[k])<1e-8f) return false;
                proxy[k]=(x[r*width+k]/norm[k])*next[k];
                if (!std::isfinite(proxy[k])) return false;
            }
            float value[experts];
            unsigned top[4]={};
            for (unsigned e=0;e<experts;++e) {
                float d=0;
                dot(int(width),&d,0,gate+e*width,0,proxy,0,1);
                value[e]=d+bias[e];
                if (!std::isfinite(value[e])) return false;
                unsigned pos=std::min(e,4u);
                while (pos && value[e]>value[top[pos-1]]) {
                    if (pos<4) top[pos]=top[pos-1];
                    --pos;
                }
                if (pos<4) top[pos]=e;
            }
            for (unsigned p=0;p<4;++p) votes[top[p]]+=4-p;
        }
        return true;
    }

    // Settle before actual demand is submitted. Never suppress that demand.
    // Report both selection and full residency, even in the no-hint arm.
    template<class Probe>
    void settle(size_t index, unsigned bit, const RawRuns & runs, Probe probe) {
        allowance=0;
        if (!n) return;
        if (expected==index && first==bit && runs.experts==experts &&
            runs.count==3 && runs.planes[0].stride==stride) {
            for (unsigned i=0;i<n;++i) {
                const auto c=pending[i];
                if (!runs.active[c.expert]) continue;
                ++selected;
                const int pages=probe(window(runs.planes[0].address,c.expert,c.part),chunk);
                if (pages<0) ++errors;
                if (pages==int(chunk/page)) ++ready;
            }
        } else expired+=n;
        n=0;
    }

    // Skip warm windows. Favor repeated, high-ranked choices across rows.
    template<class Probe,class Hint>
    void submit(uintptr_t base, unsigned * votes, unsigned budget, bool single, Probe probe, Hint hint) {
        if (mode==disabled || !base || base>UINTPTR_MAX-experts*stride || n) return;
        budget=std::min(budget,unsigned(pending.size()));
        for (unsigned i=0;i<(single ? 2u : 4u) && n<budget;++i) {
            const auto best=std::max_element(votes,votes+experts);
            if (*best<3) break;
            const unsigned id=unsigned(best-votes);
            *best=0;
            for (unsigned part=0;part<2 && n<budget;++part) {
                const uintptr_t address=window(base,id,part);
                const int pages=probe(address,chunk);
                if (pages<0) { ++errors; return; }
                if (pages>int(chunk/page/4)) continue;
                if (mode==issue) {
                    if (!hint(address,chunk)) { ++errors; return; }
                    ++sent;
                }
                pending[n++]={id,part};
                ++candidates;
            }
        }
    }

    template<class Layer>
    void run(const std::vector<Layer> & layers, size_t i, const ggml_tensor * t,
             const ggml_tensor * input, const int64_t * counts) {
        const unsigned budget=allowance;
        allowance=0;
        if (!budget || !counts || n || i>=23 || layers.size()!=24 || !plane(t) ||
            !input || !input->data || !input->buffer || !ggml_backend_buffer_is_host(input->buffer) ||
            input->type!=GGML_TYPE_F32 || input->ne[0]!=int64_t(width) || input->ne[1]!=1 ||
            input->ne[2]<1 || input->ne[2]>64 || input->ne[3]!=1 || !ggml_is_contiguous(input) ||
            uintptr_t(input->data)%alignof(float)) return;
        const auto & cur=layers[i];
        const auto & next=layers[i+1];
        const bool up=t==cur.ffn_up_exps;
        if (!up && t!=cur.ffn_gate_exps) return;
        const auto * peer=up ? cur.ffn_gate_exps : cur.ffn_up_exps;
        const auto * target=up ? next.ffn_up_exps : next.ffn_gate_exps;
        RawRuns check(counts,experts);
        if (!plane(peer) || !plane(target) || !check.add(peer) || !check.add(target)) return;
        unsigned last=0, tokens=0;
        for (unsigned j=0;j<experts;++j) {
            if (counts[j]<0 || counts[j]>input->ne[2]) return;
            if (counts[j]) last=j;
            tokens+=unsigned(counts[j]);
        }
        if (tokens!=4*unsigned(input->ne[2])) return;
        ++cold;
        // Demand hints finished. Is a substantial part of this layer's
        // second projection still cold while peers start the first one?
        const int left=resident(window(check.planes[0].address,last,1),chunk);
        if (left<0) { ++errors; return; }
        if (left>int(chunk/page/2)) return;
        ++waiting;
        const auto * a=cur.attn_post_norm;
        const auto * b=next.attn_post_norm;
        const auto * w=next.ffn_gate_inp;
        const auto * bias=next.ffn_gate_inp_b;
        // Record the first failure only, preserving the original short circuit.
        const unsigned miss=!mapped(a,width,1) ? 0 : !mapped(b,width,1) ? 1 :
                            !mapped(w,width,experts) ? 2 : !mapped(bias,experts,1) ? 3 : 4;
        if (miss<4) { ++unavailable[miss]; ++metadata; return; }
        auto data=[](const ggml_tensor * v){ return static_cast<const float *>(v->data); };
        unsigned votes[experts]={};
        const auto dot=ggml_get_type_traits_cpu(GGML_TYPE_F32)->vec_dot;
        if (!dot || !rank(data(input),size_t(input->ne[2]),data(a),data(b),data(w),data(bias),votes,dot)) return;
        ++scores;
        expected=i+1;
        first=up ? 1u : 2u;
        submit(check.planes[1].address,votes,budget,input->ne[2]==1,resident,
               [](uintptr_t addr,size_t bytes){return !madvise(reinterpret_cast<void *>(addr),bytes,MADV_WILLNEED);});
    }

    void arm(uint64_t current_bytes) {
        // Up to 25% of current cold-demand hint volume, at most 16 MiB.
        allowance=unsigned(std::min<uint64_t>(8,current_bytes/(4*chunk)));
        // Within this graph, stop issuing if fewer than 3/4 of the first
        // eight or more forecasts matched. Observations remain unsuppressed.
        if (mode==issue && candidates>=8 && 4*selected<3*candidates) {
            if (allowance) ++suppressed;
            allowance=0;
        }
    }

    void report() const {
        std::fprintf(stderr,"llmcpu next plane %s cold %u waiting %u unavailable %u scores %u"
                            " candidates %u selected %u ready %u sent %u expired %u errors %u suppressed %u\n",
                     mode==observe ? "observe" : "issue",cold,waiting,metadata,scores,candidates,
                     selected,ready,sent,expired+n,errors,suppressed);
        std::fprintf(stderr,"llmcpu next metadata current %u next %u gate %u bias %u\n",
                     unavailable[0],unavailable[1],unavailable[2],unavailable[3]);
    }
};
} // namespace llmcpu
