#pragma once
#include "raw_lookahead.hpp"

namespace llmcpu {

// A synchronous startup experiment. Keep only local, validated addresses
// into the original mmap. No extra files, tensors, packing or reader thread.
struct RawMetadata {
    static constexpr size_t layers=24, page=4096;
    static constexpr size_t norm_bytes=2880*4, gate_bytes=2880*32*4, bias_bytes=32*4;
    struct Range { uintptr_t addr; size_t bytes; };
    std::array<Range,3*layers> parts{};
    size_t tensors=0, logical=0, pages=0, sent=0, calls=0, moved=0;

    bool collect(const std::vector<ggml_tensor *> & direct) {
        ggml_backend_buffer_t owner=nullptr;
        const ggml_tensor * marker=nullptr;
        for (const auto * t : direct) {
            if (!t) return false;
            if (!std::strcmp(t->name,"blk.0.ffn_gate_exps.weight")) {
                if (marker) return false;
                marker=t;
            }
            if (std::strncmp(t->name,"blk.",4)) continue;
            const char * p=t->name+4;
            if (*p<'0' || *p>'9') continue;
            size_t layer=size_t(*p++-'0');
            if (*p>='0' && *p<='9') {
                if (!layer) return false;
                layer=10*layer+size_t(*p++-'0');
            }
            const size_t kind=!std::strcmp(p,".post_attention_norm.weight") ? 0 :
                              !std::strcmp(p,".ffn_gate_inp.bias") ? 1 :
                              !std::strcmp(p,".ffn_gate_inp.weight") ? 2 : 3;
            if (kind==3) continue;
            if (layer>=layers || t->type!=GGML_TYPE_F32 || !raw_matrix(t) ||
                t->ne[0]!=(kind==1 ? 32 : 2880) || t->ne[1]!=(kind==2 ? 32 : 1) ||
                uintptr_t(t->data)%alignof(float) || (owner && t->buffer!=owner)) return false;
            owner=t->buffer;
            auto & part=parts[3*layer+kind];
            if (part.addr) return false;
            part={uintptr_t(t->data),ggml_nbytes(t)};
            logical+=part.bytes;
            ++tensors;
        }
        int64_t unused[32]={};
        RawRuns check(unused,32);
        if (!RawLookahead::plane(marker) || marker->buffer!=owner || !check.add(marker) ||
            tensors!=parts.size() || logical!=layers*(norm_bytes+bias_bytes+gate_bytes)) return false;
        std::sort(parts.begin(),parts.end(),[](Range a,Range b){return a.addr<b.addr;});
        uintptr_t end=0;
        for (const auto & p : parts) {
            if (p.addr<end || p.bytes>UINTPTR_MAX-p.addr) return false;
            end=p.addr+p.bytes;
        }
        return true;
    }

    // The first tensor gets each shared edge page. Keep the small requests
    // separate so a large merged dense run cannot truncate a router matrix.
    template<class Probe,class Hint>
    bool submit(Probe probe, Hint hint) {
        uintptr_t previous=0;
        for (const auto & p : parts) {
            uintptr_t start=p.addr-p.addr%page;
            const uintptr_t end=p.addr+p.bytes;
            if (start<previous) {
                if (end-start<=page) { previous=end; continue; }
                start+=page;
            }
            previous=end;
            const size_t bytes=end-start;
            const auto count=(bytes+page-1)/page;
            const int warm=probe(start,bytes);
            if (warm<0 || size_t(warm)>count) return false;
            pages+=count;
            if (size_t(warm)==count) continue;
            if (!hint(start,bytes)) return false;
            sent+=count;
            ++calls;
        }
        return true;
    }

    // The existing dense traversal includes each router. Drop just those
    // entries after the entire priority pass succeeds. Leave it intact on
    // a probe/advice error, or if the dense set has changed unexpectedly.
    template<class Ranges>
    bool remove_gates(Ranges & dense) {
        auto gate=[&](const auto & r) {
            if (r.size!=gate_bytes) return false;
            for (const auto & part : parts)
                if (part.bytes==gate_bytes && part.addr==uintptr_t(r.addr)) return true;
            return false;
        };
        if (std::count_if(dense.begin(),dense.end(),gate)!=int(layers)) return false;
        dense.erase(std::remove_if(dense.begin(),dense.end(),gate),dense.end());
        moved=layers;
        return true;
    }

    void report(bool cold,bool ok) const {
        std::fprintf(stderr,"llmcpu route metadata cold %d tensors %zu logical %zu pages %zu"
                            " sent %zu calls %zu moved %zu ok %d\n",
                     int(cold),tensors,logical,pages,sent,calls,moved,int(ok));
    }
};
} // namespace llmcpu
