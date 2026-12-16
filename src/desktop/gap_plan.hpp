#pragma once
#include <cstdint>

// A sparse batch still has exactly one token per live physical stream.
// Map each logical attention column into the existing, contiguous slab
// returned by get_k()/get_v(), whose first stream is ids[0].
namespace llmcpu_slots {
struct gap_plan {
    static constexpr int cells = 256;
    int count = 0;
    int ids[8] = {};
    bool push(int id) {
        if (id < 0 || id >= 8 || count >= 8 || (count && ids[count-1] >= id)) return false;
        ids[count++] = id;
        return true;
    }
    int span() const { return count ? ids[count-1]-ids[0]+1 : 0; }
    bool sparse() const { return span() > count; }
    bool matches(const int32_t * seq, uint32_t n) const {
        if (!seq || n != uint32_t(count) || !sparse()) return false;
        for (int i=0; i<count; ++i) if (seq[i]!=ids[i]) return false;
        return true;
    }
    bool fill(int32_t * rows, int64_t n_kv, int64_t streams) const {
        if (!sparse() || !rows || n_kv!=cells || streams!=count) return false;
        for (int i=0; i<count; ++i) {
            const int first=(ids[i]-ids[0])*cells;
            for (int col=0; col<cells; ++col) rows[i*cells+col]=first+col;
        }
        return true;
    }
};

// The allocator chooses a split before a graph exists. Graph creation
// has a separate scope so a reserve pass cannot inherit a live map.
struct graph_binding {
    const void * data=nullptr;
    const gap_plan * plan=nullptr;
    const gap_plan * lookup(const void * owner) const {
        return data && owner==data ? plan : nullptr;
    }
};
const gap_plan * gap_rows(const void * data);
const gap_plan * cache_plan(const void * cache);
bool sparse_cache(const void * cache);
} // namespace llmcpu_slots
