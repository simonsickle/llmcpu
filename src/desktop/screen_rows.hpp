#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

extern "C" int llmcpu_screen_list(int, int32_t *, const float *, const float *, const float *, const uint8_t *);
extern "C" int llmcpu_unique_max(int, const float *);

namespace llmcpu {

// Center the 32 two-bit coefficients on a grid spaced by four. The
// same shift is applied to an entire octet. The fourth shift is zero
// by construction, leaving only eight linear forms of the activation.
// Their absolute values are at most 7*32*128, even for signed extremes.
inline void lattice_corrections(const int8_t * x, int16_t * table) {
    int sum[4]{};
    for (int g=0;g<4;++g)
        for (int j=0;j<8;++j) sum[g]+=x[8*g+j];
    table[0]=int16_t(-7*(sum[0]+sum[1]+sum[2]+sum[3]));
    for (int g=0;g<3;++g)
        for (int m=0;m<(1<<g);++m) table[m+(1<<g)]=int16_t(table[m]+2*sum[g]);
}

// A sorted list of survivors per producer. Producers write disjoint
// ranges of IDs and have one spare ID slot per rejected row. A different
// number of consumers can divide work by rank without an atomic cursor.
struct ScreenRows {
    static constexpr int capacity = 512;
    static constexpr int offset = 1 + capacity;

    // Inkling applies cap*tanh(z/cap). Stay inside the nonsaturated
    // interval and separate by > 6e-5 in tanh units even at its edge.
    static float cutoff(float lower, float cap) {
        if (!std::isfinite(lower) || (cap > 0 && lower < -2*cap)) return -INFINITY;
        return cap > 0 ? std::min(lower, 2*cap) - 0.001f*cap : lower;
    }

    // The upstream top-k uses an unstable partial sort. Even a masked
    // loser can affect the order of two tied maxima. A nonsuppressed,
    // non-EOG winner also survives every permitted negative EOG bias.
    template<class Dot>
    static bool restore(int vocab, float * scores, const uint8_t * eligible, float cap, Dot dot) {
        const int best = llmcpu_unique_max(vocab,scores);
        if (best >= 0 && eligible[best]) {
            if (cap == 0) return false;
            const float edge = cutoff(scores[best],cap);
            int i=0;
            while (i<vocab && (i==best || scores[i]<edge)) ++i;
            if (i==vocab) return false;
        }
        bool changed=false;
        for (int i=0; i<vocab; ++i) {
            if (scores[i]!=-INFINITY) continue;
            scores[i]=dot(i);
            changed=true;
        }
        return changed;
    }

    // Four independent groups of four columns can reuse the same
    // private slice of the three-bit matrix. Lengths include the anchor.
    template<int Columns, class Kernel>
    static void strips(int first, int end, int blocks, int count, Kernel kernel) {
        const int rows=Columns>4 ? std::max(1,262144/(14*8*blocks))*8 : end-first;
        for (int lo=first; lo<end; lo+=rows) {
            const int hi=std::min(end,lo+rows);
            for (int group=0; group<count;) {
                const int left=count-group;
                const int width=left>=4 ? 4 : left>=2 ? 2 : 1;
                kernel(lo,hi,group,width);
                group+=width;
            }
        }
    }

    static int begin(int n, int i, int workers) {
        return ((n/8)*i/workers)*8;
    }

    static void select(int32_t * list, int n, const float * coarse, const float * radius,
                       const float * meta, float cutoff, int worker, int producers) {
        const bool active = producers <= capacity && std::isfinite(cutoff);
        if (!worker) list[0] = active ? producers : 0;
        if (!active) return;
        // For each possible keep mask store the set bit positions in
        // ascending order. The assembly widens exactly eight bytes.
        static constexpr auto indices = [] {
            std::array<uint8_t,256*8> table{};
            for (int mask=1; mask<256; ++mask) {
                int j = 0;
                for (int i=0; i<8; ++i) if ((mask>>i)&1) table[8*mask+j++] = uint8_t(i);
            }
            return table;
        }();
        const int first = begin(n,worker,producers);
        const int groups = (begin(n,worker+1,producers)-first)/8;
        const float params[] = {cutoff,meta[1],meta[2],meta[3],meta[4]};
        list[1+worker] = groups ? llmcpu_screen_list(groups,list+offset+first,
                            coarse+first,radius+4*first,params,indices.data()) : 0;
    }

    static int boundary(const int32_t * list, int n, int rank, int total) {
        if (!rank) return 0;
        if (rank == total) return n;
        for (int p=0; p<list[0]; ++p) {
            const int count = list[1+p];
            if (rank < count) {
                const int first = begin(n,p,list[0]);
                return first + list[offset+first+rank];
            }
            rank -= count;
        }
        return n;
    }

    template<class Chunk>
    static void chunks(const int32_t * list, int n, float * out, int worker, int workers, Chunk apply) {
        int total = 0;
        for (int p=0; p<list[0]; ++p) total += list[1+p];
        const int lo = int(int64_t(total)*worker/workers);
        const int hi = int(int64_t(total)*(worker+1)/workers);
        // Fill and scatter into exactly the same contiguous span. This
        // avoids touching a neighbor's score even with empty producers.
        const int first = total ? boundary(list,n,lo,total) : begin(n,worker,workers);
        const int end = total ? boundary(list,n,hi,total) : begin(n,worker+1,workers);
        std::fill(out+first,out+end,-INFINITY);
        for (int p=0, base=0; p<list[0] && base<hi; ++p) {
            const int count = list[1+p];
            const int start = begin(n,p,list[0]);
            const auto * ids = list+offset+start;
            const int left=std::max(0,lo-base), right=std::min(count,hi-base);
            if (left<right) apply(start,ids+left,right-left);
            base += count;
        }
    }

    template<class Score>
    static void refine(const int32_t * list, int n, float * out, int worker, int workers, Score score) {
        chunks(list,n,out,worker,workers,[&](int start,const int32_t * ids,int count) {
            for (int j=0; j<count; ++j) {
                const int i = start + ids[j];
                out[i] = score(i);
            }
        });
    }
};
} // namespace llmcpu
