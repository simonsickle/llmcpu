// Linux GNU link wrappers. Production GGML still chooses the operation,
// checks its geometry and prepares every original activation panel.
#include "window.hpp"
#include <atomic>
#include <cstring>
#include <immintrin.h>

namespace mxscale65 {
namespace {
std::atomic<uint64_t> phase{0};
struct Accounting {
    std::atomic<uint64_t> prepares{0}, ready{0}, rejected{0}, tiles{0}, hits{0}, replays{0}, ordinary{0};
} trace;

struct Ticket {
    const void * panel = nullptr;
    uint64_t generation = 0;
    unsigned left = 0;
};
thread_local Ticket ticket;

inline void count(std::atomic<uint64_t> &counter) {
    counter.fetch_add(1, std::memory_order_relaxed);
}

bool finite_scales(const char *x) {
    for (int i=0; i<blocks; ++i)
        if ((static_cast<unsigned char>(x[34*i+1]) & 0x7c)==0x7c) return false;
    return true;
}
}

void select(Arm arm) {
    const auto next=(phase.load(std::memory_order_relaxed) & ~uint64_t(3))+4;
    trace.prepares=trace.ready=trace.rejected=trace.tiles=trace.hits=trace.replays=trace.ordinary=0;
    phase.store(next+arm, std::memory_order_release);
}

Counts counts() {
    return {trace.prepares,trace.ready,trace.rejected,trace.tiles,trace.hits,trace.replays,trace.ordinary};
}

bool enabled() {
    static const bool ok=[] {
        const auto *s=std::getenv("LLMCPU_STOCK");
        return s && !std::strcmp(s,"0") && llmcpu::detect().evex() &&
            llmcpu_avx512() && llmcpu_vnni() &&
            llmcpu_use_pairs(GGML_TYPE_MXFP4,2880,row,64,1) &&
            !std::getenv("LLMCPU_NO_PAIRS") && !std::getenv("LLMCPU_NO_MXFP4");
    }();
    return ok;
}
}

extern "C" uint32_t __wrap_llmcpu_mxprepare512(int n, void *panel, const llmcpu_row *inputs, int count_in) {
    using namespace mxscale65;
    ticket={};
    const auto bad=__real_llmcpu_mxprepare512(n,panel,inputs,count_in);
    if (n!=pairs || count_in!=1) return bad;
    const auto state=phase.load(std::memory_order_acquire);
    if (state&2) count(trace.prepares);
    if (!(state&3)) return bad;
    if (bad || !enabled() || llmcpu_get_verify().flags || llmcpu_get_verify().records ||
        !finite_scales(inputs[0].input)) {
        if (state&2) count(trace.rejected);
        return bad;
    }
    if (state&2) count(trace.ready);
    ticket={panel,state,16};
    return bad;
}

extern "C" void __wrap_llmcpu_mxrows_1(int n, float *out, const void *w, const void *panel, size_t pitch) {
    using namespace mxscale65;
    const auto state=phase.load(std::memory_order_acquire);
    if (state&2) count(trace.tiles);
    if (ticket.panel==panel && state==ticket.generation && ticket.left && n==pairs &&
        pitch==16*row) {
        --ticket.left;
        if (state&1) {
            const unsigned mxcsr=_mm_getcsr();
            // Masked exceptions only. A rejected provisional tile must not
            // leave extra flags in the original computation's environment.
            if ((mxcsr&0x1f80)==0x1f80) {
                if (mxscale65_try(n,out,w,panel,pitch)) {
                    if (state&2) count(trace.hits);
                    return;
                }
                _mm_setcsr(mxcsr);
                if (state&2) count(trace.replays);
                __real_llmcpu_mxrows_1(n,out,w,panel,pitch);
                return;
            }
        }
    }
    if (state&2) count(trace.ordinary);
    __real_llmcpu_mxrows_1(n,out,w,panel,pitch);
}
