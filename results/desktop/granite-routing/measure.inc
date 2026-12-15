// Preceded by unmodified includes/require and followed by unmodified clock,
// affinity, input and SHA helpers from results/desktop/q40-split/profile.cpp.
#include "strips.hpp"

namespace {
constexpr int workers=3, layers=24, out_width=49155, prefill=128;
constexpr int cpus[workers]={0,2,4};
constexpr int expected[]={48,12,12}; // logical projections per generated token
std::atomic<int> mode{-1};
bool use_repack=false;

struct alignas(64) Counts {
    std::atomic<int> tid{0};
    int calls[3]{};
    strips::Work work{};
};
Counts counters[workers];
Counts & local_counts();
} // namespace

extern "C" bool __real_llmcpu_direct_experts(ggml_tensor *,int,int,bool);

extern "C" bool __wrap_llmcpu_direct_experts(ggml_tensor * dst,int ith,int nth,bool packed) {
    const int mask=mode.load(std::memory_order_relaxed);
    if (mask<0) return __real_llmcpu_direct_experts(dst,ith,nth,packed);
    const auto * w=dst->src[0];
    const auto kind=strips::product(w);
    if (nth!=workers || kind==strips::other || packed!=(use_repack && kind!=strips::down6)) {
        std::fprintf(stderr,"worker=%d/%d type=%s packed=%d K=%lld M=%lld experts=%lld\n",
            ith,nth,ggml_type_name(w->type),int(packed),(long long)w->ne[0],
            (long long)w->ne[1],(long long)w->ne[2]);
        require(false,"unexpected Granite singleton expert product or layout");
    }
    auto & c=local_counts();
    ++c.calls[kind];
    if ((mask&(1<<kind))==0) return __real_llmcpu_direct_experts(dst,ith,nth,packed);
    const bool ok=strips::compute(dst,ith,nth,packed,c.work);
    if (!ok) {
        const auto * x=dst->src[1];
        std::fprintf(stderr,"declined type=%s packed=%d K=%lld M=%lld nb=%zu,%zu,%zu X=%lld x %lld, stride=%zu\n",
            ggml_type_name(w->type),int(packed),(long long)w->ne[0],(long long)w->ne[1],
            w->nb[0],w->nb[1],w->nb[2],(long long)x->ne[0],(long long)x->ne[1],x->nb[1]);
        require(false,"declined candidate dispatch");
    }
    return true;
}

namespace {
