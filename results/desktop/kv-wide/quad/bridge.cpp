// Experiment-only adapter. Link GNU --wrap at the external flash operator.
// Identical b13171 split layout and reducer for all three measured arms.
#include "ops.h"
#include "ggml-cpu.h"
#include "ggml-cpu-impl.h"
#include "vec.h"
#include "cpu.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>

extern "C" {
bool llmcpu_use_f32();
bool llmcpu_kv_chunk(const ggml_compute_params *, ggml_tensor *, int64_t, int64_t, float *, int64_t, bool);
int kvwide_mode(int,int);
void kvwide_counts(uint64_t *);
void __real_ggml_compute_forward_flash_attn_ext(const ggml_compute_params *,ggml_tensor *);
}
#include "kernel.inc"
#include "reducer.inc"

namespace {
constexpr int audit_bit = 4;
std::atomic<int> state{-1};
std::atomic<bool> failed{false};
std::atomic<uint64_t> hits[5]{};

bool active() {
    auto yes=[](const char *name, const char *value) {
        const auto * s=std::getenv(name);
        return s && !std::strcmp(s,value);
    };
    return yes("LLMCPU_QUAD_TEST","1") && yes("LLMCPU_GROUPED_KV","1") &&
           yes("LLMCPU_KV512","1") && yes("LLMCPU_AVX512","512") &&
           yes("LLMCPU_STOCK","0") && llmcpu_avx512() && llmcpu_use_f32();
}
}

// The controller switches policies only between synchronized graphs.
// Modes -1,0,1,2 mean ordinary prefill, plain, paired and four-head.
extern "C" int quad_mode(int mode,int trace) {
    state.store(-1,std::memory_order_relaxed);
    failed.store(false,std::memory_order_relaxed);
    for (auto & count:hits) count.store(0,std::memory_order_relaxed);
    if (!kvwide_mode(0,0) || mode < -1 || mode>2 || trace<0 || trace>1) return 0;
    if (mode==-1) return !trace;
    if (!active() || !kvwide_mode(mode==1,trace)) return 0;
    state.store(mode | (trace ? audit_bit : 0),std::memory_order_release);
    return 1;
}

extern "C" int quad_counts(uint64_t * out) {
    // First three are successful chunk counts, then four-head K/V rows,
    // then the four existing counters [F16C K,V and AVX-512 K,V].
    for (int i=0;i<5;++i) out[i]=hits[i].load(std::memory_order_relaxed);
    kvwide_counts(out+5);
    return !failed.load(std::memory_order_relaxed);
}

extern "C" void __wrap_ggml_compute_forward_flash_attn_ext(const ggml_compute_params * p, ggml_tensor * dst) {
    const int selection=state.load(std::memory_order_acquire);
    if (selection<0) return __real_ggml_compute_forward_flash_attn_ext(p,dst);
    using namespace quad;
    constexpr size_t scratch = 3*width + CACHE_LINE_SIZE_F32;
    constexpr size_t record = 2+width;
    constexpr size_t required = sizeof(float)*3*(scratch+heads*record);
    if (!eligible(p,dst) || !p->wdata || p->wsize<required || !dst->data || !p->threadpool) {
        // Unsupported operations invalidate the whole measurement.
        failed.store(true,std::memory_order_relaxed);
        return __real_ggml_compute_forward_flash_attn_ext(p,dst);
    }

    const auto columns=dst->src[1]->ne[1];
    const int64_t span=(columns+p->nth-1)/p->nth;
    const int64_t begin=p->ith*span, end=std::min(begin+span,columns);
    const int64_t stride=p->nth*record;
    float * out=static_cast<float *>(p->wdata)+p->nth*scratch+p->ith*record;
    const int mode=selection&3;
    const bool audit=selection&audit_bit;
    uint64_t rows[2]{};
    bool ok;
    if (mode==2) {
        ok=audit ? chunk<true>(dst,begin,end,out,stride,rows) :
                   chunk<false>(dst,begin,end,out,stride,rows);
    } else {
        // The original entry returns false for the ordinary chunk.
        ok=llmcpu_kv_chunk(p,dst,begin,end,out,stride,mode==1)==(mode==1);
    }
    if (!ok) {
        failed.store(true,std::memory_order_relaxed);
        llmcpu_kv_chunk(p,dst,begin,end,out,stride,false);
    } else if (audit) {
        hits[mode].fetch_add(1,std::memory_order_relaxed);
        if (mode==2) {
            hits[3].fetch_add(rows[0],std::memory_order_relaxed);
            hits[4].fetch_add(rows[1],std::memory_order_relaxed);
        }
    }
    ggml_barrier(p->threadpool);
    ggml_flash_attn_ext_reduce_partials(p,dst,p->nth,span);
}

// Compile the native checks against the very same kernel instance.
#include "guard.inc"
