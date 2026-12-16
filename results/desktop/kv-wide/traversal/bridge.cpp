// Compare the same three functions as the sealed synthetic stride benchmark.
// Link the exact b13171 reducer and delegate the entire prefill to the real operator.
#include "ops.h"
#include "ggml-cpu.h"
#include "ggml-cpu-impl.h"
#include "vec.h"
#include "cpu.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <memory>

extern "C" {
bool llmcpu_kv_chunk(const ggml_compute_params *,ggml_tensor *,int64_t,int64_t,float *,int64_t,bool);
void __real_ggml_compute_forward_flash_attn_ext(const ggml_compute_params *,ggml_tensor *);
}
#include "helpers.inc"
#include "reducer.inc"
#include "guard.inc"

namespace stride_live {
constexpr int audit_bit=4;
std::atomic<int> state{-1};
std::atomic<bool> failed{false};
std::atomic<uint64_t> hits[9]{};

bool active() {
    auto yes=[](const char * name,const char * expected) {
        const char * value=std::getenv(name);
        return value && !std::strcmp(value,expected);
    };
    return yes("LLMCPU_STRIDE_TEST","1") && !std::getenv("LLMCPU_GROUPED_KV") &&
           yes("LLMCPU_KV512","1") && yes("LLMCPU_AVX512","512") &&
           yes("LLMCPU_STOCK","0") && llmcpu_avx512() && llmcpu_use_f32();
}

// Additional geometry checks for the exact study. The shipping KV gate and
// tensor checks still run. K and V must both have a 2,048-byte position stride.
bool shape(const ggml_compute_params * p,const ggml_tensor * dst) {
    if (!p || p->nth!=3 || p->ith<0 || p->ith>=p->nth || p->use_ref || !dst ||
        dst->ne[0]!=D || dst->ne[1]!=H || dst->ne[2]!=1 || dst->ne[3]!=1 ||
        dst->nb[0]!=4 || dst->nb[1]!=D*4) return false;
    const auto * q=dst->src[0], * k=dst->src[1], * v=dst->src[2], * m=dst->src[3];
    if (!q || !k || !v || !m || !q->data || !k->data || !v->data || !m->data ||
        q->type!=GGML_TYPE_F32 || q->nb[0]!=4 || q->nb[2]<4*D ||
        k->type!=GGML_TYPE_F16 || v->type!=GGML_TYPE_F16 ||
        k->nb[1]!=2*D*G || v->nb[1]!=2*D*G || k->nb[2]!=2*D || v->nb[2]!=2*D ||
        k->nb[0]!=2 || v->nb[0]!=2 || k->ne[3]!=1 || v->ne[3]!=1 ||
        v->ne[0]!=D || v->ne[2]!=G || kv_group_width(dst,1)!=2) return false;
    float op[3];
    std::memcpy(op,dst->op_params,sizeof(op));
    return std::isfinite(op[0]) && op[1]==0.f && op[2]==0.f && kv512::eligible(p,dst);
}
} // namespace stride_live

// Reset or choose the arm only between completed, synchronized graphs.
extern "C" int stride_mode(int mode,int audit) {
    using namespace stride_live;
    state.store(-1,std::memory_order_relaxed);
    failed.store(false,std::memory_order_relaxed);
    for (auto & h:hits) h.store(0,std::memory_order_relaxed);
    if (mode==-1) return !audit;
    if (mode<0 || mode>2 || audit<0 || audit>1 || !active()) return 0;
    state.store(mode|(audit ? audit_bit : 0),std::memory_order_release);
    return 1;
}

extern "C" int stride_counts(uint64_t * out) {
    using namespace stride_live;
    for (int i=0;i<9;++i) out[i]=hits[i].load(std::memory_order_relaxed);
    return !failed.load(std::memory_order_relaxed);
}

extern "C" void __wrap_ggml_compute_forward_flash_attn_ext(const ggml_compute_params * p,
                                                           ggml_tensor * dst) {
    using namespace stride_live;
    const int selection=state.load(std::memory_order_acquire);
    if (selection<0) return __real_ggml_compute_forward_flash_attn_ext(p,dst);
    constexpr size_t scratch=3*D+CACHE_LINE_SIZE_F32;
    constexpr size_t required=sizeof(float)*workers*(scratch+H*step);
    if (!shape(p,dst) || !p->wdata || p->wsize<required || !dst->data || !p->threadpool) {
        failed.store(true,std::memory_order_relaxed);
        return __real_ggml_compute_forward_flash_attn_ext(p,dst);
    }
    const int columns=int(dst->src[1]->ne[1]),span=(columns+p->nth-1)/p->nth;
    const int begin=p->ith*span,end=std::min(begin+span,columns);
    float * out=static_cast<float *>(p->wdata)+p->nth*scratch+p->ith*step;
    const int mode=selection&3;
    const bool audit=selection&audit_bit;
    const auto * mask=static_cast<const ggml_fp16_t *>(dst->src[3]->data);
    // The tile kernel checks every mask entry within the worker range. Reject
    // a gap crossing a worker boundary too. No new scan on the ordinary timer.
    const bool boundary=!begin || mask[begin-1]==0 || mask[begin]==0xfc00;
    const bool ok=(!mode || boundary) &&
        kv_grouped(mode,dst,begin,end,out,pitch,0,1,2,true);
    if (!ok) {
        failed.store(true,std::memory_order_relaxed);
        // Fill the same partial range even on failure before joining peers.
        llmcpu_kv_chunk(p,dst,begin,end,out,pitch,false);
    } else if (audit) {
        const int stop=tile48::visible_end(mask,begin,end);
        if (!boundary || stop<begin) {
            failed.store(true,std::memory_order_relaxed);
        } else {
            hits[mode].fetch_add(1,std::memory_order_relaxed);
            hits[3+mode].fetch_add(uint64_t(G)*(stop-begin),std::memory_order_relaxed);
            hits[6+mode].fetch_add(H*step,std::memory_order_relaxed);
            if (!p->ith) {
                static const bool once=[] {
                    if (std::getenv("LLMCPU_TRACE"))
                        std::fprintf(stderr,"llmcpu paired KV traversal AVX-512\n");
                    return true;
                }();
                (void)once;
            }
        }
    }
    ggml_barrier(p->threadpool);
    ggml_flash_attn_ext_reduce_partials(p,dst,p->nth,span);
}

extern "C" int stride_guard(int on) {
    ggml_cpu_init();
    need(!stride_mode(-2,1) && !stride_mode(3,0) && !stride_mode(-1,1) && !stride_mode(0,2),
         "invalid selection");
    need(stride_mode(-1,0),"prefill");
    for (int mode=0;mode<3;++mode)
        for (int audit=0;audit<2;++audit) need(stride_mode(mode,audit)==on,"switch");
    if (!on) {
        std::puts("PASS traversal disabled");
        return 0;
    }
    guards();
    auto layer=std::make_unique<Layer>();
    layer->set(2304,2049,11,0);
    ggml_compute_params p{};
    p.ith=1; p.nth=3;
    auto valid=[&]() { return stride_live::shape(&p,&layer->dst); };
    need(valid(),"valid shape");
    p.use_ref=true; need(!valid(),"reference"); p.use_ref=false;
    p.nth=4; need(!valid(),"workers"); p.nth=3;
    layer->k.nb[1]+=64; need(!valid(),"key stride"); layer->k.nb[1]-=64;
    layer->v.nb[2]+=64; need(!valid(),"head stride"); layer->v.nb[2]-=64;
    layer->dst.src[4]=&layer->q; need(!valid(),"sink"); layer->dst.src[4]=nullptr;
    layer->mask[2048]=0xfc00; need(!valid(),"visible"); layer->mask[2048]=0;
    need(valid(),"restore");
    std::puts("PASS traversal adapter");
    return 0;
}
