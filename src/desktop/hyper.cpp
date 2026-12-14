#include "hyper.hpp"
#include "rows.h"
#include "ggml-cpu-impl.h"
#include "ops.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <system_error>
#include <thread>

extern "C" {
bool llmcpu_use_f32();
void llmcpu_sigmoid8(int, float *, const float *, uint8_t *);
void llmcpu_hc4_separate(int, float *, const float *, const float *, int, const float *);
void llmcpu_hc4_fused(int, float *, const float *, const float *, int, const float *);
}

namespace {
constexpr int strip = 128;
constexpr uint32_t first=0x39800000, end=0x42000000, batch=512;
static_assert((end-first)%batch == 0);
using Reduce = decltype(&llmcpu_hc4_separate);

float sigmoid(float x) { return 1.f/(1.f+expf(-x)); }

// Establish which operation the pinned compiler emitted, independent
// of the settings used for this translation unit. For the last three
// terms, cancellation leaves 2^-47 with FMA and zero if rounded twice.
Reduce reduction() {
    ggml_compute_params params{};
    params.nth=1;
    ggml_tensor x{},g{},dst{};
    float a[4*8]{},w[4*8]{},y[8]{};
    for (auto * t : {&x,&g,&dst}) {
        t->type=GGML_TYPE_F32;
        t->ne[0]=8;
        t->ne[1]=t==&dst ? 1 : 4;
        t->ne[2]=t->ne[3]=1;
        t->nb[0]=4;
        for (int j=1; j<4; ++j) t->nb[j]=t->nb[j-1]*t->ne[j-1];
    }
    x.data=a;
    g.data=w;
    dst.data=y;
    dst.src[0]=&x;
    dst.src[1]=&g;
    ggml_set_op_params_f32(&dst,0,1.f);
    ggml_set_op_params_i32(&dst,1,1);
    for (int i=0; i<8; ++i) {
        a[i]=-0x1.000004p0f;
        const int j=i+8*(1+i%3);
        a[j]=0x1.000002p0f;
        w[j]=0x1p-22f;
    }
    ggml_compute_forward_dsv4_hc_pre(&params,&dst);
    for (float v : y) if (v!=y[0]) return nullptr;
    if (y[0]==0.f) return llmcpu_hc4_separate;
    if (y[0]==0x1p-47f) return llmcpu_hc4_fused;
    return nullptr;
}

unsigned first_bit(uint32_t mask) {
#ifdef _MSC_VER
    unsigned long bit;
    _BitScanForward(&bit,mask);
    return unsigned(bit);
#else
    return unsigned(__builtin_ctz(mask));
#endif
}

void corrected(int n, float * dst, const float * gate) {
    uint32_t flags[strip/32]{};
    llmcpu_sigmoid8(n/8,dst,gate,reinterpret_cast<uint8_t *>(flags));
    for (int i=0; i<n; i+=32) {
        for (uint32_t mask=flags[i/32]; mask; mask&=mask-1) {
            const int j=i+int(first_bit(mask));
            dst[j]=sigmoid(gate[j]);
        }
    }
}

// This is a check of a finite domain, not a claim about the accuracy
// of a particular vendor's expf. Refuse the vector path if any lane
// that bypasses the scalar fallback differs on this system. No prompt
// data enters the check. The fast interval excludes zero and subnormals.
bool verify_gate() {
    using Clock=std::chrono::steady_clock;
    const auto start=Clock::now();
    std::atomic<uint32_t> next{first};
    std::atomic<bool> failed{false};
    const auto check=[&] {
        alignas(64) float x[2*batch],y[2*batch];
        while (!failed.load(std::memory_order_relaxed)) {
            const auto pos=next.fetch_add(batch,std::memory_order_relaxed);
            if (pos>=end) break;
            for (uint32_t j=0; j<batch; ++j) {
                const auto word=pos+j;
                std::memcpy(x+j,&word,4);
                x[j+batch]=-x[j];
            }
            for (int i=0; i<2*int(batch); i+=strip) corrected(strip,y+i,x+i);
            for (uint32_t j=0; j<2*batch; ++j) if (y[j]!=sigmoid(x[j])) {
                failed.store(true,std::memory_order_relaxed);
                return;
            }
        }
    };
    std::array<std::thread,7> threads;
    try {
        for (auto & t : threads) t=std::thread(check);
    } catch (const std::system_error &) {
        // Complete the check with this thread and the workers available.
    }
    check();
    for (auto & t : threads) if (t.joinable()) t.join();
    const bool ready=!failed.load();
    if (std::getenv("LLMCPU_TRACE")) {
        const double ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
        std::fprintf(stderr,"llmcpu sigmoid check %s %.3f ms\n",ready ? "ready" : "disabled",ms);
    }
    return ready;
}
} // namespace

bool llmcpu_sigmoid_ready() {
    if (!llmcpu_use_f32() || (_mm_getcsr() & _MM_ROUND_MASK)!=_MM_ROUND_NEAREST) return false;
    static const bool ready=verify_gate();
    return ready;
}

bool llmcpu_sigmoid_values(int count, float * dst, const float * gate) {
    if (count<8 || count>strip || count%8 || !llmcpu_sigmoid_ready()) return false;
    corrected(count,dst,gate);
    return true;
}

bool llmcpu_mix_streams(const ggml_compute_params * params, ggml_tensor * dst, int mode) {
    if ((mode!=1 && mode!=2) || params->use_ref || !llmcpu_use_f32() ||
         !ggml_get_op_params_i32(dst,1) || dst->type!=GGML_TYPE_F32 ||
         !ggml_is_matrix(dst) || !ggml_is_contiguous(dst)) return false;
    const auto * src=dst->src[0], * gate=dst->src[1];
    const int64_t width=dst->ne[0],tokens=dst->ne[1];
    if (!src || !gate || src->type!=GGML_TYPE_F32 || gate->type!=GGML_TYPE_F32 ||
        !ggml_are_same_shape(src,gate) || src->ne[0]!=width || src->ne[1]!=4 ||
        src->ne[2]!=tokens || src->ne[3]!=1 || width<32 || width%32 || width>INT32_MAX/4 ||
        tokens<1 || !ggml_is_contiguous(src) || !ggml_is_contiguous(gate)) return false;
    static const auto reduce=reduction();
    if (!reduce) return false;
    const bool vector=mode==2 && llmcpu_sigmoid_ready();
    static const bool traced=[vector] {
        if (std::getenv("LLMCPU_TRACE")) {
            std::fprintf(stderr,"llmcpu four-stream mixer AVX2\n");
            if (vector) std::fprintf(stderr,"llmcpu guarded sigmoid AVX2\n");
        }
        return true;
    }();
    (void)traced;
    const float scale=ggml_get_op_params_f32(dst,0);
    const auto * x=static_cast<const float *>(src->data);
    const auto * g=static_cast<const float *>(gate->data);
    auto * out=static_cast<float *>(dst->data);
    alignas(64) float w[4*strip];
    const int64_t groups=width/32, total=groups*tokens;
    const int64_t stop=total*(params->ith+1)/params->nth;
    for (int64_t i=total*params->ith/params->nth; i<stop;) {
        const int64_t row=i/groups, col=i%groups;
        const int n=32*int(std::min<int64_t>({stop-i,groups-col,strip/32}));
        const int64_t first_in=4*width*row+32*col;
        for (int j=0; j<4; ++j) {
            const auto * in=g+first_in+j*width;
            auto * z=w+j*strip;
            if (vector) corrected(n,z,in);
            else for (int v=0; v<n; ++v) z[v]=sigmoid(in[v]);
        }
        reduce(n/8,out+32*i,x+first_in,w,int(width*4),&scale);
        i+=n/32;
    }
    return true;
}

extern "C" bool llmcpu_hc_pre(const ggml_compute_params * params, ggml_tensor * dst) {
    static const int mode=[] {
        const char * v=std::getenv("LLMCPU_HC_PRE");
        return v ? std::atoi(v) : 0;
    }();
    return mode && llmcpu_mix_streams(params,dst,mode);
}
