// Exercise a real b13171 packed expert graph with several routing patterns.
#include "repack.h"
#include "ggml-cpu.h"
#include "ggml-alloc.h"
#include "routes.hpp"
#include "cpu.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

extern "C" void stock_mxfp4(int,float *,size_t,const void *,const void *,int,int);
constexpr int n_experts=32, k=2880, n_rows=2880, fan=4, blocks=k/32;
constexpr int selected[fan]={3,1,0,2};
static_assert(sizeof(block_mxfp4)==17 && sizeof(block_q8_0)==34);

[[noreturn]] static void fail(const char *message) {
    std::fprintf(stderr,"FAIL: %s\n",message);
    std::exit(1);
}

struct Weights {
    ggml_context *ctx;
    ggml_tensor *w;
    ggml_backend_buffer_t buffer;
    std::vector<block_mxfp4> raw;
    Weights():raw(n_experts*n_rows*blocks) {
        std::mt19937 g(3021);
        for (auto &b:raw) {
            b.e=112+g()%15;
            for (int i=0;i<16;i+=4) {
                const uint32_t v=g();
                std::memcpy(b.qs+i,&v,sizeof(v));
            }
        }
        ctx=ggml_init({2*ggml_tensor_overhead(),nullptr,true});
        w=ggml_new_tensor_3d(ctx,GGML_TYPE_MXFP4,k,n_rows,n_experts);
        buffer=ggml_backend_alloc_ctx_tensors_from_buft(ctx,ggml_backend_cpu_repack_buffer_type());
        if (!buffer || !w->extra || ggml_nbytes(w)!=raw.size()*17) fail("x8 allocation");
        ggml_backend_tensor_set(w,raw.data(),0,ggml_nbytes(w));
    }
    ~Weights() { ggml_backend_buffer_free(buffer); ggml_free(ctx); }
};

static int checked,different,unselected;

static void test(const Weights &w,int slots,int tokens,int workers,ggml_threadpool_t pool,bool active) {
    auto *ctx=ggml_init({8u<<20,nullptr,false});
    auto *x=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,k,slots,tokens);
    auto *ids=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,fan,tokens);
    auto *dst=ggml_mul_mat_id(ctx,w.w,x,ids);
    std::mt19937 g(4981+slots*17+tokens);
    auto *p=static_cast<float *>(x->data);
    for (int i=0;i<tokens*slots*k;++i) p[i]=float(int(g()%8193)-4096)/4096.f;
    auto *index=static_cast<int32_t *>(ids->data);
    for (int t=0;t<tokens;t++) for (int s=0;s<fan;s++) {
        // The same experts repeatedly receive different slots. At 33
        // tokens spread the tail over fresh experts to exercise gaps.
        const int bank=t<19 ? 0 : 1+t%7;
        const bool none=tokens>16 && s==2 && t%7==1;
        index[t*fan+s]=none ? -1 : selected[(s+t)%fan]+bank*fan;
    }
    if (llmcpu_mx_mapped(dst,true,false,1)!=active || llmcpu_mx_mapped(dst,false,false,1) ||
        llmcpu_mx_mapped(dst,true,true,1)) fail("dispatch predicate");
    ids->ne[0]=3;
    if (llmcpu_mx_mapped(dst,true,false,1)) fail("three experts accepted");
    ids->ne[0]=fan;
    auto *graph=ggml_new_graph_custom(ctx,16,false);
    ggml_build_forward_expand(graph,dst);
    auto plan=ggml_graph_plan(graph,workers,pool);
    if (plan.n_threads!=workers) fail("thread count");
    std::vector<uint8_t> scratch(plan.work_size);
    plan.work_data=scratch.data();
    std::memset(dst->data,0xff,ggml_nbytes(dst));
    if (ggml_graph_compute(graph,&plan)!=GGML_STATUS_SUCCESS) fail("graph");
    auto quant=ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
    auto dot=ggml_get_type_traits_cpu(GGML_TYPE_MXFP4)->vec_dot;
    std::vector<float> mapped(n_rows),packed(n_rows);
    for (int t=0;t<tokens;t++) for (int s=0;s<fan;s++) {
        const int e=index[t*fan+s];
        if (e<0) {
            ++unselected;
            std::fill_n(mapped.data(),n_rows,0.f);
            std::fill_n(packed.data(),n_rows,0.f);
        } else {
            alignas(64) block_q8_0 q[blocks];
            quant(p+(slots*t+s%slots)*k,q,k);
            const auto *src=w.raw.data()+size_t(e)*n_rows*blocks;
            for (int i=0;i<n_rows;i++) dot(k,mapped.data()+i,0,src+i*blocks,0,q,0,1);
            const void *a=static_cast<const char *>(w.w->data)+e*w.w->nb[2];
            stock_mxfp4(k,packed.data(),n_rows,a,q,1,n_rows);
        }
        const auto *got=static_cast<const float *>(dst->data)+(t*fan+s)*n_rows;
        const auto &expected=active ? mapped : packed;
        for (int i=0;i<n_rows;i++) {
            ++checked;
            different+=std::memcmp(mapped.data()+i,packed.data()+i,sizeof(float))!=0;
            if (std::memcmp(got+i,expected.data()+i,sizeof(float))) {
                std::fprintf(stderr,"workers=%d slots=%d tokens=%d t=%d slot=%d row=%d got=%a want=%a\n",
                             workers,slots,tokens,t,s,i,got[i],expected[i]);
                fail("GGML output");
            }
        }
    }
    ggml_free(ctx);
}

int main(int argc,char **argv) {
    if (argc!=2 || (std::strcmp(argv[1],"0") && std::strcmp(argv[1],"1"))) fail("expected 0 or 1");
    const bool active=argv[1][0]=='1';
    ggml_cpu_init();
    Weights w;
    int graphs=0;
    for (int n:{1,3}) {
        auto cfg=ggml_threadpool_params_default(n);
        cfg.cpumask[0]=true;
        if (n==3) cfg.cpumask[2]=cfg.cpumask[4]=true;
        cfg.strict_cpu=true;
        auto pool=ggml_threadpool_new(&cfg);
        if (!pool) fail("pool");
        for (int slots:{1,4}) for (int count:{1,2,3,4,5,16,17,33}) {
            if ((!active || n==1) && count!=1 && count!=5) continue;
            test(w,slots,count,n,pool,active);
            ++graphs;
        }
        ggml_threadpool_free(pool);
    }
    if (!different || (active && !unselected)) fail("insufficient coverage");
    std::printf("PASS active=%d graphs=%d FP32=%d mapped_vs_packed=%d inactive=%d\n",
                int(active),graphs,checked,different,unselected);
}
