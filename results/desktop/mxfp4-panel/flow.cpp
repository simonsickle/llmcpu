// Synthetic 20B expert traffic on real GGML raw MUL_MAT_ID operators.
// The linker wrapper declines the panel on alternating control passes.
#include "repack.h"
#include "ggml-cpu.h"
#include "mx_panel.h"
#include <atomic>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <algorithm>
#include <array>
#include <chrono>
#include <sched.h>
#include <sys/mman.h>
#include <vector>

// 0 and 1 run control and candidate. Add 2 for an untimed audit.
static std::atomic<int> mode{0}, starts{0}, accepted{0};
extern "C" const void * __real_llmcpu_mx_panel_begin(const char *,int,int);
extern "C" const void * __wrap_llmcpu_mx_panel_begin(const char * q,int slots,int worker) {
    const int active=mode.load(std::memory_order_relaxed);
    const void * p=(active&1) ? __real_llmcpu_mx_panel_begin(q,slots,worker) : nullptr;
    if (active&2) {
        ++starts;
        if (p) ++accepted;
    }
    return p;
}
namespace {
using Clock=std::chrono::steady_clock;
using Weights=std::array<ggml_tensor *,72>;
constexpr size_t stride=90*17, bytes=2880*stride;
constexpr int matrices=72, k=2880, blocks=90, fan=4;
constexpr size_t bank=32*bytes, span=9*bank;
static_assert(span==1269043200 && sizeof(block_mxfp4)==17 && sizeof(block_q8_0)==34);

void check(bool ok,const char * why) {
    if (ok) return;
    std::fprintf(stderr,"FAIL %s\n",why);
    std::exit(1);
}

uint32_t word() {
    static uint32_t v=0x4821u;
    v^=v<<13;
    v^=v>>17;
    v^=v<<5;
    return v;
}

struct Storage {
    ggml_context * ctx;
    ggml_backend_buffer_t buffer;
    Weights raw{};
    char * base;
    Storage() {
        base=static_cast<char *>(mmap(nullptr,span,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0));
        check(base!=MAP_FAILED,"anonymous weight mapping");
        auto * data=reinterpret_cast<block_mxfp4 *>(base);
        for (size_t b=0;b<span/17;++b) {
            data[b].e=110+word()%19;
            for (int i=0;i<16;i+=4) {
                const auto v=word();
                std::memcpy(data[b].qs+i,&v,4);
            }
        }
        check(!mprotect(base,span,PROT_READ),"read-only weights");
        buffer=ggml_backend_cpu_buffer_from_ptr(base,span);
        check(buffer,"mapped CPU buffer");
        ggml_backend_buffer_set_usage(buffer,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ctx=ggml_init({256*ggml_tensor_overhead(),nullptr,true});
        for (int j=0;j<matrices;++j) {
            auto * w=ggml_new_tensor_3d(ctx,GGML_TYPE_MXFP4,k,k,32);
            check(ggml_backend_tensor_alloc(buffer,w,base+(j%9)*bank)==GGML_STATUS_SUCCESS,
                  "tensor placement");
            raw[j]=w;
        }
    }
    ~Storage() {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        munmap(base,span);
    }
};

struct Inputs {
    ggml_context * ctx;
    ggml_tensor * x[matrices], * ids[24];
    Inputs() {
        ctx=ggml_init({4u<<20,nullptr,false});
        for (int l=0;l<24;++l) {
            x[3*l]=x[3*l+1]=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,k,1);
            x[3*l+2]=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,k,4);
            ids[l]=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,4,1);
        }
    }
    ~Inputs() { ggml_free(ctx); }

    void update(int t) {
        // Three of four IDs repeat from one step to the next.
        for (int l=0;l<24;++l) {
            const int a=l/3;
            const int e[4]={a,8+a,16+(a+t/2)%8,24+(a+(t+1)/2)%8};
            for (int s=0;s<fan;++s) static_cast<int32_t *>(ids[l]->data)[s]=e[(s+t)%fan];
            for (int q:{0,2}) {
                auto * col=x[3*l+q];
                auto * p=static_cast<float *>(col->data);
                for (int i=0;i<col->ne[1]*k;++i) p[i]=float(int(word()%4097)-2048)/2048.f;
            }
        }
        for (int copy=0;copy<9;++copy) {
            uint32_t seen=0;
            for (int j=copy;j<matrices;j+=9) for (int s=0;s<fan;++s)
                seen|=uint32_t(1)<<static_cast<int32_t *>(ids[j/3]->data)[s];
            check(seen==UINT32_MAX,"duplicate or missing mapped reads");
        }
    }
};

struct Arm {
    ggml_context * ctx;
    ggml_tensor * out[matrices];
    ggml_cgraph * graph;
    ggml_cplan plan;
    std::vector<uint8_t> work;
    Arm(const Weights & weights,const Inputs & input,ggml_threadpool_t pool) {
        ctx=ggml_init({8u<<20,nullptr,false});
        graph=ggml_new_graph_custom(ctx,512,false);
        for (int j=0;j<matrices;++j) {
            out[j]=ggml_mul_mat_id(ctx,weights[j],input.x[j],input.ids[j/3]);
            ggml_build_forward_expand(graph,out[j]);
        }
        plan=ggml_graph_plan(graph,3,pool);
        check(plan.n_threads==3 && ggml_graph_n_nodes(graph)==matrices,"graph layout");
        work.resize(plan.work_size);
        plan.work_data=work.data();
    }
    ~Arm() { ggml_free(ctx); }
    long long run(int poison) {
        for (auto * y:out) std::memset(y->data,poison,ggml_nbytes(y));
        const auto start=Clock::now();
        check(ggml_graph_compute(graph,&plan)==GGML_STATUS_SUCCESS,"graph");
        const auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
        check(ns>0,"duration");
        return ns;
    }
};

void verify(int t,const Storage & model,const Inputs & input,const Arm & raw,const Arm & hot) {
    auto quant=ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
    auto dot=ggml_get_type_traits_cpu(GGML_TYPE_MXFP4)->vec_dot;
    for (int j=0;j<matrices;++j) {
        const auto * observed=static_cast<const float *>(hot.out[j]->data);
        check(!std::memcmp(raw.out[j]->data,observed,k*fan*sizeof(float)),"routed score mismatch");
        check(!model.raw[j]->extra,"unexpected weight attachment");
        const auto * ids=static_cast<const int32_t *>(input.ids[j/3]->data);
        for (int s=0;s<fan;++s) {
            alignas(64) block_q8_0 q[blocks];
            const auto * col=input.x[j];
            quant(static_cast<const float *>(col->data)+(s%col->ne[1])*k,q,k);
            const auto * src=static_cast<const char *>(model.raw[j]->data)+ids[s]*bytes;
            for (int r:{0,k-1,(t+1+443*j+521*s)%k}) {
                float want;
                dot(k,&want,0,src+r*stride,0,q,0,1);
                check(!std::memcmp(observed+s*k+r,&want,4),"independent dot");
            }
        }
    }
}

void simulate(int steps,int reverse,ggml_threadpool_t pool) {
    Storage model;
    Inputs inputs;
    inputs.update(0);
    Arm raw(model.raw,inputs,pool),panel(model.raw,inputs,pool);
    auto measure=[&](int state) {
        mode.store(state);
        auto ns=(state&1) ? panel.run(0xa5) : raw.run(0x5a);
        if (state&2) {
            check(starts.load()==72*4*3 && accepted.load()==((state&1)?72*4*3:0),"panel coverage");
            starts=0;
            accepted=0;
        }
        return ns;
    };
    measure(2);
    measure(3);
    verify(-1,model,inputs,raw,panel);
    for (int t=0;t<steps;++t) {
        inputs.update(t);
        const bool first=(t+reverse)%2;
        long long ns[2];
        ns[first]=measure(first);
        ns[!first]=measure(!first);
        verify(t,model,inputs,raw,panel);
        std::printf("%d %d %lld %lld %d\n",t,int(first),ns[0],ns[1],matrices*k*fan);
    }
    measure(3);
    measure(2);
    verify(steps,model,inputs,raw,panel);
}
} // namespace

int main(int argc,char ** argv) {
    check(argc==3,"flow steps reverse");
    const int steps=std::atoi(argv[1]),reverse=std::atoi(argv[2]);
    check(steps>=4 && steps<=128 && steps%2==0 && (reverse==0 || reverse==1),"shape");
    cpu_set_t set;
    check(!sched_getaffinity(0,sizeof(set),&set) && CPU_COUNT(&set)==3 &&
          CPU_ISSET(0,&set) && CPU_ISSET(2,&set) && CPU_ISSET(4,&set),"taskset -c 0,2,4");
    ggml_cpu_init();
    auto cfg=ggml_threadpool_params_default(3);
    cfg.cpumask[0]=cfg.cpumask[2]=cfg.cpumask[4]=true;
    cfg.strict_cpu=true;
    auto pool=ggml_threadpool_new(&cfg);
    check(pool,"pool");
    simulate(steps,reverse,pool);
    ggml_threadpool_free(pool);
}
