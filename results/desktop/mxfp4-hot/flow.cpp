// Synthetic 20B expert traffic on real GGML raw MUL_MAT_ID operators.
// Known hit rates let us distinguish cold conversion from sustained reuse.
#include "repack.h"
#include "ggml-cpu.h"
#include "mx_cache.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <sched.h>
#include <sys/mman.h>
#include <vector>

namespace {
using Clock=std::chrono::steady_clock;
using Cache=llmcpu::MxCache;
using Tile=llmcpu_mx_slot;
constexpr int matrices=72, k=2880, blocks=90, fan=4;
constexpr size_t bank=32*Tile::bytes, span=9*bank;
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
    Cache::Weights raw{},candidate{};
    char * base;
    Cache cache;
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
        for (int j=0;j<matrices;++j) for (auto * weights:{&raw,&candidate}) {
            auto * w=ggml_new_tensor_3d(ctx,GGML_TYPE_MXFP4,k,k,32);
            check(ggml_backend_tensor_alloc(buffer,w,base+(j%9)*bank)==GGML_STATUS_SUCCESS,
                  "tensor placement");
            (*weights)[j]=w;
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

    void update(int t,int stable) {
        // Eight aliases of each bank select disjoint physical experts.
        // Normally three of four IDs repeat, two forever and two changing
        // on alternating steps. After eight steps, keep 0/1/2 hot IDs.
        const int shift=t<8 ? 0 : 1+(t/8-1)%7;
        for (int l=0;l<24;++l) {
            const int a=l/3;
            const int e[4]={(a+(stable>=1 ? 0 : shift))%8,
                            8+(a+(stable>=2 ? 0 : shift))%8,
                            16+(a+t/2)%8,24+(a+(t+1)/2)%8};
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
    Arm(const Cache::Weights & weights,const Inputs & input,ggml_threadpool_t pool) {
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

int verify(int t,int stable,const Storage & model,const Inputs & input,const Arm & raw,const Arm & hot) {
    auto quant=ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
    auto dot=ggml_get_type_traits_cpu(GGML_TYPE_MXFP4)->vec_dot;
    int active=0;
    for (int j=0;j<matrices;++j) {
        const auto * observed=static_cast<const float *>(hot.out[j]->data);
        check(!std::memcmp(raw.out[j]->data,observed,k*fan*sizeof(float)),"routed score mismatch");
        check(!model.raw[j]->extra,"control cache attachment");
        const auto * m=static_cast<llmcpu_mx_matrix *>(model.candidate[j]->extra);
        if (t>=0) {
            check(m && !m->slot[0].audit && m->limit==2 && m->threshold==4,"settings");
            check(m->published.load()==(t>=3 ? 2 : 0),"promotion timing");
        }
        const auto * ids=static_cast<const int32_t *>(input.ids[j/3]->data);
        for (int i=0;i<(t>=3 ? 2 : 0);++i) {
            check(m->slot[i].expert==i*8+j/9,"stable assignment");
            for (auto & state:m->slot[i].state) check(state.load()==2,"missing conversion");
            active+=std::count(ids,ids+4,m->slot[i].expert);
        }
        for (int s=0;s<fan;++s) {
            alignas(64) block_q8_0 q[blocks];
            const auto * col=input.x[j];
            quant(static_cast<const float *>(col->data)+(s%col->ne[1])*k,q,k);
            const auto * src=static_cast<const char *>(model.raw[j]->data)+ids[s]*Tile::bytes;
            for (int r:{0,k-1,(t+1+443*j+521*s)%k}) {
                float want;
                dot(k,&want,0,src+r*Tile::stride,0,q,0,1);
                check(!std::memcmp(observed+s*k+r,&want,4),"independent dot");
            }
        }
    }
    check(active==(t<3 ? 0 : t<8 ? 144 : stable*72),"unexpected hot coverage");
    return active;
}

void simulate(int steps,int stable,int reverse,ggml_threadpool_t pool) {
    Storage model;
    Inputs inputs;
    inputs.update(0,stable);
    Arm raw(model.raw,inputs,pool),hot(model.candidate,inputs,pool);
    // Warm both graph objects while all their tensors are plain mmap views.
    raw.run(0x5a);
    hot.run(0xa5);
    verify(-1,stable,model,inputs,raw,hot);
    const auto before=Clock::now();
    check(model.cache.prepare(model.candidate,model.base,span),"cache binding");
    const auto setup=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-before).count();
    std::printf("%lld\n",(long long)setup);
    for (int t=0;t<steps;++t) {
        inputs.update(t,stable);
        const bool first=(t+reverse)%2;
        long long a,b;
        if (first) { b=hot.run(0xa5); a=raw.run(0x5a); }
        else { a=raw.run(0x5a); b=hot.run(0xa5); }
        const int active=verify(t,stable,model,inputs,raw,hot);
        std::printf("%d %d %lld %lld %d %d\n",t,int(first),a,b,active,matrices*k*fan);
    }
}
} // namespace

int main(int argc,char ** argv) {
    check(argc==4,"flow steps stable reverse");
    const int steps=std::atoi(argv[1]),stable=std::atoi(argv[2]),reverse=std::atoi(argv[3]);
    check(steps>=16 && steps<=256 && steps%2==0 && stable>=0 && stable<=2 &&
          (reverse==0 || reverse==1),"shape");
    cpu_set_t set;
    check(!sched_getaffinity(0,sizeof(set),&set) && CPU_COUNT(&set)==3 &&
          CPU_ISSET(0,&set) && CPU_ISSET(2,&set) && CPU_ISSET(4,&set),"taskset -c 0,2,4");
    ggml_cpu_init();
    auto cfg=ggml_threadpool_params_default(3);
    cfg.cpumask[0]=cfg.cpumask[2]=cfg.cpumask[4]=true;
    cfg.strict_cpu=true;
    auto pool=ggml_threadpool_new(&cfg);
    check(pool,"pool");
    simulate(steps,stable,reverse,pool);
    ggml_threadpool_free(pool);
}
