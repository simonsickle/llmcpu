// Linux-only paired replay. The linker switches only the two row kernels.
// Each graph contains the 72 GPT-OSS-shaped gate, up and down projections.
#include <cstddef>
#include "repack.h"
#include "ggml-cpu.h"
#include "mxrows_512.hpp"
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sched.h>
#include <sys/mman.h>
#include <vector>

namespace {
constexpr int width=2880, blocks=90, fan=4, experts=32, layers=24, matrices=layers*3;
constexpr size_t stride=17*blocks, matrix=width*stride, bank_bytes=matrix*experts;
static_assert(matrix==4406400 && sizeof(block_mxfp4)==17 && sizeof(block_q8_0)==34);
std::atomic<unsigned> mode{0}, cpus{0}, tiles[2]{}, prepared[2]{};
unsigned epoch=0;
int strip=0;

void need(bool ok,const char *msg) {
    if (!ok) {
        std::fprintf(stderr,"FAIL %s\n",msg);
        std::exit(2);
    }
}

// Check each worker's singleton affinity once per graph. Count all calls
// and panel preparations only in separate untimed passes.
void claim(unsigned now) {
    static thread_local unsigned last=0;
    if (last==now) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    const int cpu=sched_getcpu();
    need(!sched_getaffinity(0,sizeof(set),&set) && CPU_COUNT(&set)==1 &&
         (cpu==0 || cpu==2 || cpu==4) && CPU_ISSET(cpu,&set),"worker affinity");
    const unsigned bit=1u<<cpu;
    need(!(cpus.fetch_or(bit,std::memory_order_relaxed)&bit),"worker CPU collision");
    last=now;
}
template<int N>
bool candidate(int pairs,size_t pitch) {
    const unsigned now=mode.load(std::memory_order_relaxed);
    if (now&2) {
        need(pairs==45 && pitch==stride*((strip || N==1) ? 16 : 4),"row shape or strip changed");
        tiles[N-1].fetch_add(1,std::memory_order_relaxed);
    }
    return (now&1)!=0;
}
} // namespace

extern "C" {
llmcpu_mx_fn __real_llmcpu_mxvbmi_1, __real_llmcpu_mxvbmi_2;
uint32_t __real_llmcpu_mxprepare512(int,void *,const llmcpu_row *,int);
uint32_t __wrap_llmcpu_mxprepare512(int pairs,void *packed,const llmcpu_row *v,int n) {
    const auto now=mode.load(std::memory_order_relaxed);
    claim(now);
    if (now&2) {
        need(pairs==45 && (n==1 || n==2),"activation shape");
        prepared[n-1].fetch_add(1,std::memory_order_relaxed);
    }
    return __real_llmcpu_mxprepare512(pairs,packed,v,n);
}
void __wrap_llmcpu_mxvbmi_1(int pairs,float *out,const void *w,const void *q,size_t pitch) {
    if (candidate<1>(pairs,pitch)) __real_llmcpu_mxvbmi_1(pairs,out,w,q,pitch);
    else llmcpu_mxrows_1(pairs,out,w,q,pitch);
}
void __wrap_llmcpu_mxvbmi_2(int pairs,float *out,const void *w,const void *q,size_t pitch) {
    if (candidate<2>(pairs,pitch)) __real_llmcpu_mxvbmi_2(pairs,out,w,q,pitch);
    else llmcpu_mxrows_2(pairs,out,w,q,pitch);
}
}

namespace {
uint32_t word(uint32_t &state) {
    state^=state<<13;
    state^=state>>17;
    state^=state<<5;
    return state;
}

struct Storage {
    const int unique, sets, banks;
    const size_t bytes;
    char *base;
    ggml_backend_buffer_t buffer;
    ggml_context *ctx;
    std::vector<ggml_tensor *> weights;

    Storage(int count,bool hot) : unique(count), sets(hot ? 0 : (layers-1)/(experts/count)+1),
                                  banks(hot ? 1 : 3*sets), bytes(banks*bank_bytes) {
        base=static_cast<char *>(mmap(nullptr,bytes,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0));
        need(base!=MAP_FAILED,"matrix allocation");
        auto *w=reinterpret_cast<block_mxfp4 *>(base);
        uint32_t seed=0x4152;
        for (size_t i=0;i<bytes/17;++i) {
            w[i].e=110+word(seed)%19;
            for (int j=0;j<16;j+=4) {
                const auto code=word(seed);
                std::memcpy(w[i].qs+j,&code,4);
            }
        }
        need(!mprotect(base,bytes,PROT_READ),"read-only weight mapping");
        buffer=ggml_backend_cpu_buffer_from_ptr(base,bytes);
        need(buffer!=nullptr,"CPU buffer");
        ggml_backend_buffer_set_usage(buffer,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ctx=ggml_init({(banks+1)*ggml_tensor_overhead(),nullptr,true});
        need(ctx!=nullptr,"weight context");
        for (int i=0;i<banks;++i) {
            auto *a=ggml_new_tensor_3d(ctx,GGML_TYPE_MXFP4,width,width,experts);
            need(ggml_backend_tensor_alloc(buffer,a,base+i*bank_bytes)==GGML_STATUS_SUCCESS &&
                 !a->extra && a->nb[1]==stride && a->nb[2]==matrix,"weight layout");
            weights.push_back(a);
        }
    }
    int bank(int j) const { return sets ? j%int(weights.size()) : 0; }
    int offset(int layer) const { return sets ? (layer/sets)*unique : 0; }
    ggml_tensor *at(int j) const { return weights[bank(j)]; }
    ~Storage() {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        munmap(base,bytes);
    }
};

struct Graph {
    const Storage &storage;
    const int inputs, shared, scores;
    ggml_context *ctx;
    ggml_cgraph *graph;
    ggml_tensor *x[matrices], *ids[layers], *y[matrices];
    ggml_cplan plan;
    std::vector<uint8_t> work;
    std::vector<float> ref[2];

    Graph(const Storage &s,int n,int overlap,ggml_threadpool_t pool)
        : storage(s), inputs(n), shared(overlap), scores(n*width*fan) {
        ctx=ggml_init({16u<<20,nullptr,false});
        need(ctx!=nullptr,"graph context");
        graph=ggml_new_graph_custom(ctx,512,false);
        std::vector<uint32_t> touched(s.banks);
        for (int l=0;l<layers;++l) {
            ids[l]=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,fan,n);
            auto *route=static_cast<int32_t *>(ids[l]->data);
            for (int t=0;t<inputs;++t) for (int r=0;r<fan;++r) {
                const int index=(r+3*l+t)%fan;
                route[t*fan+r]=s.offset(l)+(t && index>=shared ? fan+index-shared : index);
            }
            x[3*l]=x[3*l+1]=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,width,1,n);
            x[3*l+2]=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,width,fan,n);
            for (int j=3*l;j<3*l+3;++j) {
                uint32_t mask_now=0;
                for (int i=0;i<n*fan;++i) {
                    need(route[i]>=0 && route[i]<experts,"expert ID");
                    mask_now |= 1u<<route[i];
                }
                need(__builtin_popcount(mask_now)==s.unique,"route overlap");
                auto &seen=touched[s.bank(j)];
                need(!s.sets || !(seen&mask_now),"streaming weights reused across projections");
                seen|=mask_now;
                y[j]=ggml_mul_mat_id(ctx,s.at(j),x[j],ids[l]);
                need(ggml_nbytes(y[j])==sizeof(float)*scores,"output layout");
                ggml_build_forward_expand(graph,y[j]);
            }
        }
        plan=ggml_graph_plan(graph,3,pool);
        need(plan.n_threads==3 && ggml_graph_n_nodes(graph)==matrices,"graph shape");
        work.resize(plan.work_size);
        plan.work_data=work.data();
        for (int variant=0;variant<2;++variant) {
            fill(variant);
            reference(variant);
        }
    }
    ~Graph() { ggml_free(ctx); }

    void fill(int variant) {
        uint32_t seed=0x5152+variant;
        for (int j=0;j<matrices;++j) if (j%3!=1) {
            auto *p=static_cast<float *>(x[j]->data);
            for (int64_t k=0;k<ggml_nelements(x[j]);++k)
                p[k]=float(int(word(seed)%8193)-4096)/4096.f;
        }
    }
    void reference(int variant) {
        const auto quant=ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
        const auto dot=ggml_get_type_traits_cpu(GGML_TYPE_MXFP4)->vec_dot;
        ref[variant].resize(size_t(matrices)*scores);
        for (int j=0;j<matrices;++j) {
            const auto *id=static_cast<const int32_t *>(ids[j/3]->data);
            const auto *x0=static_cast<const float *>(x[j]->data);
            const auto *w=static_cast<const char *>(storage.at(j)->data);
            const int slots=int(x[j]->ne[1]);
            for (int t=0;t<inputs;++t) for (int r=0;r<fan;++r) {
                alignas(64) block_q8_0 q[blocks];
                quant(x0+(t*slots+r%slots)*width,q,width);
                const int pos=fan*t+r;
                const auto *a=w+id[pos]*matrix;
                auto *out=ref[variant].data()+j*scores+pos*width;
                for (int row=0;row<width;++row) dot(width,out+row,0,a+row*stride,0,q,0,1);
            }
        }
    }
    long long run(int arm,int variant,bool audit) {
        fill(variant);
        for (auto *out:y) std::memset(out->data,0xff,ggml_nbytes(out));
        mode.store((++epoch<<2) | (audit ? 2 : 0) | arm);
        cpus=0;
        for (int i:{0,1}) { tiles[i]=0; prepared[i]=0; }
        const auto start=std::chrono::steady_clock::now();
        const auto status=ggml_graph_compute(graph,&plan);
        const auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now()-start).count();
        need(status==GGML_STATUS_SUCCESS && ns>0 && cpus==0x15,"graph status or missing CPU");
        for (int j=0;j<matrices;++j)
            need(!std::memcmp(y[j]->data,ref[variant].data()+j*scores,scores*4),"stock row mismatch");
        if (audit) {
            const unsigned one=matrices*(fan*inputs-2*shared), two=matrices*shared;
            need(tiles[0]==one*(width/4) && tiles[1]==two*(width/4),"row coverage");
            need(prepared[0]==one*(width/64) && prepared[1]==two*(width/(strip?64:16)),"activation coverage");
            std::printf("{\"kind\":\"check\",\"arm\":%d,\"variant\":%d,\"tiles\":[%u,%u],"
                        "\"panels\":[%u,%u],\"mask\":%u,\"scores\":%d}\n",arm,variant,tiles[0].load(),
                        tiles[1].load(),prepared[0].load(),prepared[1].load(),cpus.load(),matrices*scores);
        }
        return ns;
    }
};

void study(int inputs,int shared,bool hot,int rounds,int reps) {
    Storage storage(inputs*fan-shared,hot);
    auto cfg=ggml_threadpool_params_default(3);
    cfg.cpumask[0]=cfg.cpumask[2]=cfg.cpumask[4]=true;
    cfg.strict_cpu=true;
    auto pool=ggml_threadpool_new(&cfg);
    need(pool!=nullptr,"thread pool");
    {
        Graph g(storage,inputs,shared,pool);
        std::printf("{\"kind\":\"shape\",\"inputs\":%d,\"shared\":%d,\"hot\":%d,\"strip\":%d,"
                    "\"banks\":%d,\"distinct_bytes\":%zu}\n",inputs,shared,int(hot),strip,
                    storage.banks,matrix*storage.unique*(hot?1:matrices));
        for (int a:{0,1}) for (int i:{0,1}) g.run(a,i,true);
        for (int r=0;r<rounds;++r) for (int pos:{0,1}) {
            const int arm=pos^(r%4==1 || r%4==2);
            for (int i:{0,1}) g.run(arm,i,false);
            std::vector<long long> times(reps);
            for (int i=0;i<reps;++i) times[i]=g.run(arm,i%2,false);
            std::printf("{\"kind\":\"sample\",\"pair\":%d,\"arm\":%d,\"scores\":%d,\"ns\":[",
                        r+1,arm,(reps+2)*matrices*g.scores);
            for (int i=0;i<reps;++i) std::printf("%s%lld",i?",":"",times[i]);
            std::puts("]}");
            std::fflush(stdout);
        }
        for (int a:{1,0}) for (int i:{0,1}) g.run(a,i,true);
    }
    ggml_threadpool_free(pool);
}
} // namespace

int main(int argc,char **argv) {
    need(argc==6,"graph inputs shared hot rounds reps");
    const int n=std::atoi(argv[1]), s=std::atoi(argv[2]), hot=std::atoi(argv[3]);
    const int rounds=std::atoi(argv[4]), reps=std::atoi(argv[5]);
    need((n==1 && s==0) || (n==2 && s>=0 && s<=4),"route case");
    need((hot==0 || hot==1) && (rounds==1 || rounds==4 || rounds==8 || rounds==12) &&
         reps>=2 && reps<=16 && reps%2==0,"parameters");
    cpu_set_t set;
    CPU_ZERO(&set);
    need(!sched_getaffinity(0,sizeof(set),&set) && CPU_COUNT(&set)==3 &&
         CPU_ISSET(0,&set) && CPU_ISSET(2,&set) && CPU_ISSET(4,&set),"taskset -c 0,2,4");
    ggml_cpu_init();
    strip=llmcpu_mx_strip(n);
    need((!strip || strip==64) && llmcpu_mxvbmi_enabled() &&
         llmcpu_use_pairs(GGML_TYPE_MXFP4,width,stride,64,n),"dispatch");
    study(n,s,hot,rounds,reps);
}
