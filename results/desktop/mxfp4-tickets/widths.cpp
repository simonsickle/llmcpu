// Linux-only worker sweep. Only the raw row schedule changes.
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
std::atomic<unsigned> mode{0}, cpus{0}, calls{0}, prepared[2]{};
unsigned epoch=0;
constexpr int bands[]={0,64,160,320,480,960};
constexpr int order[]={0,1,5,2,4,3};  // even-order balanced Latin square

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
} // namespace

extern "C" {
int __real_llmcpu_mx_strip(int64_t);
int __wrap_llmcpu_mx_strip(int64_t tokens) {
    const auto now=mode.load(std::memory_order_relaxed);
    claim(now);
    if (now&8) {
        need((tokens==1 || tokens==2) && __real_llmcpu_mx_strip(tokens)==0,"default schedule");
        calls.fetch_add(1,std::memory_order_relaxed);
    }
    return bands[now&7];
}
#ifdef COUNT_PANELS
uint32_t __real_llmcpu_mxprepare512(int,void *,const llmcpu_row *,int);
uint32_t __wrap_llmcpu_mxprepare512(int pairs,void *packed,const llmcpu_row *v,int n) {
    need(pairs==45 && (n==1 || n==2),"panel shape");
    prepared[n-1].fetch_add(1,std::memory_order_relaxed);
    return __real_llmcpu_mxprepare512(pairs,packed,v,n);
}
#endif
}

namespace {
uint32_t word(uint32_t &state) {
    state^=state<<13;
    state^=state>>17;
    state^=state<<5;
    return state;
}

struct Routing {
    uint32_t bits[layers][2]{};
    unsigned unique=0, dual=0;

    void read(int inputs) {
        for (auto &r:bits) {
            for (int t=0;t<inputs;++t) {
                need(std::scanf("%8x",&r[t])==1 && __builtin_popcount(r[t])==4,"expected four experts");
            }
            dual+=__builtin_popcount(r[0]&r[1]);
            unique+=__builtin_popcount(r[0]|r[1]);
        }
        char extra;
        need(std::scanf(" %c",&extra)==EOF,"unexpected expert masks");
        std::printf("{\"kind\":\"masks\",\"values\":[");
        for (int l=0;l<layers;++l)
            std::printf("%s[\"%08x\",\"%08x\"]",l?",":"",bits[l][0],bits[l][1]);
        std::puts("]}");
    }
    int at(int l,int t,int index) const {
        auto mask=bits[l][t];
        for (int i=0;i<index;++i) mask&=mask-1;
        need(mask!=0,"route index");
        return __builtin_ctz(mask);
    }
} routing;

struct Storage {
    static constexpr int banks=matrices;
    const size_t bytes;
    char *base;
    ggml_backend_buffer_t buffer;
    ggml_context *ctx;
    std::vector<ggml_tensor *> weights;

    Storage() : bytes(size_t(banks)*bank_bytes) {
        base=static_cast<char *>(mmap(nullptr,bytes,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0));
        need(base!=MAP_FAILED,"matrix allocation");
        uint32_t seed=0x4152;
        // Populate one distinct matrix per active expert per projection.
        // Leave holes between selected expert IDs in the 32-expert bank.
        for (int j=0;j<matrices;++j) {
            const auto *mask=routing.bits[j/3];
            for (uint32_t used=mask[0]|mask[1];used;used&=used-1) {
                auto *w=reinterpret_cast<block_mxfp4 *>(base+j*bank_bytes+__builtin_ctz(used)*matrix);
                for (size_t i=0;i<matrix/17;++i) {
                    w[i].e=110+word(seed)%19;
                    for (int b=0;b<16;b+=4) {
                        const auto code=word(seed);
                        std::memcpy(w[i].qs+b,&code,4);
                    }
                }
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
    ggml_tensor *at(int j) const { return weights[j]; }
    ~Storage() {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        munmap(base,bytes);
    }
};

struct Graph {
    const Storage &storage;
    const int inputs, scores;
    ggml_context *ctx;
    ggml_cgraph *graph;
    ggml_tensor *x[matrices], *ids[layers], *y[matrices];
    ggml_cplan plan;
    std::vector<uint8_t> work;
    std::vector<float> ref[2];

    Graph(const Storage &s,int n,ggml_threadpool_t pool)
        : storage(s), inputs(n), scores(n*width*fan) {
        ctx=ggml_init({16u<<20,nullptr,false});
        need(ctx!=nullptr,"graph context");
        graph=ggml_new_graph_custom(ctx,512,false);
        for (int l=0;l<layers;++l) {
            ids[l]=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,fan,n);
            auto *route=static_cast<int32_t *>(ids[l]->data);
            for (int t=0;t<inputs;++t) for (int r=0;r<fan;++r) {
                const int index=(r+3*l+t)%fan;
                route[t*fan+r]=routing.at(l,t,index);
            }
            x[3*l]=x[3*l+1]=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,width,1,n);
            x[3*l+2]=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,width,fan,n);
            for (int j=3*l;j<3*l+3;++j) {
                uint32_t mask_now=0;
                for (int i=0;i<n*fan;++i) {
                    need(route[i]>=0 && route[i]<experts,"expert ID");
                    mask_now |= 1u<<route[i];
                }
                need(mask_now==(routing.bits[l][0]|routing.bits[l][1]),"expert union");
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
        mode.store((++epoch<<4) | (audit ? 8 : 0) | arm);
        cpus=0;
        calls=0; prepared[0]=prepared[1]=0;
        const auto start=std::chrono::steady_clock::now();
        const auto status=ggml_graph_compute(graph,&plan);
        const auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now()-start).count();
        need(status==GGML_STATUS_SUCCESS && ns>0 && cpus==0x15,"graph status or missing CPU");
        for (int j=0;j<matrices;++j)
            need(!std::memcmp(y[j]->data,ref[variant].data()+j*scores,scores*4),"stock row mismatch");
        if (audit) {
            need(calls==3*matrices,"worker schedule coverage");
#ifdef COUNT_PANELS
            const int strip=bands[arm];
            const unsigned one=3*(routing.unique-routing.dual), two=3*routing.dual;
            need(prepared[0]==one*(width/(strip?strip:64)) && prepared[1]==two*(width/(strip?strip:16)),
                 "activation coverage");
            std::printf("{\"kind\":\"check\",\"width\":%d,\"variant\":%d,\"mask\":%u,"
                        "\"panels\":[%u,%u],\"calls\":%u,\"scores\":%d}\n",strip,variant,
                        cpus.load(),prepared[0].load(),prepared[1].load(),calls.load(),matrices*scores);
#endif
        }
        return ns;
    }
};

void study(int inputs,int rounds,int reps) {
    routing.read(inputs);
    Storage storage;
    auto cfg=ggml_threadpool_params_default(3);
    cfg.cpumask[0]=cfg.cpumask[2]=cfg.cpumask[4]=true;
    cfg.strict_cpu=true;
    auto pool=ggml_threadpool_new(&cfg);
    need(pool!=nullptr,"thread pool");
    {
        Graph g(storage,inputs,pool);
        std::printf("{\"kind\":\"shape\",\"inputs\":%d,\"shared\":%u,"
                    "\"banks\":%d,\"distinct_bytes\":%zu}\n",inputs,routing.dual,
                    storage.banks,matrix*routing.unique*3);
#ifdef COUNT_PANELS
        need(rounds==0 && reps==0,"panel counts only");
        for (int direction:{0,1}) for (int i=0;i<6;++i)
            for (int v:{0,1}) g.run(direction ? 5-i : i,v,true);
#else
        need(rounds>0 && reps>0,"timing without panel wrappers");
        for (int a=0;a<6;++a) g.run(a,0,true);
        for (int r=0;r<rounds;++r) for (int pos=0;pos<6;++pos) {
            const int arm=(order[pos]+r)%6;
            for (int i:{0,1}) g.run(arm,i,false);
            std::vector<long long> times(reps);
            for (int i=0;i<reps;++i) times[i]=g.run(arm,i%2,false);
            std::printf("{\"kind\":\"sample\",\"round\":%d,\"width\":%d,\"scores\":%d,\"ns\":[",
                        r+1,bands[arm],(reps+2)*matrices*g.scores);
            for (int i=0;i<reps;++i) std::printf("%s%lld",i?",":"",times[i]);
            std::puts("]}");
            std::fflush(stdout);
        }
        for (int a=5;a>=0;--a) g.run(a,1,true);
#endif
    }
    ggml_threadpool_free(pool);
}
} // namespace

int main(int argc,char **argv) {
    need(argc==4,"graph inputs rounds reps");
    const int n=std::atoi(argv[1]),rounds=std::atoi(argv[2]),reps=std::atoi(argv[3]);
    need((n==1 || n==2) && (rounds==0 || rounds==6 || rounds==12) &&
         reps>=0 && reps<=16 && reps%2==0,"parameters");
    cpu_set_t set;
    CPU_ZERO(&set);
    need(!sched_getaffinity(0,sizeof(set),&set) && CPU_COUNT(&set)==3 &&
         CPU_ISSET(0,&set) && CPU_ISSET(2,&set) && CPU_ISSET(4,&set),"taskset -c 0,2,4");
    ggml_cpu_init();
    need(__real_llmcpu_mx_strip(n)==0 && llmcpu_avx512() &&
         llmcpu_use_pairs(GGML_TYPE_MXFP4,width,stride,64,n),"dispatch");
    study(n,rounds,reps);
}
