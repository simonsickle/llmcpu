// Linux-only paired decode probe at llama.cpp b13171.
#include "llama.h"
#include "q8single.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <map>
#include <openssl/sha.h>
#include <sched.h>
#include <string>
#include <time.h>
#include <unordered_map>
#include <utility>
#include <vector>

#ifndef TRACE62
#error "Set TRACE62 explicitly"
#endif

// b13171, src/llama-model.h. Use its internal test accessor, not model struct layout.
const std::vector<std::pair<std::string,ggml_tensor *>> & llama_internal_get_tensor_map(const llama_model *);

namespace {
using namespace single62;
constexpr int workers=3, prefix=8;
using Shape=std::pair<int,int>; // input blocks and output rows
using Dist=std::map<Shape,int>;
using Ids=std::vector<llama_token>;
static_assert(sizeof(float)==4 && sizeof(llama_token)==4);
std::atomic<int> phase{-1};
std::unordered_map<const void *,Shape> registered;
cpu_set_t allowed;
int vocab;
bool oss;

void require(bool ok,const char *why) {
    if (!ok) {
        std::fprintf(stderr,"Q8-single failure: %s\n",why);
        std::fflush(stderr);
        std::_Exit(2);
    }
}

int pinned() {
    cpu_set_t mask;
    CPU_ZERO(&mask);
    const int cpu=sched_getcpu();
    require(cpu>=0 && cpu<CPU_SETSIZE && !sched_getaffinity(0,sizeof(mask),&mask) &&
            CPU_COUNT(&mask)==1 && CPU_ISSET(cpu,&allowed) && CPU_ISSET(cpu,&mask),"affinity");
    return cpu;
}

void register_weights(const llama_model *m) {
    for (const auto &entry:llama_internal_get_tensor_map(m)) {
        const auto *w=entry.second;
        if (!w || w->type!=GGML_TYPE_Q8_0 || !ggml_is_matrix(w) || !w->data || !w->buffer || w->extra ||
            w->ne[0]%32 || w->ne[0]<512 || w->ne[0]>4096 || w->ne[1]<4 || w->ne[1]>INT32_MAX ||
            w->nb[0]!=34 || w->nb[1]!=34*size_t(w->ne[0]/32)) continue;
        const char *name=ggml_backend_buffer_name(w->buffer);
        if (!name || std::strcmp(name,"CPU_Mapped")) continue;
        const Shape s{int(w->ne[0]/32),int(w->ne[1])};
        require(registered.emplace(w->data,s).first->second==s,"inconsistent weight alias");
    }
    require(!registered.empty(),"no mapped Q8_0 weights");
}

#if TRACE62
struct Projection {
    Inputs input{};
    bool prepared=false;
    int grain=0,packs=0,kernels=0;
    std::vector<int> starts;
};
thread_local Projection *inside=nullptr;
#endif

struct alignas(64) Worker {
    int cpu=-1,visits=0,prepared=0,large=0,declines=0;
#if TRACE62
    std::array<Projection,197> projections;
#endif
};
std::array<Worker,workers> stats;
std::array<int,workers> assignment={-1,-1,-1};

void reset() {
    for (auto &s:stats) s.cpu=-1,s.visits=s.prepared=s.large=s.declines=0;
}

__attribute__((noinline)) bool execute(const Inputs &z,bool prepare,int grain) {
    Panel scratch; // lexical lifetime is exactly this one projection and worker
    return attempt(z,&scratch,prepare,grain,[](int first) {
#if TRACE62
        require(inside && inside->prepared,"unexpected ticket");
        inside->starts.push_back(first);
#else
        (void)first;
#endif
    });
}
} // namespace

extern "C" {
decltype(llmcpu_dense_packed) __real_llmcpu_dense_packed;
#if TRACE62
decltype(llmcpu_prepare_rows512) __real_llmcpu_prepare_rows512;
decltype(llmcpu_rows8_1) __real_llmcpu_rows8_1;
uint32_t __wrap_llmcpu_prepare_rows512(int k,void *panel,const llmcpu_row *v,int n,int zero) {
    const auto result=__real_llmcpu_prepare_rows512(k,panel,v,n,zero);
    if (inside) {
        const auto &z=inside->input;
        require(!result && panel && n==1 && k==z.k && zero==128 && v[0].input==z.x,
                "wrong physical activation pack");
        ++inside->packs;
        if (!inside->prepared) {
            const auto delta=v[0].output-static_cast<float *>(z.y);
            require(delta>=0 && delta<z.m,"ticket start");
            inside->starts.push_back(int(delta));
        }
    }
    return result;
}

void __wrap_llmcpu_rows8_1(int k,float *y,const void *w,const void *x,size_t stride) {
    if (inside) {
        require(inside->input.k==k && inside->packs && !inside->starts.empty() && stride,
                "unprepared eight-row call");
        ++inside->kernels;
    }
    __real_llmcpu_rows8_1(k,y,w,x,stride);
}
#endif

bool __wrap_llmcpu_dense_packed(const ggml_compute_params *p,int64_t m,int64_t n,int64_t k,
        const void *a,int64_t lda,const void *b,int64_t ldb,void *c,int64_t ldc,
        int at,int bt,int ct,const void *extra) {
    const auto current=[&] {
        return __real_llmcpu_dense_packed(p,m,n,k,a,lda,b,ldb,c,ldc,at,bt,ct,extra);
    };
    const int arm=phase.load(std::memory_order_acquire);
    if (arm<0 || at!=GGML_TYPE_Q8_0 || n!=1) return current();
    require(p && p->nth==workers && p->ith>=0 && p->ith<workers && p->threadpool && !p->use_ref,
            "worker count or reference mode");
    auto &record=stats[p->ith];
    if (!record.visits) record.cpu=pinned();
#if TRACE62
    require(record.cpu==sched_getcpu(),"worker migrated");
#endif
    const auto &weights=registered;
    const auto it=weights.find(a);
    require(!extra && it!=weights.end() && it->second.first==k && it->second.second==m &&
            lda==k && ldb>=k && ldc>=m && b && c && bt==GGML_TYPE_Q8_0 && ct==GGML_TYPE_F32,
            "unrecognized singleton tensor");
    const Inputs z{p,m,n,k,a,lda,b,ldb,c,ldc,at,bt,ct,extra};
    const bool head=m==vocab;
    const bool prepare=(arm&reuse) && m>=2*workers*normal;
    const bool extend=(arm&longer) && head;
    const int grain=extend ? wide : normal;
#if TRACE62
    require(!inside && record.visits<int(record.projections.size()),"unexpected nested matrix");
    inside=&record.projections[record.visits];
    inside->input=z;
    inside->grain=grain;
    inside->prepared=prepare;
    inside->packs=inside->kernels=0;
    inside->starts.clear();
#endif
    ++record.visits;
    bool used=false;
    if (prepare || extend) {
        used=execute(z,prepare,grain);
        if (!used) ++record.declines;
        if (used && prepare) ++record.prepared;
        if (used && extend) ++record.large;
    }
    const bool ok=used || current();
#if TRACE62
    inside=nullptr;
#endif
    require(ok,"mapped product declined");
    return true;
}
} // extern "C"

namespace {
struct Counts { int tickets=0,packs=0,kernels=0; };

Counts check_graph(int arm) {
    Counts sum;
    for (int i=0;i<workers;++i) {
        auto &s=stats[i];
        if (assignment[i]<0) assignment[i]=s.cpu;
        require(s.cpu>=0 && s.cpu==assignment[i],"worker ownership");
        for (int j=0;j<i;++j) require(assignment[j]!=s.cpu,"duplicate CPU");
        require(s.visits==(oss?97:197) && s.prepared==((arm&reuse)?(oss?49:197):0) &&
                s.large==int(bool(arm&longer)) && !s.declines,"missing assignment or candidate fallback");
    }
#if TRACE62
    Dist seen;
    for (int i=0;i<stats[0].visits;++i) {
        const auto &root=stats[0].projections[i];
        const auto &z=root.input;
        const llmcpu::Q8RowPlan plan(int(z.m),workers,8,root.grain);
        ++seen[{int(z.k),int(z.m)}];
        std::vector<int> starts;
        int packs=0,calls=0,want_calls=0;
        for (auto &s:stats) {
            const auto &event=s.projections[i];
            require(event.input.a==z.a && event.input.x==z.x && event.input.y==z.y &&
                    event.input.k==z.k && event.input.m==z.m && event.prepared==root.prepared &&
                    event.grain==root.grain && !event.starts.empty(),"inconsistent projection");
            require(event.packs==(event.prepared?1:int(event.starts.size())),"pack count per worker");
            starts.insert(starts.end(),event.starts.begin(),event.starts.end());
            packs+=event.packs;
            calls+=event.kernels;
        }
        require(int(starts.size())==plan.jobs,"ticket count");
        std::sort(starts.begin(),starts.end());
        for (int j=0;j<plan.jobs;++j) {
            require(starts[j]==plan[j].first,"missing or duplicated output strip");
            want_calls+=plan[j].rows/8;
        }
        require(calls==want_calls,"physical AVX-512 kernel count");
        sum.tickets+=plan.jobs;
        sum.packs+=packs;
        sum.kernels+=calls;
    }
    const Dist qwen={{{32,151936},1},{{32,2048},28},{{32,1024},56},
                     {{64,1024},28},{{32,3072},56},{{96,1024},28}};
    const Dist gpt={{{90,201088},1},{{90,4096},24},{{128,2880},24},{{90,512},48}};
    require(seen==(oss?gpt:qwen),"projection shape census");
#endif
    return sum;
}

long long clock_ns(clockid_t clock) {
    timespec stamp{};
    require(clock_gettime(clock,&stamp)==0,"clock");
    return stamp.tv_sec*1000000000LL+stamp.tv_nsec;
}

template<class T> void array(const T &values) {
    std::cout<<'[';
    bool first=true;
    for (const auto &value:values) {
        if (!first) std::cout<<',';
        std::cout<<value;
        first=false;
    }
    std::cout<<']';
}

int number(const char *s,int lo,int hi) {
    char *end=nullptr;
    const long x=std::strtol(s,&end,10);
    require(s!=end && !*end && x>=lo && x<=hi,"numeric argument");
    return int(x);
}

struct Replay {
    llama_context *ctx;
    llama_batch_ext *batch;
    int steps;
    Ids input;
    std::vector<float> truth;

    void run(int round,int arm) {
        const auto memory=llama_get_memory(ctx);
        llama_synchronize(ctx);
        llama_memory_clear(memory,false);
        require(llama_memory_seq_pos_max(memory,0)==-1,"old KV");
        std::vector<int> top;
        std::vector<std::string> hashes;
        std::vector<long long> wall,cpu;
        std::vector<Counts> counts;
        for (int step=0;step<=steps;++step) {
            llama_batch_ext_clear(batch);
            const int start=step?prefix+step-1:0;
            const int end=prefix+step;
            for (int i=start;i<end;++i) {
                const llama_pos pos=i;
                const auto id=step ? top.back() : input[i];
                int j=llama_batch_ext_add_token(batch,0,id);
                require(j==i-start && llama_batch_ext_set_pos(batch,j,&pos) &&
                        llama_batch_ext_set_output_logits(batch,j,i+1==end),"batch inputs");
            }
            reset();
            phase.store(step?arm:-1,std::memory_order_release);
            const bool timed=!TRACE62 && step>0 && round>=0;
            const auto w0=timed?clock_ns(CLOCK_MONOTONIC_RAW):0;
            const auto c0=timed?clock_ns(CLOCK_PROCESS_CPUTIME_ID):0;
            const auto status=llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch);
            llama_synchronize(ctx);
            const auto c1=timed?clock_ns(CLOCK_PROCESS_CPUTIME_ID):0;
            const auto w1=timed?clock_ns(CLOCK_MONOTONIC_RAW):0;
            phase.store(-1,std::memory_order_release);
            if (timed) {
                wall.push_back(w1-w0);
                cpu.push_back(c1-c0);
            }
            require(!status && llama_memory_seq_pos_max(memory,0)==end-1,"decode status or KV extent");
            if (step) counts.push_back(check_graph(arm));
            if (!step && registered.empty()) register_weights(llama_get_model(ctx));
            auto *row=llama_get_logits_ith(ctx,-1);
            require(row && std::all_of(row,row+vocab,[](float x){return std::isfinite(x);}),"finite vocabulary");
            auto *ref=truth.data()+size_t(step)*vocab;
            if (round==-2) std::memcpy(ref,row,4ull*vocab);
            require(!std::memcmp(ref,row,4ull*vocab),"full vocabulary mismatch");
            top.push_back(int(std::max_element(row,row+vocab)-row));
            unsigned char hash[SHA256_DIGEST_LENGTH];
            SHA256(reinterpret_cast<const unsigned char *>(row),4ull*vocab,hash);
            std::string hex;
            for (unsigned byte:hash) {
                const char *digits="0123456789abcdef";
                hex+=digits[byte>>4];
                hex+=digits[byte&15];
            }
            hashes.push_back("\""+hex+"\"");
        }
#if TRACE62
        std::fprintf(stderr,"llmcpu Q8_0 singleton audited AVX-512 VNNI arm=%d steps=%d packs=%d tickets=%d kernels=%d\n",
                     arm,steps,counts[0].packs,counts[0].tickets,counts[0].kernels);
#endif
        std::cout<<"{\"round\":"<<round<<",\"arm\":"<<arm<<",\"workers\":";
        array(assignment);
        std::cout<<",\"top\":";
        array(top);
        std::cout<<",\"scores\":";
        array(hashes);
        std::cout<<",\"wall_ns\":";
        array(wall);
        std::cout<<",\"cpu_ns\":";
        array(cpu);
        std::cout<<",\"trace\":[";
#if TRACE62
        for (int i=0;i<steps;++i) {
            if (i) std::cout<<',';
            std::cout<<"["<<counts[i].tickets<<','<<counts[i].packs<<','<<counts[i].kernels<<']';
        }
#endif
        std::cout<<"]}"<<std::endl;
    }
};
} // namespace

int main(int argc,char **argv) {
    require(argc==5,"model GGUF qwen|oss steps rounds");
    oss=!std::strcmp(argv[2],"oss");
    require(oss || !std::strcmp(argv[2],"qwen"),"model name");
    const int steps=number(argv[3],1,64),rounds=number(argv[4],0,64);
    require((TRACE62 ? rounds==0 : rounds>0 && rounds%4==0) && bool(std::getenv("LLMCPU_TRACE"))==bool(TRACE62),
            "wrong trace/timer invocation");
    CPU_ZERO(&allowed);
    require(!sched_getaffinity(0,sizeof(allowed),&allowed) && CPU_COUNT(&allowed)==workers &&
            CPU_ISSET(0,&allowed) && CPU_ISSET(2,&allowed) && CPU_ISSET(4,&allowed),"pin CPUs 0,2,4");
    llama_backend_init();
    ggml_backend_load_all();
    require(available() && !ggml_is_numa(),"AVX-512 VNNI and normal row queue required");
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=0;
    mp.load_mode=LLAMA_LOAD_MODE_MMAP;
    mp.lazy_mode=LLAMA_LAZY_MODE_AUTO;
    mp.use_extra_bufts=false;
    auto *model=llama_model_load_from_file(argv[1],mp);
    require(model && llama_model_n_layer(model)==(oss?24:28) &&
            llama_model_n_embd(model)==(oss?2880:1024),"model shape");
    const auto *tokenizer=llama_model_get_vocab(model);
    vocab=llama_vocab_n_tokens(tokenizer);
    require(vocab==(oss?201088:151936),"vocabulary shape");
    auto cp=llama_context_default_params();
    cp.n_ctx=512;
    cp.n_batch=cp.n_ubatch=64;
    cp.n_threads=cp.n_threads_batch=workers;
    auto *ctx=llama_init_from_model(model,cp);
    require(ctx && llama_get_memory(ctx) && llama_n_ctx(ctx)==512 && llama_n_ubatch(ctx)==64,"context");
    auto tp=ggml_threadpool_params_default(workers);
    std::fill_n(tp.cpumask,GGML_MAX_N_THREADS,false);
    for (int cpu:{0,2,4}) tp.cpumask[cpu]=true;
    tp.strict_cpu=true;
    tp.poll=0;
    auto *pool=ggml_threadpool_new(&tp);
    require(pool,"threadpool");
    llama_attach_threadpool(ctx,pool,nullptr);
    auto *batch=llama_batch_ext_init(ctx);
    require(batch,"batch");
    const std::string text="Give a brief explanation of how a CPU cache works. A CPU cache";
    Ids ids(text.size()+16);
    int count=llama_tokenize(tokenizer,text.data(),int(text.size()),ids.data(),int(ids.size()),true,false);
    require(count>=prefix,"prefix tokenization");
    Ids prompt(ids.begin()+count-prefix,ids.begin()+count);
    std::cout<<"{\"trace\":"<<(TRACE62?"true":"false")<<",\"width\":"<<vocab<<",\"prefix\":";
    array(prompt);
    std::cout<<"}"<<std::endl;
    Replay r{ctx,batch,steps,prompt,std::vector<float>(size_t(steps+1)*vocab)};
    r.run(-2,0);
    for (int a=0;a<4;++a) r.run(-1,a);
    // Williams design. Each arm occupies every position in each four-round cycle.
    constexpr int order[]={0,1,3,2};
    for (int round=0;round<rounds;++round)
        for (int offset:order) r.run(round,(round+offset)%4);
    llama_batch_ext_free(batch);
    llama_detach_threadpool(ctx);
    ggml_threadpool_free(pool);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}

