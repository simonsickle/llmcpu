// One GGUF, one context and one persistent pool. The linker interposes
// the opt-in switch in matrix.cpp and audits the actual partial products.
#include "llama.h"
#include "ggml-cpu-impl.h"
#include "rows.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <openssl/sha.h>
#include <sched.h>
#include <string>
#include <vector>

namespace {
constexpr int threads=3,width=151936;
using Clock=std::chrono::steady_clock;
using Ids=std::vector<llama_token>;
cpu_set_t allowed;
// Low bit selects the proposal. Zero means outside a request.
std::atomic<unsigned> mode{0};
unsigned epoch=0;
struct alignas(64) Ledger {
    int cpu=-1;
    int matrices=0,mapped=0,calls=0,panels=0;
    long long macs=0;
};
Ledger stats[threads];
thread_local Ledger *local=nullptr;

void need(bool ok,const char *msg) {
    if (!ok) {
        std::fprintf(stderr,"FAIL %s\n",msg);
        std::exit(2);
    }
}
int single_cpu() {
    cpu_set_t mask;
    CPU_ZERO(&mask);
    const int cpu=sched_getcpu();
    need(cpu>=0 && cpu<CPU_SETSIZE && !sched_getaffinity(0,sizeof(mask),&mask) &&
         CPU_COUNT(&mask)==1 && CPU_ISSET(cpu,&mask) && CPU_ISSET(cpu,&allowed),"strict worker affinity");
    return cpu;
}
template<class T> void array(const T &values) {
    std::cout << '[';
    bool first=true;
    for (auto v:values) {
        if (!first) std::cout << ',';
        std::cout << v;
        first=false;
    }
    std::cout << ']';
}
} // namespace

extern "C" {
bool __real_llmcpu_use_q8_tail(void);
bool __wrap_llmcpu_use_q8_tail(void) {
    const bool eligible=__real_llmcpu_use_q8_tail();
    return eligible && (mode.load(std::memory_order_relaxed)&1);
}
bool __real_llmcpu_dense_tensor(const ggml_compute_params *,int64_t,int64_t,int64_t,
    const void *,int64_t,const void *,int64_t,void *,int64_t,int,int,int,const ggml_tensor *);
bool __wrap_llmcpu_dense_tensor(const ggml_compute_params *p,int64_t m,int64_t n,int64_t k,
        const void *a,int64_t lda,const void *b,int64_t ldb,void *c,int64_t ldc,
        int at,int bt,int ct,const ggml_tensor *w) {
    const unsigned now=mode.load(std::memory_order_acquire);
    if (now && n>1 && at==GGML_TYPE_Q8_0) {
        need(p && p->nth==threads && p->ith>=0 && p->ith<threads && !p->use_ref,"worker index");
        static thread_local unsigned last=0;
        local=&stats[p->ith];
        if (last!=now) {
            need(local->cpu==-1,"duplicate worker");
            local->cpu=single_cpu();
            last=now;
        }
        need(local->cpu==sched_getcpu(),"worker migrated");
        need(w && w->buffer && w->data==a && !w->extra && bt==GGML_TYPE_Q8_0 && ct==GGML_TYPE_F32,
             "raw Q8_0 layout");
        const char *name=ggml_backend_buffer_name(w->buffer);
        need(name && (!std::strcmp(name,"CPU") || !std::strcmp(name,"CPU_Mapped")),"foreign buffer");
        ++local->matrices;
        local->mapped+=!std::strcmp(name,"CPU_Mapped");
    }
    return __real_llmcpu_dense_tensor(p,m,n,k,a,lda,b,ldb,c,ldc,at,bt,ct,w);
}
int __real_llmcpu_q8_tail512(int,const char *,size_t,int,const llmcpu_row *,int);
int __wrap_llmcpu_q8_tail512(int k,const char *w,size_t s,int m,const llmcpu_row *v,int n) {
    const int result=__real_llmcpu_q8_tail512(k,w,s,m,v,n);
    need((mode.load(std::memory_order_relaxed)&1) && local && n>=12 && n<=63 && n%16>=12,
         "tail call outside candidate");
    ++local->calls;
    if (result) {
        need(result==n,"incomplete tail");
        ++local->panels;
        local->macs+=32LL*k*m*n;
    }
    return result;
}
}

namespace {
struct Case {
    Ids input;
    std::vector<float> reference;
    Case(int n,const llama_vocab *vocab) {
        // Same log suffix as scripts/bench_desktop.py. Feed IDs directly.
        std::string text;
        for (int i=1;i<n/8+3;++i)
            text+="Query "+std::to_string(i)+" read "+std::to_string(17*i+9)+" rows from shard "+
                  std::to_string(i%11)+" in "+std::to_string(3+i*i%997)+" ms.\n";
        text+="Write a practical guide to investigating intermittent slow queries in a database. "
              "Explain each step and include concrete examples.\n\nA practical guide";
        Ids tokens(text.size()+8);
        const int total=llama_tokenize(vocab,text.data(),int(text.size()),tokens.data(),int(tokens.size()),true,false);
        need(total>=n,"prompt tokenization");
        input.assign(tokens.begin()+total-n,tokens.begin()+total);
        std::cout << "{\"kind\":\"input\",\"n\":" << n << ",\"ids\":";
        array(input);
        std::cout << "}\n";
    }

    void run(llama_context *ctx,llama_batch_ext *batch,int steps,int round,int place,int arm) {
        const int n=int(input.size());
        auto memory=llama_get_memory(ctx);
        llama_synchronize(ctx);
        llama_memory_clear(memory,true);
        need(llama_memory_seq_pos_max(memory,0)==-1,"stale KV");
        for (auto &entry:stats) entry=Ledger{};
        std::vector<float> scores(steps*width);
        std::vector<long long> times;
        Ids output;
        mode.store((++epoch<<1)|arm,std::memory_order_release);
        for (int step=0;step<steps;++step) {
            llama_batch_ext_clear(batch);
            const int first=step ? n+step-1 : 0;
            const int end=n+step;
            for (int i=first;i<end;++i) {
                const auto token=step ? output.back() : input[i];
                const llama_pos pos=i;
                const int j=llama_batch_ext_add_token(batch,0,token);
                need(j==i-first && llama_batch_ext_set_pos(batch,j,&pos) &&
                    llama_batch_ext_set_output_logits(batch,j,i==end-1),"batch construction");
            }
            const auto start=Clock::now();
            const int status=llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch);
            llama_synchronize(ctx);
            const auto elapsed=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
            need(!status && elapsed>0 && llama_memory_seq_pos_max(memory,0)==end-1,"decode status");
            times.push_back(elapsed);
            const auto *row=llama_get_logits_ith(ctx,-1);
            need(row && std::all_of(row,row+width,[](float x){return std::isfinite(x);}),"finite scores");
            std::copy_n(row,width,scores.begin()+step*width);
            output.push_back(llama_token(std::max_element(row,row+width)-row));
        }
        mode.store(0,std::memory_order_release);
        if (reference.empty()) {
            need(round==-1 && arm==0,"missing first control");
            reference=scores;
        }
        need(!std::memcmp(scores.data(),reference.data(),4*scores.size()),"FP32 mismatch");
        unsigned char digest[SHA256_DIGEST_LENGTH];
        need(SHA256(reinterpret_cast<const unsigned char *>(scores.data()),4*scores.size(),digest),"score hash");
        std::string sha;
        const char *hex="0123456789abcdef";
        for (auto c:digest) { sha+=hex[c>>4]; sha+=hex[c&15]; }
        std::array<int,threads> workers{};
        Ledger sum;
        for (int j=0;j<threads;++j) {
            const auto &entry=stats[j];
            need(entry.cpu>=0 && entry.matrices>0,"missing worker");
            workers[j]=entry.cpu;
            for (int i=0;i<j;++i) need(workers[i]!=workers[j],"CPU collision");
            sum.matrices+=entry.matrices;
            sum.mapped+=entry.mapped;
            sum.calls+=entry.calls;
            sum.panels+=entry.panels;
            sum.macs+=entry.macs;
        }
        const bool expected=arm && n%16>=12;
        need((sum.calls>0)==expected && (sum.panels>0)==expected && (sum.macs>0)==expected,"silent fallback");
        std::cout << "{\"kind\":\"trial\",\"n\":" << n << ",\"round\":" << round
                  << ",\"place\":" << place << ",\"arm\":" << arm << ",\"workers\":";
        array(workers);
        std::cout << ",\"matrix_workers\":" << sum.matrices << ",\"mapped_workers\":" << sum.mapped
                  << ",\"calls\":" << sum.calls << ",\"panels\":" << sum.panels
                  << ",\"panel_macs\":" << sum.macs << ",\"output\":";
        array(output);
        std::cout << ",\"logits_sha256\":\"" << sha << "\",\"ns\":";
        array(times);
        std::cout << "}" << std::endl;
    }
};
int number(const char *s,int lo,int hi) {
    char *end=nullptr;
    const long x=std::strtol(s,&end,10);
    need(end!=s && !*end && x>=lo && x<=hi,"integer argument");
    return int(x);
}
} // namespace

int main(int argc,char **argv) {
    need(argc>=5,"model GGUF ROUNDS STEPS LENGTH ...");
    const int rounds=number(argv[2],2,60),steps=number(argv[3],1,16);
    need(rounds%2==0 && __real_llmcpu_use_q8_tail(),"even rounds and opt-in AVX-512 VNNI");
    CPU_ZERO(&allowed);
    need(!sched_getaffinity(0,sizeof(allowed),&allowed) && CPU_COUNT(&allowed)==threads,"three allowed CPUs");
    llama_backend_init();
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=0;
    mp.load_mode=LLAMA_LOAD_MODE_MMAP;
    mp.lazy_mode=LLAMA_LAZY_MODE_AUTO;
    mp.use_extra_bufts=false;
    auto *model=llama_model_load_from_file(argv[1],mp);
    need(model && llama_model_n_layer(model)==28 && llama_model_n_embd(model)==1024 &&
         llama_vocab_n_tokens(llama_model_get_vocab(model))==width,"Qwen3 0.6B shape");
    auto cp=llama_context_default_params();
    cp.n_ctx=4096;
    cp.n_batch=cp.n_ubatch=256;
    cp.n_threads=cp.n_threads_batch=threads;
    auto *ctx=llama_init_from_model(model,cp);
    need(ctx && llama_get_memory(ctx) && llama_n_ubatch(ctx)==256 && llama_n_ctx(ctx)==4096 &&
         llama_n_threads(ctx)==threads && llama_n_threads_batch(ctx)==threads,"context");
    auto tp=ggml_threadpool_params_default(threads);
    tp.strict_cpu=true;
    tp.poll=0;
    std::fill_n(tp.cpumask,GGML_MAX_N_THREADS,false);
    for (int i=0;i<CPU_SETSIZE;++i) if (CPU_ISSET(i,&allowed)) {
        need(i<GGML_MAX_N_THREADS,"CPU index");
        tp.cpumask[i]=true;
    }
    auto *pool=ggml_threadpool_new(&tp);
    need(pool,"thread pool");
    llama_attach_threadpool(ctx,pool,nullptr);
    auto *batch=llama_batch_ext_init(ctx);
    need(batch,"batch");
    std::vector<Case> cases;
    for (int i=4;i<argc;++i) cases.emplace_back(number(argv[i],2,128),llama_model_get_vocab(model));
    const int size=int(cases.size());
    for (int round=-1;round<rounds;++round) for (int j=0;j<size;++j) {
        const int id=(j+std::max(0,round))%size;
        for (int place:{0,1}) cases[id].run(ctx,batch,steps,round,place,round<0 ? place : ((round+id+place)&1));
    }
    llama_batch_ext_free(batch);
    llama_detach_threadpool(ctx);
    ggml_threadpool_free(pool);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
