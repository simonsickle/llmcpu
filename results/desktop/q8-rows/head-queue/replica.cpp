// Linux b13171, one executable for guard, byte-for-byte replay and paired runs.
#include <cstddef>
#include "repack.h"
#include "llama.h"
#include "ggml-cpu.h"
#include "ggml-cpu-impl.h"
#include "ggml-backend.h"
#include "rows.h"
#include "tiles.hpp"
#include "cpu.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <openssl/sha.h>
#include <random>
#include <sched.h>
#include <string>
#include <sys/resource.h>
#include <time.h>
#include <utility>
#include <vector>

const std::vector<std::pair<std::string,ggml_tensor *>> & llama_internal_get_tensor_map(const llama_model *);
extern "C" void stock_q8(int,float *,size_t,const void *,size_t,const void *,size_t,int);

namespace {
constexpr int nth=3,prefix=8,steps=24,pairs=12;
constexpr int native=-1,idle=-2;
constexpr char order[]="011010010110";
static_assert(sizeof(order)==pairs+1 && sizeof(float)==4 && sizeof(llama_token)==4);
using Ids=std::vector<llama_token>;
cpu_set_t allowed;
int width=0,head_k=0;
std::vector<const void *> vocabulary;
std::atomic<int> phase{idle};

void need(bool ok,const char *reason) {
    if (!ok) {
        std::fprintf(stderr,"Q8 head replication failed: %s\n",reason);
        std::fflush(stderr);
        std::_Exit(2);
    }
}

bool enabled() {
    static const bool ok=[] {
        const auto *s=std::getenv("LLMCPU_STOCK");
        return llmcpu_avx512() && llmcpu_vnni() && !ggml_is_numa() && (!s || !std::strcmp(s,"0")) &&
            !std::getenv("LLMCPU_NO_PAIRS") && !std::getenv("LLMCPU_NO_GROUPS") &&
            !std::getenv("LLMCPU_NO_OFFSETS") && !std::getenv("LLMCPU_NO_SGEMM") &&
            !std::getenv("LLMCPU_STREAM_ROWS") && !std::getenv("LLMCPU_Q8_ONE_GRAIN");
    }();
    return ok;
}

int pinned() {
    cpu_set_t mask;
    CPU_ZERO(&mask);
    const int id=sched_getcpu();
    need(id>=0 && id<CPU_SETSIZE && !sched_getaffinity(0,sizeof(mask),&mask) && CPU_COUNT(&mask)==1 &&
         CPU_ISSET(id,&mask) && CPU_ISSET(id,&allowed),"worker affinity");
    return id;
}

struct alignas(64) Visit {
    int calls=0,cpu=-1,grain=0;
    std::vector<int> starts;
};
std::array<Visit,nth> visit;
std::array<int,nth> cpus={-1,-1,-1};

// This function is identical for the two tested arms. Each uses the original
// llmcpu_matrix_rows dispatcher for every ticket, including its normal packing.
template<bool audit>
bool execute(const ggml_compute_params *p,int m,int k,const void *weights,
             const void *input,float *out,int grain,Visit &log) {
    if (!enabled() || !p || !p->threadpool || p->nth!=nth || p->ith<0 || p->ith>=nth || p->use_ref ||
        llmcpu_get_verify().flags || !weights || !input || !out || (grain!=128 && grain!=512) ||
        (k!=32 && k!=90) || m<2*nth*grain || m%4 || size_t(m)>SIZE_MAX/(size_t(k)*34) ||
        !llmcpu_use_pairs(GGML_TYPE_Q8_0,k*32,k*34,m,1)) return false;
    const auto *x=static_cast<const char *>(input);
    const auto *w=static_cast<const char *>(weights);
    // A rejected activation leaves the live counter and every score untouched.
    for (int i=0;i<k;++i) if (std::memchr(x+34*i+2,0x80,32)) return false;
    const llmcpu::Q8RowPlan plan(m,nth,8,grain);
    if (plan.jobs<=nth) return false;
    const size_t stride=size_t(k)*34;
    for (int i=p->ith;i<plan.jobs;i=ggml_threadpool_chunk_add(p->threadpool,1)) {
        const auto s=plan[i];
        if constexpr (audit) log.starts.push_back(s.first);
        const llmcpu_row vec{x,out+s.first};
        llmcpu_matrix_rows(GGML_TYPE_Q8_0,32*k,w+size_t(s.first)*stride,stride,s.rows,&vec,1,true);
    }
    return true;
}

void inventory(const llama_model *model) {
    for (const auto &entry:llama_internal_get_tensor_map(model)) {
        const auto *w=entry.second;
        if (!w || w->type!=GGML_TYPE_Q8_0 || !ggml_is_matrix(w) || w->ne[1]!=width ||
            w->ne[0]!=32*head_k || !w->buffer || w->extra || !w->data || w->nb[0]!=34 ||
            w->nb[1]!=size_t(head_k)*34) continue;
        const char *tag=ggml_backend_buffer_name(w->buffer);
        if (!tag || std::strcmp(tag,"CPU_Mapped")) continue;
        vocabulary.push_back(w->data);
    }
    need(!vocabulary.empty(),"missing vocabulary weight");
}

int finish(int arm,bool audit) {
    std::vector<int> seen;
    const int grain=arm<0?0:arm?512:128;
    for (int i=0;i<nth;++i) {
        auto &s=visit[i];
        if (cpus[i]<0) cpus[i]=s.cpu;
        need(s.calls==1 && s.cpu>=0 && cpus[i]==s.cpu && s.grain==grain,"missing vocabulary worker");
        for (int j=0;j<i;++j) need(cpus[i]!=cpus[j],"duplicate CPU");
        if (audit) {
            need(!s.starts.empty(),"worker missed first ticket");
            seen.insert(seen.end(),s.starts.begin(),s.starts.end());
        } else {
            need(s.starts.empty(),"ticket observer enabled on timed path");
        }
    }
    if (!audit) return 0;
    const llmcpu::Q8RowPlan plan(width,nth,8,grain);
    std::sort(seen.begin(),seen.end());
    need(int(seen.size())==plan.jobs,"wrong vocabulary ticket count");
    for (int i=0;i<plan.jobs;++i) need(seen[i]==plan[i].first,"wrong vocabulary ticket");
    return plan.jobs;
}
} // namespace

extern "C" decltype(llmcpu_dense_packed) __real_llmcpu_dense_packed;
extern "C" bool __wrap_llmcpu_dense_packed(const ggml_compute_params *p,int64_t m,int64_t n,int64_t k,
        const void *a,int64_t lda,const void *b,int64_t ldb,void *c,int64_t ldc,
        int at,int bt,int ct,const void *extra) {
    auto original=[&] {
        return __real_llmcpu_dense_packed(p,m,n,k,a,lda,b,ldb,c,ldc,at,bt,ct,extra);
    };
    // Body projections and multi-token products always use the linked implementation.
    if (at!=GGML_TYPE_Q8_0 || n!=1 || m!=width) return original();
    const int state=phase.load(std::memory_order_acquire);
    if (state==idle) return original();
    need(p && p->threadpool && p->nth==nth && p->ith>=0 && p->ith<nth && !p->use_ref &&
         k==head_k && std::find(vocabulary.cbegin(),vocabulary.cend(),a)!=vocabulary.cend() &&
         !extra && lda==k && b && c && ldb>=k && ldb<=INT32_MAX/34 &&
         ldc>=m && ldc<=INT32_MAX/4 && bt==GGML_TYPE_Q8_0 && ct==GGML_TYPE_F32,"vocabulary layout");
    auto &s=visit[p->ith];
    need(++s.calls==1,"multiple heads");
    s.cpu=pinned();
    if (state==native) return original();
    const int grain=(state&1)?512:128;
    const bool used=(state&2)
        ? execute<true>(p,int(m),int(k),a,b,static_cast<float *>(c),grain,s)
        : execute<false>(p,int(m),int(k),a,b,static_cast<float *>(c),grain,s);
    if (used) s.grain=grain;
    // Absent the requested head, fail the graph audit after retrying the original path.
    return used || original();
}

namespace {
void guard(bool on) {
    ggml_cpu_init();
    need(enabled()==on,"runtime mode");
    constexpr int m=3076;
    auto opt=ggml_threadpool_params_default(1);
    auto *pool=ggml_threadpool_new(&opt);
    need(pool,"pool");
    ggml_compute_params p{};
    p.nth=nth;
    p.threadpool=pool;
    std::mt19937 rng(63073);
    int compared=0,refused=0;
    for (int k:{32,90}) {
        std::vector<block_q8_0> w(size_t(k)*m),x(k);
        for (auto &v:w) {
            v.d=uint16_t(0x1600+rng()%0x1000);
            for (auto &q:v.qs) q=int8_t(rng());
            v.qs[0]=-128;
        }
        for (auto &v:x) {
            v.d=uint16_t(0x1700+rng()%0x1000);
            for (auto &q:v.qs) q=int8_t(int(rng()%255)-127);
        }
        std::vector<float> ref(m+2,-4.5f),dst=ref;
        auto golden=[&] {
            for (int i=0;i<m;++i) stock_q8(k*32,ref.data()+i+1,0,w.data()+size_t(i)*k,0,x.data(),0,1);
        };
        for (int grain:{128,512}) {
            Visit s;
            auto decline=[&] {
                ggml_threadpool_chunk_set(pool,nth);
                std::fill(dst.begin(),dst.end(),-4.5f);
                s.starts.clear();
                need(!execute<true>(&p,m,k,w.data(),x.data(),dst.data()+1,grain,s) && s.starts.empty() &&
                     ggml_threadpool_chunk_add(pool,0)==nth &&
                     std::all_of(dst.begin(),dst.end(),[](float a){return a==-4.5f;}),"unsafe decline");
                ++refused;
            };
            if (!on) { decline(); continue; }
            auto compare=[&](bool fallback) {
                std::fill(dst.begin(),dst.end(),-4.5f);
                ggml_threadpool_chunk_set(pool,nth);
                s.starts.clear();
                for (p.ith=nth-1;p.ith>=0;--p.ith) {
                    const bool used=execute<true>(&p,m,k,w.data(),x.data(),dst.data()+1,grain,s);
                    need(used!=fallback,"wrong dispatch");
                    if (!used)
                        need(llmcpu_dense(&p,m,1,k,w.data(),k,x.data(),k,dst.data()+1,m,
                                          GGML_TYPE_Q8_0,GGML_TYPE_Q8_0,GGML_TYPE_F32),"original declined");
                }
                p.ith=0;
                const llmcpu::Q8RowPlan plan(m,nth,8,fallback?128:grain);
                need(ggml_threadpool_chunk_add(pool,0)==nth+plan.jobs,"wrong queue counter");
                need(!std::memcmp(ref.data(),dst.data(),dst.size()*sizeof(float)),"reference or guard mismatch");
                compared+=m;
            };
            p.use_ref=true; decline(); p.use_ref=false;
            p.threadpool=nullptr; decline(); p.threadpool=pool;
            p.ith=nth; decline(); p.ith=0;
            p.nth=1; decline(); p.nth=nth;
            llmcpu_set_verify({1,1,15,0,nullptr,nullptr}); decline(); llmcpu_set_verify({});
            golden(); compare(false);
            int8_t &last=x.back().qs[31];
            const int8_t prior=last;
            last=-128;
            for (p.ith=0;p.ith<nth;++p.ith) decline();
            p.ith=0;
            golden(); compare(true);
            last=prior;
            golden(); compare(false);
        }
    }
    ggml_threadpool_free(pool);
    std::printf("PASS head guard enabled=%d scores=%d declines=%d\n",int(on),compared,refused);
}

long long clock_ns(clockid_t id) {
    timespec ts{};
    need(clock_gettime(id,&ts)==0,"clock");
    return ts.tv_sec*1000000000LL+ts.tv_nsec;
}

template<typename T> void array(const T &a) {
    std::cout<<'[';
    bool first=true;
    for (const auto &v:a) {
        if (!first) std::cout<<',';
        std::cout<<v;
        first=false;
    }
    std::cout<<']';
}

void packet(FILE *f,const void *p,size_t bytes) {
    need(std::fwrite(p,1,bytes,f)==bytes,"score buffer");
}

struct Replay {
    llama_context *ctx;
    llama_batch_ext *batch;
    Ids input;
    std::vector<float> reference;
    FILE *scores;
    void run(int pair,int place,int arm) {
        const bool audit=pair==-1;
        const bool timed=pair>=0;
        llama_synchronize(ctx);
        auto mem=llama_get_memory(ctx);
        llama_memory_clear(mem,false);
        need(llama_memory_seq_pos_max(mem,0)==-1,"stale KV");
        Ids top;
        std::vector<std::string> hashes;
        std::vector<int> tickets;
        std::vector<long long> wall,cpu;
        std::array<long,4> usage{};
        for (int step=0;step<=steps;++step) {
            llama_batch_ext_clear(batch);
            const int begin=step?prefix+step-1:0;
            const int end=prefix+step;
            for (int i=begin;i<end;++i) {
                const llama_token id=step?top.back():input[i];
                const llama_pos pos=i;
                const int j=llama_batch_ext_add_token(batch,0,id);
                need(j==i-begin && llama_batch_ext_set_pos(batch,j,&pos) &&
                     llama_batch_ext_set_output_logits(batch,j,i+1==end),"batch");
            }
            for (auto &s:visit) {
                s.starts.clear();
                s.cpu=-1;
                s.grain=s.calls=0;
            }
            phase.store(step ? (audit?arm+2:arm) : idle,std::memory_order_release);
            const bool measure=step && timed;
            rusage r0{},r1{};
            if (measure) need(!getrusage(RUSAGE_SELF,&r0),"usage start");
            const auto w0=measure?clock_ns(CLOCK_MONOTONIC_RAW):0;
            const auto c0=measure?clock_ns(CLOCK_PROCESS_CPUTIME_ID):0;
            const int code=llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch);
            llama_synchronize(ctx);
            const auto c1=measure?clock_ns(CLOCK_PROCESS_CPUTIME_ID):0;
            const auto w1=measure?clock_ns(CLOCK_MONOTONIC_RAW):0;
            if (measure) need(!getrusage(RUSAGE_SELF,&r1),"usage end");
            phase.store(idle,std::memory_order_release);
            need(!code && llama_memory_seq_pos_max(mem,0)==end-1,"graph or KV extent");
            if (!step && vocabulary.empty()) inventory(llama_get_model(ctx));
            if (step) {
                const int used=finish(arm,audit);
                if (audit) tickets.push_back(used);
            }
            if (measure) {
                cpu.push_back(c1-c0);
                wall.push_back(w1-w0);
                usage[0]+=r1.ru_minflt-r0.ru_minflt;
                usage[1]+=r1.ru_majflt-r0.ru_majflt;
                usage[2]+=r1.ru_nvcsw-r0.ru_nvcsw;
                usage[3]+=r1.ru_nivcsw-r0.ru_nivcsw;
            }
            const float *v=llama_get_logits_ith(ctx,-1);
            need(v && std::all_of(v,v+width,[](float f){return std::isfinite(f);}),"finite scores");
            auto *old=reference.data()+size_t(step)*width;
            const auto nbytes=size_t(width)*sizeof(float);
            if (arm==native) std::memcpy(old,v,nbytes);
            need(!std::memcmp(old,v,nbytes),"full vocabulary mismatch");
            const int winner=int(std::max_element(v,v+width)-v);
            if (scores && arm==native && step) {
                const int32_t ids[]={top.back(),winner};
                packet(scores,ids,sizeof ids);
                packet(scores,v,nbytes);
            }
            top.push_back(winner);
            unsigned char raw[SHA256_DIGEST_LENGTH];
            SHA256(reinterpret_cast<const unsigned char *>(v),nbytes,raw);
            std::string h;
            const char *digits="0123456789abcdef";
            for (unsigned char x:raw) {h+=digits[x>>4];h+=digits[x&15];}
            hashes.push_back("\""+h+"\"");
        }
        if (audit && scores)
            std::fprintf(stderr,"llmcpu Q8_0 audited vocabulary grain %d tickets %d steps %d\n",
                         arm?512:128,tickets[0],steps);
        std::cout<<"{\"pair\":"<<pair<<",\"place\":"<<place<<",\"arm\":"<<arm<<",\"workers\":";
        array(cpus);
        std::cout<<",\"tickets\":";
        array(tickets);
        std::cout<<",\"top\":";
        array(top);
        std::cout<<",\"scores\":";
        array(hashes);
        std::cout<<",\"wall_ns\":";
        array(wall);
        std::cout<<",\"cpu_ns\":";
        array(cpu);
        std::cout<<",\"usage\":";
        array(usage);
        std::cout<<'}'<<std::endl;
    }
};
} // namespace

int main(int argc,char **argv) {
    if (argc==3 && !std::strcmp(argv[1],"guard")) {
        need(!std::strcmp(argv[2],"on") || !std::strcmp(argv[2],"off"),"guard on|off");
        guard(!std::strcmp(argv[2],"on"));
        return 0;
    }
    need(argc==5,"replica model.gguf qwen|oss check|time fd");
    const bool oss=!std::strcmp(argv[2],"oss");
    const bool check=!std::strcmp(argv[3],"check");
    need((oss || !std::strcmp(argv[2],"qwen")) && (check || !std::strcmp(argv[3],"time")),"arguments");
    const int fd=std::atoi(argv[4]);
    need((check ? fd>=3 : fd==-1) && bool(std::getenv("LLMCPU_TRACE"))==check,"capture mode");
    FILE *stream=check ? fdopen(fd,"wb") : nullptr;
    need(!check || stream,"score stream");
    CPU_ZERO(&allowed);
    need(!sched_getaffinity(0,sizeof(allowed),&allowed) && CPU_COUNT(&allowed)==nth &&
         CPU_ISSET(0,&allowed) && CPU_ISSET(2,&allowed) && CPU_ISSET(4,&allowed),"CPU mask");
    llama_backend_init();
    ggml_backend_load_all();
    need(enabled(),"AVX-512 VNNI required");
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=0;
    mp.load_mode=LLAMA_LOAD_MODE_MMAP;
    mp.lazy_mode=LLAMA_LAZY_MODE_AUTO;
    mp.use_extra_bufts=false;
    auto *model=llama_model_load_from_file(argv[1],mp);
    head_k=oss?90:32;
    need(model && llama_model_n_layer(model)==(oss?24:28) && llama_model_n_embd(model)==32*head_k,"model");
    const auto *tokenizer=llama_model_get_vocab(model);
    width=llama_vocab_n_tokens(tokenizer);
    need(width==(oss?201088:151936),"vocabulary");
    auto cp=llama_context_default_params();
    cp.n_ctx=512;
    cp.n_batch=cp.n_ubatch=64;
    cp.n_threads=cp.n_threads_batch=nth;
    auto *ctx=llama_init_from_model(model,cp);
    need(ctx && llama_get_memory(ctx) && llama_n_ctx(ctx)==512 && llama_n_ubatch(ctx)==64,"context");
    auto opts=ggml_threadpool_params_default(nth);
    std::fill_n(opts.cpumask,GGML_MAX_N_THREADS,false);
    for (int cpu:{0,2,4}) opts.cpumask[cpu]=true;
    opts.strict_cpu=true;
    opts.poll=0;
    auto *pool=ggml_threadpool_new(&opts);
    need(pool,"workers");
    llama_attach_threadpool(ctx,pool,nullptr);
    auto *batch=llama_batch_ext_init(ctx);
    need(batch,"batch");
    const std::string text="Give a brief explanation of how a CPU cache works. A CPU cache";
    Ids ids(text.size()+16);
    const int total=llama_tokenize(tokenizer,text.data(),int(text.size()),ids.data(),int(ids.size()),true,false);
    need(total>=prefix,"tokenization");
    Ids prompt(ids.begin()+total-prefix,ids.begin()+total);
    if (stream) {
        packet(stream,prompt.data(),prompt.size()*sizeof(llama_token));
        const int32_t header[]={0x4c435055,width,steps};
        packet(stream,header,sizeof header);
    }
    std::cout<<"{\"check\":"<<(check?"true":"false")<<",\"width\":"<<width<<",\"prefix\":";
    array(prompt);
    std::cout<<'}'<<std::endl;
    Replay r{ctx,batch,prompt,std::vector<float>((steps+1)*size_t(width)),stream};
    r.run(-2,0,native);
    for (int i=0;i<4;++i) r.run(-1,i,i==1 || i==2 ? 1 : 0);
    if (check) {
        need(!std::fclose(stream),"close score stream");
    } else {
        for (int pair=0;pair<pairs;++pair) for (int place=0;place<2;++place)
            r.run(pair,place,(order[pair]-'0')^place);
    }
    llama_batch_ext_free(batch);
    llama_detach_threadpool(ctx);
    ggml_threadpool_free(pool);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}

