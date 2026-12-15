// One Linux process. Reuse the production static backend and vary only the
// MXFP4 strip returned for two-token graphs. Both linker hooks call through.
#include "llama.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "rows.h"
#include <openssl/sha.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include <sched.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

extern "C" decltype(llmcpu_mx_strip) __real_llmcpu_mx_strip;
extern "C" decltype(llmcpu_hint) __real_llmcpu_hint;

namespace {
constexpr int workers=3, prefix=32, steps=64;
constexpr int layers=24, ops=3*layers, vocab=201088, experts=32;
constexpr int choices[]={0,64,160,480};
constexpr int base_order[]={0,1,3,2};
constexpr int offsets[]={0,1,2,3,3,2,1,0};
using ns=long long;
using Masks=std::array<std::array<uint32_t,layers>,steps>;
using Usage=std::array<long,6>;
static_assert(sizeof(llama_token)==4 && sizeof(float)==4);

[[noreturn]] void fail(const char * why) {
    std::fprintf(stderr,"mxreal failure: %s\n",why);
    std::exit(2);
}

void check(bool ok,const char * why) {
    if (!ok) fail(why);
}

ns clock_ns(clockid_t clock) {
    timespec t{};
    check(clock_gettime(clock,&t)==0,"clock");
    return ns(t.tv_sec)*1000000000LL+t.tv_nsec;
}

ns now() { return clock_ns(CLOCK_MONOTONIC_RAW); }

Usage usage() {
    rusage u{};
    check(getrusage(RUSAGE_SELF,&u)==0,"rusage");
    return {u.ru_minflt,u.ru_majflt,u.ru_inblock,u.ru_oublock,u.ru_nvcsw,u.ru_nivcsw};
}

long peak_kib() {
    rusage u{};
    check(getrusage(RUSAGE_SELF,&u)==0,"peak");
    return u.ru_maxrss;
}

void emit_usage(const Usage & u) {
    std::printf("[%ld,%ld,%ld,%ld,%ld,%ld]",u[0],u[1],u[2],u[3],u[4],u[5]);
}

std::string digest(const void * data,size_t size) {
    unsigned char hash[SHA256_DIGEST_LENGTH];
    check(SHA256(static_cast<const unsigned char *>(data),size,hash),"digest");
    const char * hex="0123456789abcdef";
    std::string result;
    result.reserve(64);
    for (auto c:hash) { result+=hex[c>>4]; result+=hex[c&15]; }
    return result;
}

struct Score {
    int top=-1;
    std::string hash;
};

Score expected() {
    Score s;
    check(bool(std::cin>>s.top>>s.hash) && s.top>=0 && s.top<vocab && s.hash.size()==64,"score input");
    return s;
}

struct Input {
    std::array<llama_token,prefix+steps> ids{};
    std::array<Score,steps> truth;
    Score first;
    std::string history,aggregate;
    Masks masks{};
};

Input read_input(bool single) {
    Input in;
    for (auto & id:in.ids)
        check(bool(std::cin>>id) && id>=0 && id<vocab,"history token");
    check(bool(std::cin>>in.history>>in.aggregate) &&
          digest(in.ids.data(),in.ids.size()*sizeof(llama_token))==in.history &&
          in.aggregate.size()==64,"history hash");
    in.first=expected();
    check(in.first.top==in.ids[prefix],"first token");
    for (int i=0;i<steps;++i) {
        in.truth[i]=expected();
        if (single && i+1<steps) check(in.truth[i].top==in.ids[prefix+i+1],"non-greedy history");
    }
    for (auto & step:in.masks) for (auto & m:step) {
        check(bool(std::cin>>m) && (!single || __builtin_popcount(m)==4),"expert mask");
    }
    if (!single) {
        // The grouped graph may differ numerically from a singleton graph.
        // Use its independently captured occupied and shared expert masks.
        for (int p=0;p<steps;p+=2) for (int l=0;l<layers;++l) {
            const auto occupied=in.masks[p][l], shared=in.masks[p+1][l];
            check(!(shared & ~occupied) && __builtin_popcount(occupied)+__builtin_popcount(shared)==8,
                  "invalid grouped masks");
        }
    }
    std::string extra;
    check(!(std::cin>>extra) && std::cin.eof(),"trailing input");
    return in;
}

Score score(const float * row,const Score & target,int position) {
    check(row,"missing logits");
    int top=0;
    for (int i=0;i<vocab;++i) {
        if (!std::isfinite(row[i])) fail("nonfinite score");
        if (row[i]>row[top]) top=i;
    }
    Score result{top,digest(row,vocab*sizeof(float))};
    if (result.top!=target.top || result.hash!=target.hash) {
        std::fprintf(stderr,"input %d expected %d %s got %d %s\n",position,
                     target.top,target.hash.c_str(),result.top,result.hash.c_str());
        fail("score drift");
    }
    return result;
}

std::array<int,workers> cpu_ids{};
struct alignas(128) Slot {
    std::atomic<int> tid{0};
    // One writer per lane. Main samples only after llama_synchronize.
    std::atomic<int> prompt{0},crop{0},calls{0},forced{0};
};
Slot slots[workers];
std::atomic<int> requested{0};

Slot & bind_worker() {
    const int cpu=sched_getcpu();
    cpu_set_t mask;
    CPU_ZERO(&mask);
    check(cpu>=0 && sched_getaffinity(0,sizeof(mask),&mask)==0 && CPU_COUNT(&mask)==1 &&
          CPU_ISSET(cpu,&mask),"worker is not strictly pinned");
    auto it=std::find(cpu_ids.begin(),cpu_ids.end(),cpu);
    check(it!=cpu_ids.end(),"unexpected worker CPU");
    auto & slot=slots[it-cpu_ids.begin()];
    check(slot.tid.exchange(int(syscall(SYS_gettid)))==0,"duplicate CPU owner");
    return slot;
}

inline void tick(std::atomic<int> & x) {
    x.store(x.load(std::memory_order_relaxed)+1,std::memory_order_relaxed);
}

// Only worker zero invokes this hook. Inspect every routed projection during
// each unmeasured warm-up. Measured calls forward directly to the real hint.
struct Warm {
    const Masks * masks=nullptr;
    int pair=0;
    int events=0;
    int active_sum=0;
    int strips=0;
    int flags=0;
    int width=0;
    int inputs=2;

    void observe(const ggml_tensor * w,const int64_t * counts,int n,const ggml_tensor * x) {
        const int layer=(events/3)%layers;
        check(events/ops==pair && n==experts && w && counts && x &&
              w->type==GGML_TYPE_MXFP4 && w->ne[0]==2880 && w->ne[1]==2880 &&
              w->ne[2]==experts && w->ne[3]==1 && w->nb[0]==17 && w->nb[1]==1530 &&
              w->nb[2]==4406400 && w->buffer && ggml_backend_buffer_is_host(w->buffer) &&
              ggml_backend_buffer_get_usage(w->buffer)==GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
              !std::strcmp(ggml_backend_buffer_name(w->buffer),"CPU_Mapped"),"mapped experts");
        check(x->type==GGML_TYPE_F32 && x->ne[0]==2880 && x->ne[2]==inputs && x->ne[3]==1,
              "activation shape");
        constexpr const char * names[]={"gate","up","down"};
        int op=-1;
        for (int i=0;i<3;++i) {
            char name[96];
            std::snprintf(name,sizeof(name),"blk.%d.ffn_%s_exps.weight",layer,names[i]);
            if (!std::strcmp(ggml_get_name(w),name)) op=i;
        }
        check(op>=0 && !(flags & (1<<op)) && (op==2)==(events%3==2) &&
              x->ne[1]==(op==2 ? 4 : 1),"projection identity");
        flags|=1<<op;
        if (op==2) { check(flags==7,"projection coverage"); flags=0; }
        int active=0;
        for (int i=0;i<experts;++i) {
            const int count=(((*masks)[pair*inputs][layer]>>i)&1)
                           +(inputs==2 ? (((*masks)[pair*inputs+1][layer]>>i)&1) : 0);
            check(counts[i]==count,"route differs from corresponding captured graph");
            active+=count>0;
        }
        check(llmcpu_use_pairs(w->type,w->ne[0],w->nb[1],w->ne[1],inputs),"kernel gate");
        active_sum+=active;
        if (width) {
            auto plan=llmcpu_mx_partition(2880,width,active,workers);
            check(plan.width==width && plan.count*plan.width==2880,"unexpected strip plan");
            strips+=plan.count*active;
        }
        ++events;
    }
};
std::atomic<Warm *> observer{nullptr};
} // namespace

extern "C" void __wrap_llmcpu_hint(const ggml_tensor * w,const int64_t * counts,int n,const ggml_tensor * x) {
    if (auto * warm=observer.load(std::memory_order_acquire)) warm->observe(w,counts,n,x);
    __real_llmcpu_hint(w,counts,n,x);
}

extern "C" int __wrap_llmcpu_mx_strip(int64_t tokens) {
    const int real=__real_llmcpu_mx_strip(tokens);
    static thread_local Slot * lane=&bind_worker();
    if (tokens==2) {
        if (real!=0) fail("production width-two default changed");
        const int width=requested.load(std::memory_order_relaxed);
        tick(lane->calls);
        if (width) { tick(lane->forced); return width; }
    } else if (tokens==32 && real==128) {
        tick(lane->prompt);
    } else if (tokens==1 && real==0) {
        tick(lane->crop);
    } else {
        fail("unexpected activation width or production policy");
    }
    return real;
}


namespace {
struct Sample {
    ns wall=0,cpu=0;
    Usage delta{};
};

struct Experiment {
    const Input & in;
    llama_context * ctx;
    llama_batch_ext * batch;
    llama_memory_t mem;
    const int inputs;
    // Preallocate and touch once. Copy outputs after each clock stops.
    std::vector<float> buffer;
    Experiment(const Input & data,llama_context * c,int n)
        : in(data),ctx(c),batch(llama_batch_ext_init(c)),mem(llama_get_memory(c)),
          inputs(n),buffer(size_t(vocab)*steps) {
        check(batch && mem,"batch and KV");
    }
    ~Experiment() { llama_batch_ext_free(batch); }

    void prepare(int pos,int n,bool all) {
        check(llama_memory_seq_pos_max(mem,0)==pos-1,"position before batch");
        llama_batch_ext_clear(batch);
        for (int j=0;j<n;++j) {
            const llama_pos p=pos+j;
            const int i=llama_batch_ext_add_token(batch,0,in.ids[p]);
            check(i==j && llama_batch_ext_set_pos(batch,i,&p) &&
                  llama_batch_ext_set_output_logits(batch,i,all || i==n-1),"input batch");
        }
    }

    void after(int count,int width) const {
        for (const auto & s:slots) {
            check(s.tid.load()>0 && s.prompt.load()==69 && s.crop.load()==3+(inputs==1 ? count*ops : 0) &&
                  s.calls.load()==(inputs==2 ? count*ops : 0) && s.forced.load()==(width ? count*ops : 0),
                  "wrong per-worker dispatch count");
        }
    }

    void replay(int round,int index,int width) {
        const bool warm=round<0;
        Warm audit;
        audit.masks=&in.masks;
        audit.width=width;
        audit.inputs=inputs;
        const int calls=steps/inputs;
        check(inputs==2 || width==0,"singleton override");
        std::array<Sample,steps> samples{};
        std::array<Score,steps> rows;
        auto u0=usage();
        requested.store(0);
        llama_synchronize(ctx);
        llama_memory_clear(mem,true);
        for (auto & slot:slots) {
            slot.prompt=0;
            slot.crop=0;
            slot.calls=0;
            slot.forced=0;
        }
        prepare(0,prefix,false);
        const ns p0=now();
        const int pp=llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch);
        llama_synchronize(ctx);
        const ns pp_ns=now()-p0;
        check(pp==0 && llama_memory_seq_pos_max(mem,0)==prefix-1,"prompt");
        after(0,0);
        const auto first=score(llama_get_logits_ith(ctx,-1),in.first,-1);
        requested.store(width);
        auto u1=usage();
        const auto sweep=now();
        ns total=0,cpu=0;
        for (int pair=0;pair<calls;++pair) {
            const int pos=prefix+inputs*pair;
            prepare(pos,inputs,true);
            if (warm) {
                audit.pair=pair;
                observer.store(&audit,std::memory_order_release);
            }
            const auto before=usage();
            const ns c0=clock_ns(CLOCK_PROCESS_CPUTIME_ID);
            const ns w0=now();
            const int status=llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch);
            llama_synchronize(ctx);
            const ns elapsed=now()-w0;
            const ns spent=clock_ns(CLOCK_PROCESS_CPUTIME_ID)-c0;
            const auto end=usage();
            if (warm) {
                observer.store(nullptr,std::memory_order_release);
                check(audit.events==(pair+1)*ops && audit.flags==0,"route coverage");
            }
            check(status==0 && llama_memory_seq_pos_max(mem,0)==pos+inputs-1,"target process");
            after(pair+1,width);
            Sample & s=samples[pair];
            s.wall=elapsed;
            s.cpu=spent;
            total+=elapsed;
            cpu+=spent;
            for (size_t j=0;j<before.size();++j) s.delta[j]=end[j]-before[j];
            for (int j=0;j<inputs;++j) {
                const auto * row=llama_get_logits_ith(ctx,j);
                check(row,"missing logits");
                std::copy_n(row,vocab,buffer.data()+size_t(pair*inputs+j)*vocab);
            }
        }
        const auto span_ns=now()-sweep;
        auto u2=usage();
        requested.store(0);
        for (int i=0;i<steps;++i) {
            rows[i]=score(buffer.data()+size_t(i)*vocab,in.truth[i],i);
        }
        const auto aggregate=digest(buffer.data(),buffer.size()*sizeof(float));
        check(aggregate==in.aggregate,"full score fingerprint");
        auto u3=usage();

        std::printf("{\"kind\":\"trial\",\"round\":%d,\"index\":%d,\"strip\":%d,"
                    "\"prompt_ns\":%lld,\"wall_ns\":%lld,\"cpu_ns\":%lld,\"span_ns\":%lld,"
                    "\"peak_kib\":%ld,\"first\":[%d,\"%s\"],\"scores_sha256\":\"%s\","
                    "\"events\":%d,\"active\":%d,\"planned_strips\":%d,\"workers\":[",
                    round,index,width,pp_ns,total,cpu,span_ns,peak_kib(),first.top,first.hash.c_str(),
                    aggregate.c_str(),audit.events,audit.active_sum,audit.strips);
        for (int i=0;i<workers;++i) {
            const auto & s=slots[i];
            std::printf("%s[%d,%d,%d,%d,%d]",i ? "," : "",cpu_ids[i],s.prompt.load(),
                        s.crop.load(),s.calls.load(),s.forced.load());
        }
        std::printf("],\"counters\":[");
        emit_usage(u0); std::putchar(',');
        emit_usage(u1); std::putchar(',');
        emit_usage(u2); std::putchar(',');
        emit_usage(u3);
        std::printf("],\"samples\":[");
        for (int i=0;i<calls;++i) {
            const auto & s=samples[i];
            std::printf("%s[%lld,%lld,",i ? "," : "",s.wall,s.cpu);
            emit_usage(s.delta);
            std::putchar(']');
        }
        std::printf("],\"rows\":[");
        for (int i=0;i<steps;++i)
            std::printf("%s[%d,\"%s\"]",i ? "," : "",rows[i].top,rows[i].hash.c_str());
        std::puts("]}");
        check(std::fflush(stdout)==0,"trial output");
    }
};

void run(const char * path,int rounds,bool single) {
    const auto initial=usage();
    auto data=read_input(single);
    cpu_set_t mask;
    CPU_ZERO(&mask);
    check(sched_getaffinity(0,sizeof(mask),&mask)==0 && CPU_COUNT(&mask)==workers,"use three CPUs");
    int n=0;
    for (int i=0;i<CPU_SETSIZE;++i) {
        if (!CPU_ISSET(i,&mask)) continue;
        check(i<64 && i<GGML_MAX_N_THREADS,"CPU range");
        cpu_ids[n++]=i;
    }
    check(n==workers,"CPU IDs");
    const auto start=now();
    llama_backend_init();
    ggml_backend_load_all();
    auto mp=llama_model_default_params();
    mp.load_mode=LLAMA_LOAD_MODE_MMAP;
    mp.lazy_mode=LLAMA_LAZY_MODE_AUTO;
    mp.n_gpu_layers=0;
    mp.use_extra_bufts=false;
    auto * model=llama_model_load_from_file(path,mp);
    check(model && llama_model_n_layer(model)==layers && llama_model_n_embd(model)==2880 &&
          llama_vocab_n_tokens(llama_model_get_vocab(model))==vocab,"GPT-OSS 20B model");
    auto cp=llama_context_default_params();
    cp.n_ctx=1024;
    cp.n_batch=cp.n_ubatch=256;
    cp.n_threads=cp.n_threads_batch=workers;
    cp.n_rs_seq=single ? 0 : 1;
    auto * ctx=llama_init_from_model(model,cp);
    check(ctx && llama_n_ctx(ctx)==1024 && llama_n_batch(ctx)==256 && llama_n_ubatch(ctx)==256,
          "context shape");
    auto tp=ggml_threadpool_params_default(workers);
    tp.strict_cpu=true;
    tp.poll=0;
    std::fill_n(tp.cpumask,GGML_MAX_N_THREADS,false);
    for (int id:cpu_ids) tp.cpumask[id]=true;
    auto * pool=ggml_threadpool_new(&tp);
    check(pool,"CPU pool");
    llama_attach_threadpool(ctx,pool,nullptr);
    {
        Experiment experiment(data,ctx,single ? 1 : 2);
        const ns setup=now()-start;
        std::printf("{\"kind\":\"setup\",\"history_sha256\":\"%s\",\"rounds\":%d,\"width\":%d,"
                    "\"cpus\":[%d,%d,%d],\"context\":%u,\"batch\":%u,\"ubatch\":%u,"
                    "\"buffer_bytes\":%zu,\"setup_ns\":%lld,\"initial\":",
                    data.history.c_str(),rounds,experiment.inputs,cpu_ids[0],cpu_ids[1],cpu_ids[2],
                    llama_n_ctx(ctx),llama_n_batch(ctx),llama_n_ubatch(ctx),
                    experiment.buffer.size()*sizeof(float),setup);
        emit_usage(initial);
        std::puts("}");
        std::fflush(stdout);
        if (single) {
            for (int r=-1;r<rounds;++r) experiment.replay(r,0,0);
        } else {
            for (int i=0;i<4;++i) experiment.replay(-1,i,choices[i]);
            for (int r=0;r<rounds;++r)
                for (int i=0;i<4;++i)
                    experiment.replay(r,i,choices[(base_order[i]+offsets[r])%4]);
        }
    }
    llama_detach_threadpool(ctx);
    ggml_threadpool_free(pool);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    std::printf("{\"kind\":\"complete\",\"peak_kib\":%ld,\"final\":",peak_kib());
    emit_usage(usage());
    std::puts("}");
}
} // namespace

int main(int argc,char ** argv) {
    check(argc==3,"replay MODEL.gguf proof|time|single|single-proof");
    const std::string phase=argv[2];
    const bool single=phase=="single" || phase=="single-proof";
    check(phase=="proof" || phase=="time" || single,"phase");
    run(argv[1],phase=="time" || phase=="single" ? 8 : 0,single);
    return 0;
}
