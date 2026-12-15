// Linux-only, linked against the exact large42 static archives. No production changes.
#include "llama.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <openssl/sha.h>
#include <sched.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static void require(bool ok, const char * reason) {
    if (!ok) {
        std::fprintf(stderr, "profile failure: %s\n", reason);
        std::exit(2);
    }
}

struct llmcpu_row;
extern "C" bool __real_llmcpu_use_q40_large();
extern "C" int __real_llmcpu_q40_prompt512(int,const char *,size_t,int,const llmcpu_row *,int);

namespace {
constexpr int workers=3, layers=28, out_width=151936;
constexpr int cpus[workers]={0,2,4};
constexpr int n_down=layers-1; // Qwen2 selects the last token before the final FFN.
std::atomic<int> mode{-1};      // -1 outside a trial, 0 off, 1 production default
struct alignas(64) Counts {
    std::atomic<int> tid{0}, gates{0}, full{0}, tail{0};
};
Counts counters[workers];

Counts & local_counts() {
    static thread_local Counts * ptr=[] {
        cpu_set_t mask;
        CPU_ZERO(&mask);
        const int cpu=sched_getcpu();
        require(cpu==0 || cpu==2 || cpu==4, "worker outside selected CPUs");
        require(sched_getaffinity(0,sizeof(mask),&mask)==0 && CPU_COUNT(&mask)==1 &&
                CPU_ISSET(cpu,&mask), "non-strict worker affinity");
        auto * p=&counters[cpu/2];
        require(p->tid.exchange(int(syscall(SYS_gettid)))==0,"more than one worker on CPU");
        return p;
    }();
    return *ptr;
}
} // namespace

extern "C" bool __wrap_llmcpu_use_q40_large() {
    const bool real=__real_llmcpu_use_q40_large();
    const int selected=mode.load(std::memory_order_relaxed);
    if (selected<0) return real;
    require(real,"the real gate did not enable the production split kernel");
    local_counts().gates.fetch_add(1,std::memory_order_relaxed);
    // Only suppress the branch in matrix.cpp. Never force-enable an unavailable product.
    return real && selected==1;
}

extern "C" int __wrap_llmcpu_q40_prompt512(int blocks,const char * w,size_t stride,int rows,
                                           const llmcpu_row * vectors,int n) {
    const int used=__real_llmcpu_q40_prompt512(blocks,w,stride,rows,vectors,n);
    if (blocks>128 && mode.load(std::memory_order_relaxed)>=0) {
        require(mode.load(std::memory_order_relaxed)==1, "large panel executed in off");
        require(blocks==280 && stride==5040 && (rows==60 || rows==32) &&
                (n==64 || n==32) && used==32, "unexpected K=8960 panel or fallback");
        auto & c=local_counts();
        (rows==60 ? c.full : c.tail).fetch_add(1,std::memory_order_relaxed);
    }
    return used;
}

namespace {
using ns=long long;
ns clock_ns(clockid_t which) {
    timespec ts{};
    require(clock_gettime(which,&ts)==0,"clock_gettime");
    return ns(ts.tv_sec)*1000000000LL+ts.tv_nsec;
}

// Optional Linux scheduler counters for our own three threads only. Sampled
// outside the clock interval. Unavailable /proc entries produce a null value.
ns runqueue() {
    ns total=0;
    for (auto & c:counters) {
        const int tid=c.tid.load();
        if (!tid) return -1;
        const std::string file="/proc/self/task/"+std::to_string(tid)+"/schedstat";
        FILE * f=std::fopen(file.c_str(),"r");
        if (!f) return -1;
        ns runtime,delay,slices;
        const int count=std::fscanf(f,"%lld %lld %lld",&runtime,&delay,&slices);
        std::fclose(f);
        if (count!=3 || delay<0) return -1;
        total+=delay;
    }
    return total;
}

std::string digest(const void * bytes,size_t n) {
    unsigned char hash[SHA256_DIGEST_LENGTH];
    require(SHA256(static_cast<const unsigned char *>(bytes),n,hash)!=nullptr,"sha256");
    static const char hex[]="0123456789abcdef";
    std::string result;
    for (auto c:hash) { result+=hex[c>>4]; result+=hex[c&15]; }
    return result;
}

std::vector<llama_token> input(const llama_vocab * vocab,int length) {
    // Same fixed log and ending as bench_desktop.workload. Use a single
    // immutable token suffix for all variants and publish the token digest.
    std::string s;
    for (int i=1;i<=length/8+2;++i) {
        s+="Query "+std::to_string(i)+" read "+std::to_string(17*i+9)+" rows from shard "+
            std::to_string(i%11)+" in "+std::to_string(3+(i*i)%997)+" ms.\n";
    }
    s+="Write a practical guide to investigating intermittent slow queries in a database. "
       "Explain each step and include concrete examples.\n\nA practical guide";
    std::vector<llama_token> ids(s.size()+8);
    const int count=llama_tokenize(vocab,s.data(),int(s.size()),ids.data(),int(ids.size()),true,false);
    require(count>=length,"insufficient tokenized text");
    return std::vector<llama_token>(ids.begin()+count-length,ids.begin()+count);
}

std::string input_digest(const std::vector<llama_token> & ids) {
    std::string text="[";
    for (size_t i=0;i<ids.size();++i) {
        if (i) text+=',';
        text+=std::to_string(ids[i]);
    }
    text+=']';
    return digest(text.data(),text.size());
}

struct Sample {
    bool enabled;
    ns wall,cpu,runq;
    long voluntary,involuntary,minor,major;
    int gates,panels;
};

int profile(const char * path,int n,int pairs,int poll) {
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    require(sched_getaffinity(0,sizeof(allowed),&allowed)==0 && CPU_COUNT(&allowed)==workers,
            "select exactly 0,2,4 with taskset");
    for (int id:cpus) require(CPU_ISSET(id,&allowed),"wrong initial affinity");
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=0;
    mp.load_mode=LLAMA_LOAD_MODE_MMAP;
    mp.lazy_mode=LLAMA_LAZY_MODE_AUTO;
    mp.use_extra_bufts=false;
    auto * model=llama_model_load_from_file(path,mp);
    require(model && llama_model_n_layer(model)==layers && llama_model_n_embd(model)==1536,"wrong model shape");
    const auto * vocab=llama_model_get_vocab(model);
    require(llama_vocab_n_tokens(vocab)==out_width,"unexpected vocabulary");
    const auto ids=input(vocab,n);
    const auto id_hash=input_digest(ids);

    auto cp=llama_context_default_params();
    cp.n_ctx=n;
    cp.n_batch=2048;
    cp.n_ubatch=512;
    cp.n_threads=cp.n_threads_batch=workers;
    cp.swa_full=false;
    auto * ctx=llama_init_from_model(model,cp);
    require(ctx && llama_n_batch(ctx)>=unsigned(n) && llama_n_ubatch(ctx)>=unsigned(n),"invalid context");
    auto * batch=llama_batch_ext_init(ctx);
    auto mem=llama_get_memory(ctx);
    require(batch && mem,"invalid batch or memory");
    auto tp=ggml_threadpool_params_default(workers);
    tp.strict_cpu=true;
    tp.poll=unsigned(poll);
    std::fill_n(tp.cpumask,GGML_MAX_N_THREADS,false);
    for (int id:cpus) tp.cpumask[id]=true;
    auto * pool=ggml_threadpool_new(&tp);
    require(pool,"worker pool");
    llama_attach_threadpool(ctx,pool,nullptr);

    std::vector<float> reference;
    std::string score_hash;
    int top=-1;
    std::vector<Sample> samples;
    samples.reserve(pairs*2);
    auto trial=[&](bool enabled, bool warm) {
        llama_synchronize(ctx);
        llama_memory_clear(mem,false); // same KV metadata reset as llama-bench
        require(llama_memory_seq_pos_max(mem,0)==-1,"nonempty KV before prompt");
        llama_batch_ext_clear(batch);
        for (int i=0;i<n;++i) {
            const llama_pos pos=i;
            const int j=llama_batch_ext_add_token(batch,0,ids[i]);
            require(j==i && llama_batch_ext_set_pos(batch,j,&pos) &&
                    llama_batch_ext_set_output_logits(batch,j,j==n-1),"batch preparation");
        }
        for (auto & c:counters) { c.gates=0; c.full=0; c.tail=0; }
        mode.store(int(enabled));
        const auto q0=runqueue();
        rusage start{},finish{};
        require(!getrusage(RUSAGE_SELF,&start),"getrusage start");
        const ns w0=clock_ns(CLOCK_MONOTONIC_RAW);
        const ns c0=clock_ns(CLOCK_PROCESS_CPUTIME_ID);
        const auto status=llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch);
        llama_synchronize(ctx);
        const ns c1=clock_ns(CLOCK_PROCESS_CPUTIME_ID);
        const ns w1=clock_ns(CLOCK_MONOTONIC_RAW);
        require(!getrusage(RUSAGE_SELF,&finish),"getrusage finish");
        const auto q1=runqueue();
        mode.store(-1);
        require(status==0 && llama_memory_seq_pos_max(mem,0)==n-1,"process or KV length");
        int gates=0, panels=0;
        for (auto & c:counters) {
            const int expected=enabled ? n_down*(n/32) : 0;
            require(c.gates==n_down && c.full==8*expected && c.tail==expected,
                    "incomplete gate coverage, wrong worker partition, or missed split calls");
            gates+=c.gates;
            panels+=c.full+c.tail;
        }
        auto * row=llama_get_logits_ith(ctx,-1);
        require(row,"missing final logits");
        if (reference.empty()) {
            require(warm && !enabled,"reference order");
            reference.assign(row,row+out_width);
            for (float y:reference) require(std::isfinite(y),"nonfinite score");
            top=int(std::max_element(reference.begin(),reference.end())-reference.begin());
            score_hash=digest(row,out_width*sizeof(float));
        }
        require(std::memcmp(row,reference.data(),out_width*sizeof(float))==0,"final FP32 logits changed");
        if (!warm) {
            samples.push_back({enabled,w1-w0,c1-c0,q0<0 || q1<q0 ? -1 : q1-q0,
                finish.ru_nvcsw-start.ru_nvcsw,finish.ru_nivcsw-start.ru_nivcsw,
                finish.ru_minflt-start.ru_minflt,finish.ru_majflt-start.ru_majflt,gates,panels});
        }
    };

    // Two unrecorded launches. Then alternating four-call blocks ABBA,
    // BAAB. Adjacent observations are paired and every block has both orders.
    trial(false,true);
    trial(true,true);
    for (int i=0;i<pairs;i+=2) {
        const bool b=(i/2)%2;
        trial(b,false);
        trial(!b,false);
        trial(!b,false);
        trial(b,false);
    }

    std::printf("{\"n\":%d,\"pairs\":%d,\"poll\":%d,\"context\":%u,\"batch\":%u,\"ubatch\":%u,"
                "\"input_sha256\":\"%s\",\"logits_sha256\":\"%s\",\"top\":%d,\"width\":%d,\"samples\":[",
                n,pairs,poll,llama_n_ctx(ctx),llama_n_batch(ctx),llama_n_ubatch(ctx),id_hash.c_str(),
                score_hash.c_str(),top,out_width);
    for (size_t j=0;j<samples.size();++j) {
        const auto & s=samples[j];
        const auto delay=s.runq<0 ? std::string("null") : std::to_string(s.runq);
        std::printf("%s{\"on\":%s,\"wall_ns\":%lld,\"cpu_ns\":%lld,\"runqueue_ns\":%s,"
                    "\"voluntary\":%ld,\"involuntary\":%ld,\"minor\":%ld,\"major\":%ld,"
                    "\"gates\":%d,\"split_x2_calls\":%d}",j ? "," : "",s.enabled?"true":"false",
                    s.wall,s.cpu,delay.c_str(),s.voluntary,s.involuntary,s.minor,s.major,s.gates,s.panels);
    }
    std::puts("]}");
    llama_detach_threadpool(ctx);
    ggml_threadpool_free(pool);
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
} // namespace

int main(int argc,char ** argv) {
    require(argc==5,"usage: profile model.gguf 128|256 pairs poll");
    const int n=std::atoi(argv[2]), pairs=std::atoi(argv[3]), poll=std::atoi(argv[4]);
    require((n==128 || n==256) && pairs>=2 && pairs<=64 && pairs%2==0 && poll>=0 && poll<=100,
            "invalid workload or pair count");
    llama_backend_init();
    ggml_backend_load_all();
    const int rc=profile(argv[1],n,pairs,poll);
    llama_backend_free();
    return rc;
}
