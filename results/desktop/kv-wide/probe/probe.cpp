// Linux x86-64 b13171. The two link wrappers keep the shipped mask, softmax and split reducer.
#include "llama.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include "cpu.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <iostream>
#include <iterator>
#include <openssl/sha.h>
#include <sched.h>
#include <string>
#include <sys/resource.h>
#include <time.h>
#include <utility>
#include <vector>

extern "C" int kvwide_mode(int mode,int trace);
extern "C" void kvwide_counts(uint64_t * data);
const std::vector<std::pair<std::string,ggml_tensor *>> & llama_internal_get_tensor_map(const llama_model *);

namespace {
constexpr int steps=16, width=151936, threads=3, context=4096;
constexpr int first[]={0,1,1,0,1,0,0,1};
constexpr int lengths[]={517,2048,3584};
constexpr size_t bytes=size_t(width)*sizeof(float);
static_assert(sizeof(llama_token)==4 && sizeof(float)==4);
using Ids=std::vector<llama_token>;
using Counts=std::array<uint64_t,4>;

void need(bool ok,const char * why) {
    if (!ok) {
        std::fprintf(stderr,"KV comparison declined: %s\n",why);
        std::fflush(stderr);
        std::_Exit(2);
    }
}

bool flag(const char * name,const char * value) {
    auto *actual=std::getenv(name);
    return value ? actual && !std::strcmp(actual,value) : !actual;
}

std::string hash(const float * x) {
    unsigned char digest[SHA256_DIGEST_LENGTH];
    SHA256(reinterpret_cast<const unsigned char *>(x),bytes,digest);
    std::string s="\"";
    for (unsigned char d:digest) {
        s+="0123456789abcdef"[d>>4];
        s+="0123456789abcdef"[d&15];
    }
    return s+"\"";
}

template<class List> void array(const List & data) {
    std::cout<<'[';
    bool comma=false;
    for (const auto &v:data) {
        if (comma) std::cout<<',';
        std::cout<<v;
        comma=true;
    }
    std::cout<<']';
}

int64_t ns(clockid_t which) {
    timespec t{};
    need(clock_gettime(which,&t)==0,"clock");
    return int64_t(t.tv_sec)*1000000000+t.tv_nsec;
}

void workers() {
    DIR * tasks=opendir("/proc/self/task");
    need(tasks,"worker tasks");
    int seen=0;
    while (const auto * entry=readdir(tasks)) {
        const int tid=std::atoi(entry->d_name);
        if (tid<=0) continue;
        cpu_set_t mask;
        if (sched_getaffinity(tid,sizeof(mask),&mask) || CPU_COUNT(&mask)!=1) continue;
        for (int cpu:{0,2,4}) if (CPU_ISSET(cpu,&mask)) seen|=1<<cpu;
    }
    closedir(tasks);
    need(seen==0x15,"expected a pinned worker on every selected CPU");
}

void inventory(const llama_model * model,bool small) {
    int mapped=0;
    for (const auto &entry:llama_internal_get_tensor_map(model)) {
        const auto * w=entry.second;
        if (!w || w->type!=(small?GGML_TYPE_Q8_0:GGML_TYPE_Q4_K) ||
            !ggml_is_matrix(w) || !w->data || !w->buffer) continue;
        const auto * s=ggml_backend_buffer_name(w->buffer);
        if (s && !std::strcmp(s,"CPU_Mapped") && !w->extra) ++mapped;
    }
    need(mapped>=llama_model_n_layer(model),"missing mapped weights");
}

struct Probe {
    llama_context * ctx;
    llama_batch_ext * batch;
    int groups;
    bool grouped,dual,timed;
    FILE * vectors;
    std::vector<float> ref;
    Ids tokens;
    int prefix=0;

    void extent(int n) {
        auto mem=llama_get_memory(ctx);
        need(llama_memory_seq_pos_min(mem,0)==(n?0:-1) && llama_memory_seq_pos_max(mem,0)==n-1,
             "unexpected KV interval");
    }

    void rewind(int n) {
        llama_synchronize(ctx);
        need(llama_memory_seq_rm(llama_get_memory(ctx),0,n,-1),"tail rollback");
        extent(n);
    }

    void prepare(int pos,int n,const llama_token * ids) {
        llama_batch_ext_clear(batch);
        for (int i=0;i<n;++i) {
            const llama_pos p=pos+i;
            const int j=llama_batch_ext_add_token(batch,0,ids[i]);
            need(i==j && llama_batch_ext_set_pos(batch,j,&p) &&
                 llama_batch_ext_set_output_logits(batch,j,i==n-1),"batch");
        }
    }

    void process() {
        need(!llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch),"decode");
        llama_synchronize(ctx);
    }

    int compare(int step,bool save) {
        const float * row=llama_get_logits_ith(ctx,-1);
        need(row && std::all_of(row,row+width,[](float x){return std::isfinite(x);}),"non-finite logits");
        float * prior=ref.data()+size_t(step)*width;
        if (save) {
            std::memcpy(prior,row,bytes);
            if (vectors) need(std::fwrite(row,1,bytes,vectors)==bytes,"write reference");
        }
        if (std::memcmp(row,prior,bytes)) {
            const int j=int(std::mismatch(prior,prior+width,row,
                [](float a,float b){return !std::memcmp(&a,&b,sizeof(float));}).first-prior);
            std::fprintf(stderr,"prefix=%d step=%d changed FP32 logit index=%d\n",prefix,step,j);
            need(false,"FP32 mismatch");
        }
        return int(std::max_element(row,row+width)-row);
    }

    void trial(int pair,int place,int mode,int seed,bool save) {
        const bool audit=pair<0;
        Ids top{seed};
        std::vector<int64_t> wall,cpu;
        std::array<long,4> usage{};
        std::vector<Counts> hits;
        for (int i=0;i<steps;++i) {
            prepare(prefix+i,1,&top.back());
            need(kvwide_mode(mode,int(audit))==1,"dispatch gate");
            rusage r0{},r1{};
            if (!audit) need(!getrusage(RUSAGE_SELF,&r0),"usage");
            const auto start=audit?0:ns(CLOCK_MONOTONIC_RAW);
            const auto begin=audit?0:ns(CLOCK_PROCESS_CPUTIME_ID);
            process();
            const auto end=audit?0:ns(CLOCK_PROCESS_CPUTIME_ID);
            const auto finish=audit?0:ns(CLOCK_MONOTONIC_RAW);
            if (!audit) {
                need(!getrusage(RUSAGE_SELF,&r1),"usage");
                wall.push_back(finish-start);
                cpu.push_back(end-begin);
                usage[0]+=r1.ru_minflt-r0.ru_minflt;
                usage[1]+=r1.ru_majflt-r0.ru_majflt;
                usage[2]+=r1.ru_nvcsw-r0.ru_nvcsw;
                usage[3]+=r1.ru_nivcsw-r0.ru_nivcsw;
            }
            extent(prefix+i+1);
            Counts got{},expected{};
            kvwide_counts(got.data());
            if (audit && grouped) expected[mode*2]=expected[mode*2+1]=uint64_t(groups)*(prefix+i+1);
            if (got!=expected) {
                std::fprintf(stderr,"KV hits prefix=%d step=%d mode=%d got=%llu,%llu,%llu,%llu expected=%llu\n",
                    prefix,i,mode,(unsigned long long)got[0],(unsigned long long)got[1],
                    (unsigned long long)got[2],(unsigned long long)got[3],(unsigned long long)expected[mode*2]);
                need(false,"wrong attention coverage");
            }
            if (audit) hits.push_back(got);
            top.push_back(compare(i+1,save));
        }
        if (audit) workers();
        rewind(prefix);
        std::cout<<"{\"prefix\":"<<prefix<<",\"pair\":"<<pair<<",\"place\":"<<place
                 <<",\"mode\":"<<mode<<",\"top\":";
        array(top);
        std::cout<<",\"hits\":[";
        for (size_t i=0;i<hits.size();++i) {
            if (i) std::cout<<',';
            array(hits[i]);
        }
        std::cout<<"],\"wall_ns\":";
        array(wall);
        std::cout<<",\"cpu_ns\":";
        array(cpu);
        std::cout<<",\"usage\":";
        array(usage);
        std::cout<<'}'<<std::endl;
    }

    void run(int n) {
        // The 517-token probe has a five-token tail. Discard it before extending a
        // longer prefix, preserving every 256-token chunk of a fresh prefill.
        const int base=prefix-prefix%256;
        if (prefix!=base) rewind(base);
        need(kvwide_mode(0,0),"prefill control");
        for (int i=base;i<n;i+=256) {
            const int size=std::min(n-i,256);
            prepare(i,size,tokens.data()+i);
            process();
            extent(i+size);
        }
        prefix=n;
        workers();
        if (!timed && grouped) {
            need(std::fread(ref.data(),bytes,steps+1,vectors)==steps+1,"read ungrouped reference");
        }
        const bool save=timed || !grouped;
        const int seed=compare(0,save);
        trial(-1,0,0,seed,save);
        if (dual) trial(-1,1,1,seed,false);
        if (timed) {
            for (int pair=0;pair<int(std::size(first));++pair) for (int place=0;place<2;++place)
                trial(pair,place,first[pair]^place,seed,false);
            trial(-2,0,1,seed,false);
            trial(-2,1,0,seed,false);
        }
        std::vector<std::string> scores;
        for (int i=0;i<=steps;++i) scores.push_back(hash(ref.data()+size_t(i)*width));
        std::cout<<"{\"prefix\":"<<n<<",\"base\":"<<base<<",\"scores\":";
        array(scores);
        std::cout<<'}'<<std::endl;
    }
};
} // namespace

int main(int argc,char **argv) {
    need(argc==6,"kvbench model.gguf alias plain|old|wide|time fd prefix-or-zero");
    const bool small=!std::strcmp(argv[2],"qwen3-0.6b");
    const std::string action=argv[3];
    const bool grouped=action!="plain",dual=action=="wide" || action=="time",timed=action=="time";
    need((small || !std::strcmp(argv[2],"qwen3-4b")) &&
         (dual || action=="plain" || action=="old"),"phase or alias");
    const int selected=std::atoi(argv[5]);
    need(!selected || std::find(std::begin(lengths),std::end(lengths),selected)!=std::end(lengths),"length");
    const int fd=std::atoi(argv[4]);
    FILE * stream=timed?nullptr:(fd>=3?fdopen(fd,grouped?"rb":"wb"):nullptr);
    need(timed?fd==-1:bool(stream),"score stream");
    need(flag("LLMCPU_GROUPED_KV",grouped?"1":nullptr) && flag("LLMCPU_KV512",dual?"1":nullptr) &&
         flag("LLMCPU_AVX512","512") && flag("LLMCPU_STOCK","0") &&
         flag("LLMCPU_TRACE",timed?nullptr:"1"),"runtime switches");
    cpu_set_t mask;
    need(!sched_getaffinity(0,sizeof(mask),&mask) && CPU_COUNT(&mask)==threads &&
         CPU_ISSET(0,&mask) && CPU_ISSET(2,&mask) && CPU_ISSET(4,&mask),"taskset");
    llama_backend_init();
    ggml_backend_load_all();
    need(llmcpu_avx512() && kvwide_mode(1,1)==int(dual) && kvwide_mode(0,0),"AVX-512 or disabled gate");
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=0;
    mp.load_mode=LLAMA_LOAD_MODE_MMAP;
    mp.lazy_mode=LLAMA_LAZY_MODE_AUTO;
    mp.use_extra_bufts=false;
    auto *model=llama_model_load_from_file(argv[1],mp);
    const int heads=small?16:32,layers=small?28:36;
    need(model && llama_model_n_head(model)==heads && llama_model_n_head_kv(model)==8 &&
         llama_model_n_layer(model)==layers && llama_model_n_embd(model)==(small?1024:2560) &&
         !llama_model_n_swa(model) && llama_model_n_ctx_train(model)>=context,"Qwen3 geometry");
    const auto * vocab=llama_model_get_vocab(model);
    need(llama_vocab_n_tokens(vocab)==width,"vocabulary");
    auto cp=llama_context_default_params();
    cp.n_ctx=context;
    cp.n_batch=cp.n_ubatch=256;
    cp.n_threads=cp.n_threads_batch=threads;
    cp.type_k=cp.type_v=GGML_TYPE_F16;
    auto *ctx=llama_init_from_model(model,cp);
    need(ctx && llama_get_memory(ctx) && llama_n_ctx(ctx)==context && llama_n_batch(ctx)==256 &&
         llama_n_ubatch(ctx)==256 && llama_n_threads(ctx)==threads && llama_n_threads_batch(ctx)==threads,
         "CPU context");
    auto opts=ggml_threadpool_params_default(threads);
    std::fill_n(opts.cpumask,GGML_MAX_N_THREADS,false);
    for (int c:{0,2,4}) opts.cpumask[c]=true;
    opts.strict_cpu=true;
    opts.poll=0;
    auto *pool=ggml_threadpool_new(&opts);
    need(pool,"CPU pool");
    llama_attach_threadpool(ctx,pool,nullptr);
    auto *batch=llama_batch_ext_init(ctx);
    need(batch,"batch");
    std::string text{std::istreambuf_iterator<char>(std::cin),std::istreambuf_iterator<char>()};
    Ids ids(text.size()+16);
    const int count=llama_tokenize(vocab,text.data(),int(text.size()),ids.data(),int(ids.size()),true,false);
    need(count>=lengths[2],"text too short");
    ids.resize(selected?selected:lengths[2]);
    std::cout<<"{\"phase\":\""<<action<<"\",\"heads\":"<<heads<<",\"kv_heads\":8,\"layers\":"<<layers
             <<",\"tokens\":";
    array(ids);
    std::cout<<'}'<<std::endl;
    Probe probe{ctx,batch,layers*(heads/2),grouped,dual,timed,stream,
                std::vector<float>((steps+1)*size_t(width)),std::move(ids)};
    for (int n:lengths) if (!selected || selected==n) probe.run(n);
    inventory(model,small);
    if (stream) {
        if (grouped) need(std::fgetc(stream)==EOF && !std::ferror(stream),"trailing score bytes");
        need(!std::fclose(stream),"close score stream");
    }
    llama_batch_ext_free(batch);
    llama_detach_threadpool(ctx);
    ggml_threadpool_free(pool);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
