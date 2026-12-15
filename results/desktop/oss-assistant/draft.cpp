// Single-request CPU draft worker. This process has only the GPT-OSS vocabulary,
// a small SmolLM2 model and a stream of past IDs. It never opens a completion log.
#include "llama.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <limits>
#include <sched.h>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <vector>

namespace {
using ids = std::vector<llama_token>;
using watch = std::chrono::steady_clock;

void require(bool ok, const char * why) {
    if (!ok) throw std::runtime_error(why);
}

long long elapsed(watch::time_point t) {
    return std::chrono::duration_cast<std::chrono::microseconds>(watch::now()-t).count();
}

std::string piece(const llama_vocab * vocab, llama_token tok) {
    char data[1024];
    require(tok>=0 && tok<llama_vocab_n_tokens(vocab), "invalid token");
    if (llama_vocab_is_control(vocab,tok) || llama_vocab_is_eog(vocab,tok)) return {};
    const int n=llama_token_to_piece(vocab,tok,data,sizeof(data),0,false);
    return n>0 ? std::string(data,n) : std::string();
}

ids encode(const llama_vocab * v, const std::string & text, bool bos) {
    ids result(text.size()+4);
    const int n=llama_tokenize(v,text.data(),int(text.size()),result.data(),int(result.size()),bos,false);
    require(n>=0, "encoding overflow");
    result.resize(n);
    return result;
}

// Only ordinary ASCII in this raw-prompt screen. Abstain on unsupported text.
bool supported(const std::string & s) {
    return !s.empty() && std::all_of(s.begin(),s.end(),[](unsigned char c) {
        return c=='\n' || c=='\r' || c=='\t' || (c>=32 && c<127);
    });
}

struct draft {
    llama_context * ctx;
    llama_memory_t mem;
    llama_batch_ext * batch;
    const llama_vocab * smol;
    const llama_vocab * target;
    ids known, past;
    std::string text;
    bool valid=true;

    draft(llama_context * c, const llama_vocab * s, const llama_vocab * t)
        : ctx(c), mem(llama_get_memory(c)), batch(llama_batch_ext_init(c)), smol(s), target(t) {
        require(mem && batch,"KV setup");
    }
    ~draft() { llama_batch_ext_free(batch); }

    void commit(llama_token token) {
        auto p=piece(target,token);
        if (!supported(p) || text.size()+p.size()>8192) valid=false;
        if (valid) {
            text+=p;
            known.push_back(token);
        }
    }

    void reset() {
        llama_synchronize(ctx);
        llama_memory_clear(mem,true);
        require(llama_memory_seq_pos_max(mem,0)==-1,"KV clear");
        known.clear();
        past.clear();
        text.clear();
        valid=true;
    }

    // Stop at a boundary that preserves the existing target tokens exactly.
    // Previously generated IDs need not be canonical BPE for the whole prefix.
    ids propose(const std::string & suffix) const {
        std::string left;
        for (size_t n=1;n<=std::min<size_t>(8,known.size());++n) {
            left=piece(target,known[known.size()-n])+left;
            auto result=encode(target,left+suffix,false);
            if (result.size()<=n || result.size()>n+4 ||
                !std::equal(known.end()-n,known.end(),result.begin())) continue;
            result.erase(result.begin(),result.begin()+n);
            std::string check;
            for (auto t : result) {
                auto p=piece(target,t);
                if (!supported(p)) return {};
                check+=p;
            }
            if (check==suffix) return result;
        }
        return {};
    }

    void trim(int count) {
        const auto last=llama_memory_seq_pos_max(mem,0);
        require(last>=count-1,"KV missing");
        if (last>=count) require(llama_memory_seq_rm(mem,0,count,-1),"KV trim");
        require(llama_memory_seq_pos_max(mem,0)==count-1,"KV mismatch");
    }

    std::pair<int,double> predict(const ids & seq, int start) {
        int n=int(seq.size());
        require(n>start && n-start<=256 && n<=1024,"invalid prefill width");
        llama_batch_ext_clear(batch);
        for (int i=start;i<n;++i) {
            const llama_pos pos=i;
            int j=llama_batch_ext_add_token(batch,0,seq[i]);
            require(j==i-start && llama_batch_ext_set_pos(batch,j,&pos) &&
                    llama_batch_ext_set_output_logits(batch,j,i==n-1),"invalid draft batch");
        }
        require(!llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch),"draft decode");
        llama_synchronize(ctx);
        require(llama_memory_seq_pos_max(mem,0)==n-1,"wrong KV length");
        const float * row=llama_get_logits_ith(ctx,-1);
        require(row,"missing scores");
        int best=-1;
        float top=-std::numeric_limits<float>::infinity(), second=top;
        for (int i=0;i<llama_vocab_n_tokens(smol);++i) {
            float v=row[i];
            require(std::isfinite(v),"nonfinite draft score");
            if (v>top) { best=i; second=top; top=v; }
            else if (v>second) second=v;
        }
        return {best,double(top)-second};
    }

    void step(int token) {
        auto t=watch::now();
        commit(token);
        auto seq=valid ? encode(smol,text,true) : ids{};
        size_t keep=0;
        while (keep<seq.size() && keep<past.size() && seq[keep]==past[keep]) ++keep;
        if (keep && keep==seq.size()) --keep;
        const int base=int(seq.size());
        std::string out="{\"id\":"+std::to_string(token)+",\"old\":"+std::to_string(past.size())+
                        ",\"keep\":"+std::to_string(keep)+",\"base\":"+std::to_string(base)+",\"roll\":[";
        if (!seq.empty() && base+2<=1024 && seq.size()-keep<=256) {
            trim(int(keep));
            past=seq;
            std::string suffix;
            for (int k=0;k<3;++k) {
                auto [id,margin]=predict(seq,k ? int(seq.size())-1 : int(keep));
                auto p=piece(smol,id);
                const bool ok=supported(p);
                suffix+=p;
                auto tokens=ok ? propose(suffix) : ids{};
                const auto us=elapsed(t);
                if (k) out+=',';
                out+="{\"token\":"+std::to_string(id)+",\"gap\":"+std::to_string(margin)+
                     ",\"us\":"+std::to_string(us)+",\"proposal\":[";
                for (size_t j=0;j<tokens.size();++j) {
                    if (j) out+=',';
                    out+=std::to_string(tokens[j]);
                }
                out+="]}";
                if (!ok) break;
                seq.push_back(id);
            }
            trim(base);
        }
        std::cout << out << "],\"us\":" << elapsed(t) << "}" << std::endl;
    }
};

llama_token read_id() {
    int id=-1;
    require(bool(std::cin>>id) && id>=0 && id<201088,"invalid input ID");
    return id;
}

int run(const char * model, const char * vocabulary) {
    auto t=watch::now();
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    require(!sched_getaffinity(0,sizeof(allowed),&allowed) && CPU_COUNT(&allowed)==3,"use three CPUs");
    llama_backend_init();
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=0;
    mp.load_mode=LLAMA_LOAD_MODE_MMAP;
    mp.lazy_mode=LLAMA_LAZY_MODE_AUTO;
    mp.use_extra_bufts=false;
    mp.vocab_only=true;
    auto * target=llama_model_load_from_file(vocabulary,mp);
    require(target && llama_vocab_n_tokens(llama_model_get_vocab(target))==201088,"target vocabulary");
    mp.vocab_only=false;
    auto * small=llama_model_load_from_file(model,mp);
    require(small && llama_vocab_n_tokens(llama_model_get_vocab(small))==49152,"draft vocabulary");
    auto cp=llama_context_default_params();
    cp.n_ctx=1024;
    cp.n_batch=cp.n_ubatch=256;
    cp.n_threads=cp.n_threads_batch=3;
    auto * ctx=llama_init_from_model(small,cp);
    require(ctx,"draft context");
    auto tp=ggml_threadpool_params_default(3);
    tp.strict_cpu=true;
    tp.poll=0;
    std::fill_n(tp.cpumask,GGML_MAX_N_THREADS,false);
    for (int i=0;i<CPU_SETSIZE;++i) {
        if (CPU_ISSET(i,&allowed)) {
            require(i<GGML_MAX_N_THREADS,"affinity out of range");
            tp.cpumask[i]=true;
        }
    }
    auto * pool=ggml_threadpool_new(&tp);
    require(pool,"pool");
    llama_attach_threadpool(ctx,pool,nullptr);
    {
        draft d(ctx,llama_model_get_vocab(small),llama_model_get_vocab(target));
        std::cout << "{\"setup_us\":" << elapsed(t) << "}" << std::endl;
        int n=0;
        for (;;) {
            char op=0;
            require(bool(std::cin>>op),"truncated protocol");
            if (op=='Q') break;
            if (op=='P') {
                require(bool(std::cin>>n) && n>0 && n<=128,"bad prompt size");
                auto start=watch::now();
                d.reset();
                for (int i=0;i<n;++i) d.commit(read_id());
                std::cout << "{\"prompt\":" << n << ",\"us\":" << elapsed(start) << "}" << std::endl;
            } else {
                require(op=='N' && n>0 && ++n<=256,"bad protocol");
                d.step(read_id());
            }
        }
        rusage resource{};
        require(!getrusage(RUSAGE_SELF,&resource),"rusage");
        std::cout << "{\"peak_kib\":" << resource.ru_maxrss << "}" << std::endl;
    }
    llama_detach_threadpool(ctx);
    ggml_threadpool_free(pool);
    llama_free(ctx);
    llama_model_free(small);
    llama_model_free(target);
    llama_backend_free();
    return 0;
}
} // namespace

int main(int argc, char ** argv) {
    try {
        require(argc==3,"usage: draft smollm2.gguf gpt-oss.gguf");
        return run(argv[1],argv[2]);
    } catch (const std::exception & ex) {
        std::fprintf(stderr,"draft error: %s\n",ex.what());
        return 1;
    }
}
