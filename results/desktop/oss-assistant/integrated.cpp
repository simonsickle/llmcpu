// Keep the initial, independently executable assistant immutable and reuse
// exactly its tokenizer bridge and greedy evaluator.
#define main draft_worker_entry
#include "draft.cpp"
#undef main

#include <array>
#include <openssl/sha.h>

namespace {
constexpr int width=201088;

std::string fingerprint(const float * logits) {
    unsigned char buf[SHA256_DIGEST_LENGTH];
    require(SHA256(reinterpret_cast<const unsigned char *>(logits),width*sizeof(float),buf),
            "score digest");
    const char * hex="0123456789abcdef";
    std::string out;
    for (auto v:buf) {
        out+=hex[v>>4];
        out+=hex[v&15];
    }
    return out;
}

struct row {
    int winner=-1;
    std::string sha;
};

struct evaluator {
    llama_context * ctx;
    llama_memory_t mem;
    llama_batch_ext * batch;
    std::vector<unsigned char> skip;

    explicit evaluator(llama_context * c, const llama_vocab * v)
        : ctx(c), mem(llama_get_memory(c)), batch(llama_batch_ext_init(c)), skip(width) {
        require(mem && batch,"target KV");
        for (int i=0;i<width;++i) skip[i]=llama_vocab_is_eog(v,i);
        int n=0;
        const auto * banned=llama_vocab_get_suppress_tokens(v,&n);
        for (int j=0;j<n;++j) {
            require(banned[j]>=0 && banned[j]<width,"suppression");
            skip[banned[j]]=true;
        }
    }
    ~evaluator() { llama_batch_ext_free(batch); }

    void reset() {
        llama_synchronize(ctx);
        llama_memory_clear(mem,true);
        require(llama_memory_seq_pos_max(mem,0)==-1,"target clear");
    }
    void trim(int next) {
        if (llama_memory_seq_pos_max(mem,0)>=next)
            require(llama_memory_seq_rm(mem,0,next,-1),"rollback");
        require(llama_memory_seq_pos_max(mem,0)==next-1,"rollback position");
    }

    void process(const int * tokens, int n, int pos, bool prompt, bool proof, row * out) {
        require(n>0 && pos>=0 && pos+n<=128 && llama_memory_seq_pos_max(mem,0)==pos-1,
                "target position");
        llama_batch_ext_clear(batch);
        for (int i=0;i<n;++i) {
            const int j=llama_batch_ext_add_token(batch,0,tokens[i]);
            const llama_pos at=pos+i;
            require(i==j && llama_batch_ext_set_pos(batch,j,&at) &&
                    llama_batch_ext_set_output_logits(batch,j,!prompt || i==n-1),"target batch");
        }
        require(!llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch),"target process");
        llama_synchronize(ctx);
        require(llama_memory_seq_pos_max(mem,0)==pos+n-1,"target extent");
        for (int j=0;j<(prompt ? 1 : n);++j) {
            const float * logits=llama_get_logits_ith(ctx,prompt ? -1 : j);
            require(logits,"missing target scores");
            int best=-1;
            float top=-std::numeric_limits<float>::infinity();
            for (int id=0;id<width;++id) {
                float score=logits[id];
                require(std::isfinite(score),"nonfinite target scores");
                if (score>top && !skip[id]) { best=id; top=score; }
            }
            require(best>=0,"empty target");
            out[j].winner=best;
            if (proof) out[j].sha=fingerprint(logits);
        }
    }
};

// Predict from the current draft KV plus all newly accepted IDs. After a hit
// the next call may need more than one fresh draft input.
ids suggest(draft & d, int max_roll, double threshold, int remaining) {
    if (!d.valid || remaining<2) return {};
    auto seq=encode(d.smol,d.text,true);
    size_t keep=0;
    while (keep<seq.size() && keep<d.past.size() && d.past[keep]==seq[keep]) ++keep;
    if (keep && keep==seq.size()) --keep;
    const int base=int(seq.size());
    if (!base || base+2>1024 || seq.size()-keep>256) return {};
    d.trim(int(keep));
    d.past=seq;
    ids proposal;
    std::string suffix;
    for (int k=0;k<max_roll;++k) {
        auto [tok,gap]=d.predict(seq,k ? int(seq.size())-1 : int(keep));
        if (std::round(gap*1e6)/1e6<threshold) break;
        auto p=piece(d.smol,tok);
        if (!supported(p)) break;
        suffix+=p;
        auto candidate=d.propose(suffix);
        if (!candidate.empty()) {
            candidate.resize(std::min(int(candidate.size()),std::min(remaining-1,max_roll)));
            proposal=std::move(candidate);
        }
        seq.push_back(tok);
    }
    d.trim(base);
    return proposal;
}

struct group {
    ids proposal;
    int accepted=0;
    std::array<row,4> columns;
    long long draft_us=0,target_us=0;
};

void write_row(const row & r) {
    std::cout << "[" << r.winner << ",\"" << r.sha << "\"]";
}

void generate(evaluator & e, draft & d, bool proof, char mode, const ids & prompt, int n,
              int depth, double threshold) {
    const bool assisted=mode!='D';
    rusage before{},after{};
    require(!getrusage(RUSAGE_SELF,&before),"before");
    std::vector<group> groups;
    groups.reserve(n);
    ids delivered;
    delivered.reserve(n);
    row first;
    const int prefix=int(prompt.size());
    auto start=watch::now();
    e.reset();
    e.process(prompt.data(),prefix,0,true,proof,&first);
    delivered.push_back(first.winner);
    auto ttft=elapsed(start);
    auto setup=watch::now();
    if (assisted) {
        d.reset();
        for (int token:prompt) d.commit(token);
    }
    const auto draft_reset=elapsed(setup);
    while (int(delivered.size())<n) {
        groups.emplace_back();
        auto & g=groups.back();
        const int anchor=int(delivered.size())-1;
        const int pos=prefix+anchor;
        auto call=watch::now();
        if (assisted) {
            d.commit(delivered.back());
            g.proposal=suggest(d,depth,threshold,n-anchor-1);
            g.draft_us=elapsed(call);
        }
        int input[4]={delivered.back(),0,0,0};
        const int count=int(g.proposal.size())+1;
        require(count<=4 && pos+count<prefix+n,"invalid group width");
        std::copy(g.proposal.begin(),g.proposal.end(),input+1);
        auto target_start=watch::now();
        if (mode=='S') {
            for (int j=0;j<count;++j)
                e.process(input+j,1,pos+j,false,proof,&g.columns[j]);
        } else {
            e.process(input,count,pos,false,proof,g.columns.data());
        }
        // The next token always comes from a target score. All guesses after
        // the first mismatch are discarded even if another happens to match.
        while (g.accepted<count-1 && g.columns[g.accepted].winner==g.proposal[g.accepted])
            ++g.accepted;
        for (int j=0;j<=g.accepted;++j) delivered.push_back(g.columns[j].winner);
        e.trim(pos+1+g.accepted);
        g.target_us=elapsed(target_start);
        if (g.accepted) {
            auto t=watch::now();
            for (int j=0;j<g.accepted;++j) d.commit(g.columns[j].winner);
            g.draft_us+=elapsed(t);
        }
    }
    const auto total=elapsed(start);
    require(!getrusage(RUSAGE_SELF,&after),"after");
    require(int(delivered.size())==n && llama_memory_seq_pos_max(e.mem,0)==prefix+n-2,"final extent");
    std::cout << "{\"mode\":\"" << mode << "\",\"first\":";
    write_row(first);
    std::cout << ",\"ttft_us\":" << ttft << ",\"total_us\":" << total
              << ",\"draft_reset_us\":" << (assisted ? draft_reset : 0)
              << ",\"peak_kib\":" << after.ru_maxrss
              << ",\"faults\":[" << after.ru_minflt-before.ru_minflt << ","
              << after.ru_majflt-before.ru_majflt << "],\"groups\":[";
    bool sep=false;
    for (const auto & g:groups) {
        if (sep) std::cout << ',';
        sep=true;
        std::cout << "{\"draft_us\":" << g.draft_us << ",\"target_us\":" << g.target_us << ",\"guess\":[";
        for (size_t i=0;i<g.proposal.size();++i) {
            if (i) std::cout << ',';
            std::cout << g.proposal[i];
        }
        std::cout << "],\"accept\":" << g.accepted << ",\"rows\":[";
        for (size_t j=0;j<=g.proposal.size();++j) {
            if (j) std::cout << ',';
            write_row(g.columns[j]);
        }
        std::cout << "]}";
    }
    std::cout << "]}" << std::endl;
}

int integrated(const char * large_path, const char * small_path, bool proof,
               int depth, double threshold) {
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    require(!sched_getaffinity(0,sizeof(allowed),&allowed) && CPU_COUNT(&allowed)==3,"affinity");
    auto start=watch::now();
    llama_backend_init();
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=0;
    mp.load_mode=LLAMA_LOAD_MODE_MMAP;
    mp.lazy_mode=LLAMA_LAZY_MODE_AUTO;
    mp.use_extra_bufts=false;
    auto cp=llama_context_default_params();
    cp.n_ctx=1024;
    cp.n_batch=cp.n_ubatch=256;
    cp.n_threads=cp.n_threads_batch=3;
    auto * large=llama_model_load_from_file(large_path,mp);
    require(large && llama_vocab_n_tokens(llama_model_get_vocab(large))==width,"large model");
    auto * ctx=llama_init_from_model(large,cp);
    require(ctx,"target context");
    auto target_setup=elapsed(start);
    auto assistant_start=watch::now();
    auto * small=llama_model_load_from_file(small_path,mp);
    require(small && llama_vocab_n_tokens(llama_model_get_vocab(small))==49152,"small model");
    auto * sc=llama_init_from_model(small,cp);
    require(sc,"draft context");
    auto assistant_setup=elapsed(assistant_start);
    auto tp=ggml_threadpool_params_default(3);
    tp.strict_cpu=true;
    tp.poll=0;
    std::fill_n(tp.cpumask,GGML_MAX_N_THREADS,false);
    for (int i=0;i<CPU_SETSIZE;++i) {
        if (CPU_ISSET(i,&allowed)) {
            require(i<GGML_MAX_N_THREADS,"affinity");
            tp.cpumask[i]=true;
        }
    }
    auto * pool=ggml_threadpool_new(&tp);
    require(pool,"pool");
    llama_attach_threadpool(ctx,pool,nullptr);
    llama_attach_threadpool(sc,pool,nullptr);
    {
        evaluator e(ctx,llama_model_get_vocab(large));
        draft d(sc,llama_model_get_vocab(small),llama_model_get_vocab(large));
        std::cout << "{\"target_us\":" << target_setup << ",\"assistant_us\":" << assistant_setup
                  << ",\"setup_us\":" << elapsed(start) << "}" << std::endl;
        for (;;) {
            char mode=0;
            require(bool(std::cin>>mode),"missing command");
            if (mode=='Q') break;
            require(mode=='D' || mode=='G' || (proof && mode=='S'),"bad mode");
            int p=0,n=0;
            require(bool(std::cin>>p>>n) && p>1 && p<=32 && n>1 && n<=96 && p+n<=128,"length");
            ids prompt;
            for (int i=0;i<p;++i) prompt.push_back(read_id());
            generate(e,d,proof,mode,prompt,n,depth,threshold);
        }
    }
    llama_detach_threadpool(sc);
    llama_detach_threadpool(ctx);
    ggml_threadpool_free(pool);
    llama_free(sc);
    llama_free(ctx);
    llama_model_free(small);
    llama_model_free(large);
    llama_backend_free();
    return 0;
}
} // namespace

int main(int argc, char ** argv) {
    try {
        require(argc==6,"usage: verify target.gguf draft.gguf proof|time 1|3 0|3");
        const std::string phase=argv[3],depth=argv[4],gap=argv[5];
        require((phase=="proof" || phase=="time") && (depth=="1" || depth=="3") &&
                (gap=="0" || gap=="3"),"invalid configuration");
        return integrated(argv[1],argv[2],phase=="proof",std::stoi(depth),std::stod(gap));
    } catch (const std::exception & ex) {
        std::fprintf(stderr,"integration error: %s\n",ex.what());
        return 1;
    }
}
