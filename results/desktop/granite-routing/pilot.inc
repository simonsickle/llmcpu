struct Sample {
    bool enabled;
    ns wall,cpu,runq;
    long voluntary,involuntary,minor,major;
    int calls[3];
    strips::Work work;
};

void profile(const char * path,int n,int pairs,int poll,int mask) {
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    require(!sched_getaffinity(0,sizeof(allowed),&allowed) && CPU_COUNT(&allowed)==workers,"use CPUs 0,2,4");
    for (int id:cpus) require(CPU_ISSET(id,&allowed),"wrong CPU");
    require(llmcpu_avx512() && llmcpu_vnni(),"CPU does not expose AVX-512 VNNI");
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=0;
    mp.load_mode=LLAMA_LOAD_MODE_MMAP;
    mp.lazy_mode=LLAMA_LAZY_MODE_AUTO;
    mp.use_extra_bufts=use_repack;
    auto * model=llama_model_load_from_file(path,mp);
    require(model && llama_model_n_layer(model)==layers && llama_model_n_embd(model)==1024,"model shape");
    const auto * vocab=llama_model_get_vocab(model);
    require(llama_vocab_n_tokens(vocab)==out_width,"vocabulary");
    const auto prompt=input(vocab,prefill);
    auto cp=llama_context_default_params();
    cp.n_ctx=256;
    cp.n_batch=cp.n_ubatch=prefill;
    cp.n_threads=cp.n_threads_batch=workers;
    cp.swa_full=false;
    auto * ctx=llama_init_from_model(model,cp);
    require(ctx && llama_n_ctx(ctx)==256 && llama_n_batch(ctx)==prefill &&
            llama_n_ubatch(ctx)==prefill,"context");
    auto * batch=llama_batch_ext_init(ctx);
    auto mem=llama_get_memory(ctx);
    require(batch && mem,"batch or memory");
    auto tp=ggml_threadpool_params_default(workers);
    tp.strict_cpu=true;
    tp.poll=unsigned(poll);
    std::fill_n(tp.cpumask,GGML_MAX_N_THREADS,false);
    for (int id:cpus) tp.cpumask[id]=true;
    auto * pool=ggml_threadpool_new(&tp);
    require(pool,"worker pool");
    llama_attach_threadpool(ctx,pool,nullptr);

    auto add=[&](int j,llama_token token,llama_pos pos,bool scores) {
        require(llama_batch_ext_add_token(batch,0,token)==j && llama_batch_ext_set_pos(batch,j,&pos) &&
                llama_batch_ext_set_output_logits(batch,j,scores),"batch setup");
    };
    auto process=[&] {
        require(llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch)==0,"process");
        llama_synchronize(ctx);
    };
    auto top=[](const float * p) {
        for (int i=0;i<out_width;++i) require(std::isfinite(p[i]),"nonfinite score");
        return llama_token(std::max_element(p,p+out_width)-p);
    };

    // One unmodified prompt. Reset only the suffix between trials.
    llama_batch_ext_clear(batch);
    for (int j=0;j<prefill;++j) add(j,prompt[j],j,j==prefill-1);
    process();
    auto * row=llama_get_logits_ith(ctx,-1);
    require(row,"missing prompt scores");
    const auto prefill_hash=digest(row,out_width*sizeof(float));
    std::vector<llama_token> tokens{top(row)};
    std::vector<float> reference(size_t(n)*out_width);
    std::vector<Sample> samples;
    samples.reserve(2*pairs);

    auto trial=[&](bool enabled,bool warm) {
        const bool establish=warm && !enabled;
        require(llama_memory_seq_rm(mem,0,prefill,-1) &&
                llama_memory_seq_pos_max(mem,0)==prefill-1,"suffix rewind");
        for (auto & c:counters) {
            for (int & count:c.calls) count=0;
            c.work={};
        }
        const int scope=enabled ? mask : 0;
        mode.store(scope);
        const auto q0=runqueue();
        rusage start{},finish{};
        require(!getrusage(RUSAGE_SELF,&start),"getrusage start");
        Sample s{};
        s.enabled=enabled;
        for (int j=0;j<n;++j) {
            llama_batch_ext_clear(batch);
            add(0,tokens[j],prefill+j,true);
            const ns w0=clock_ns(CLOCK_MONOTONIC_RAW);
            const ns c0=clock_ns(CLOCK_PROCESS_CPUTIME_ID);
            process();
            const ns c1=clock_ns(CLOCK_PROCESS_CPUTIME_ID);
            const ns w1=clock_ns(CLOCK_MONOTONIC_RAW);
            s.wall+=w1-w0;
            s.cpu+=c1-c0;
            row=llama_get_logits_ith(ctx,-1);
            require(row && llama_memory_seq_pos_max(mem,0)==prefill+j,"scores or KV position");
            auto * target=reference.data()+size_t(j)*out_width;
            if (establish) {
                std::copy_n(row,out_width,target);
                tokens.push_back(top(row));
            } else {
                require(!std::memcmp(row,target,out_width*sizeof(float)),"full FP32 score mismatch");
            }
        }
        require(!getrusage(RUSAGE_SELF,&finish),"getrusage finish");
        const auto q1=runqueue();
        mode.store(-1);
        s.runq=q0<0 || q1<q0 ? -1 : q1-q0;
        s.voluntary=finish.ru_nvcsw-start.ru_nvcsw;
        s.involuntary=finish.ru_nivcsw-start.ru_nivcsw;
        s.minor=finish.ru_minflt-start.ru_minflt;
        s.major=finish.ru_majflt-start.ru_majflt;
        int hot=0;
        for (int k=0;k<3;++k) if (scope&(1<<k)) hot+=expected[k]*n;
        for (const auto & c:counters) {
            for (int k=0;k<3;++k) {
                if (c.calls[k]!=expected[k]*n)
                    std::fprintf(stderr,"observed %d %d %d for %d steps\n",c.calls[0],c.calls[1],c.calls[2],n);
                require(c.calls[k]==expected[k]*n,"unexpected count per worker");
                s.calls[k]+=c.calls[k];
            }
            require(c.work.products==hot,"unexpected worker dispatch");
            s.work.products+=c.work.products;
            s.work.pieces+=c.work.pieces;
            s.work.rows+=c.work.rows;
            s.work.conversions+=c.work.conversions;
        }
        const int gate=(scope&1) ? expected[0]*n : 0;
        require(s.work.pieces==10*hot && s.work.rows==8*(512*gate+1024*(hot-gate)) &&
                s.work.conversions==3*gate+10*(hot-gate),"candidate coverage");
        if (!warm) samples.push_back(s);
    };

    trial(false,true);
    trial(true,true);
    for (int i=0;i<pairs;i+=2) {
        const bool b=(i/2)%2;
        trial(b,false);
        trial(!b,false);
        trial(!b,false);
        trial(b,false);
    }
    auto ids=[](const char * name,const std::vector<llama_token> & seq) {
        std::printf("\"%s\":[",name);
        for (size_t j=0;j<seq.size();++j) std::printf("%s%d",j?",":"",int(seq[j]));
        std::printf("],");
    };
    std::puts("{");
    ids("prompt",prompt);
    ids("greedy",tokens);
    std::printf("\"steps\":%d,\"pairs\":%d,\"poll\":%d,\"scope\":%d,\"repack\":%s,"
                "\"context\":%u,\"batch\":%u,\"ubatch\":%u,\"width\":%d,"
                "\"prompt_sha256\":\"%s\",\"prefill_sha256\":\"%s\",\"logits_sha256\":\"%s\","
                "\"samples\":[",n,pairs,poll,mask,use_repack?"true":"false",llama_n_ctx(ctx),
                llama_n_batch(ctx),llama_n_ubatch(ctx),out_width,input_digest(prompt).c_str(),
                prefill_hash.c_str(),digest(reference.data(),reference.size()*sizeof(float)).c_str());
    for (size_t j=0;j<samples.size();++j) {
        const auto & s=samples[j];
        const auto delay=s.runq<0 ? std::string("null") : std::to_string(s.runq);
        std::printf("%s{\"on\":%s,\"wall_ns\":%lld,\"cpu_ns\":%lld,\"runqueue_ns\":%s,"
                    "\"voluntary\":%ld,\"involuntary\":%ld,\"minor\":%ld,\"major\":%ld,"
                    "\"worker_calls\":[%d,%d,%d],\"taken\":%d,\"pieces\":%d,"
                    "\"rows\":%d,\"quantized\":%d}",j?",":"",s.enabled?"true":"false",
                    s.wall,s.cpu,delay.c_str(),s.voluntary,s.involuntary,s.minor,s.major,
                    s.calls[0],s.calls[1],s.calls[2],s.work.products,s.work.pieces,s.work.rows,s.work.conversions);
    }
    std::puts("]}");
    llama_detach_threadpool(ctx);
    ggml_threadpool_free(pool);
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
}
} // namespace

int main(int argc,char ** argv) {
    require(argc==7,"usage: profile weights.gguf steps pairs poll scope repack");
    const int n=std::atoi(argv[2]), pairs=std::atoi(argv[3]), poll=std::atoi(argv[4]);
    const int scope=std::atoi(argv[5]);
    use_repack=std::atoi(argv[6])!=0;
    require(n>=1 && n<=96 && pairs>=2 && pairs<=64 && pairs%2==0 && poll>=0 && poll<=100 &&
            scope>=1 && scope<=7,"invalid arguments");
    llama_backend_init();
    ggml_backend_load_all();
    profile(argv[1],n,pairs,poll,scope);
    llama_backend_free();
    return 0;
}
