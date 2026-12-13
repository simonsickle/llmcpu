#pragma once
// Optional measurement adapter. Both engines use the exact same generation
// loop, inputs, context length, greedy selector, timers and stop criteria.
#include "llama.h"
#include "weights.hpp"
namespace qw {
struct Request {int id,pos,stream; int side=-1;};
struct Engine {
    llama_model *model=nullptr;
    llama_context *ctx=nullptr;
    llama_batch input;
    int vocab,streams;
    bool timing=false;
    Engine(const char *path,int capacity,int num_streams,bool,bool):streams(num_streams) {
        llama_log_set([](ggml_log_level level,const char *s,void *){
            if(level==GGML_LOG_LEVEL_ERROR) std::fputs(s,stderr);
        },nullptr);
        llama_backend_init();
        auto mp=llama_model_default_params();
        mp.n_gpu_layers=0;
        model=llama_model_load_from_file(path,mp);
        require(model,"Failed to load GGUF in llama.cpp");
        auto cp=llama_context_default_params();
        cp.n_ctx=((capacity+255)/256*256)*num_streams;
        cp.n_seq_max=num_streams;
        cp.n_threads=cp.n_threads_batch=omp_get_max_threads();
        cp.n_batch=cp.n_ubatch=512;
        cp.type_k=cp.type_v=GGML_TYPE_F16;
        cp.offload_kqv=false;
        cp.op_offload=false;
        ctx=llama_init_from_model(model,cp);
        require(ctx,"Failed to start llama.cpp");
        input=llama_batch_init(512,0,1);
        vocab=llama_vocab_n_tokens(llama_model_get_vocab(model));
    }
    ~Engine(){
        llama_batch_free(input);
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
    }
    void evaluate(const Request *r,int n,bool want_logits=true,int=1){
        input.n_tokens=n;
        for(int b=0;b<n;b++){
            input.token[b]=r[b].id; input.pos[b]=r[b].pos;
            input.n_seq_id[b]=1; input.seq_id[b][0]=r[b].stream;
            input.logits[b]=want_logits;
        }
        require(llama_decode(ctx,input)==0,"llama_decode failed");
        llama_synchronize(ctx);
    }
    void clear(){llama_memory_clear(llama_get_memory(ctx),false);}
    void commit(const Request &){ throw std::logic_error("Unsupported branch"); }
    void rewind(int pos){
        require(llama_memory_seq_rm(llama_get_memory(ctx),0,pos,-1),"KV rollback failed");
    }
    const float *row(int i){ return llama_get_logits_ith(ctx,i); }
};
} // namespace qw
