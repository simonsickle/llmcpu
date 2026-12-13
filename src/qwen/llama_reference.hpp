#pragma once
// Optional CPU-only comparison adapter. Plain decoding uses one sequence
// per stream. For matched speculation, distinct llama.cpp sequence IDs
// share the main prefix and give each alternate leaf its own KV position.
#include "llama.h"
#include "engine.hpp"
namespace qw {
struct Reference {
    llama_model *model=nullptr;
    llama_context *ctx=nullptr;
    llama_batch input{};
    int vocab,active_leaves=0;
    bool timing=false;
    Reference(const char *path,int capacity,int streams,bool tree) {
        llama_log_set([](ggml_log_level level,const char *s,void *){
            if(level==GGML_LOG_LEVEL_ERROR) std::fputs(s,stderr);
        },nullptr);
        llama_backend_init();
        auto mp=llama_model_default_params();
        mp.n_gpu_layers=0;
        model=llama_model_load_from_file(path,mp);
        if(!model) {
            llama_backend_free();
            throw std::runtime_error("Failed to load GGUF in llama.cpp");
        }
        auto cp=llama_context_default_params();
        cp.n_ctx=((capacity+(tree?lanes:0)+255)/256*256)*streams;
        cp.n_seq_max=tree?lanes:streams;
        if(tree) cp.kv_unified=true;
        cp.n_threads=cp.n_threads_batch=omp_get_max_threads();
        cp.n_batch=cp.n_ubatch=512;
        cp.type_k=cp.type_v=GGML_TYPE_F16;
        cp.offload_kqv=false;
        cp.op_offload=false;
        ctx=llama_init_from_model(model,cp);
        if(!ctx) {
            llama_model_free(model);
            llama_backend_free();
            throw std::runtime_error("Failed to start llama.cpp");
        }
        input=llama_batch_init(512,0,tree?lanes:1);
        vocab=llama_vocab_n_tokens(llama_model_get_vocab(model));
    }
    Reference(const Reference &)=delete;
    ~Reference(){
        llama_batch_free(input);
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
    }
    void evaluate(const Request *r,int n,bool want_logits=true,int=1){
        auto mem=llama_get_memory(ctx);
        for(int id=1;id<=active_leaves;id++)
            require(llama_memory_seq_rm(mem,id,0,-1),"Could not clear alternate KV");
        int main=n;
        while(main && r[main-1].side>=0) main--;
        active_leaves=n-main;
        for(int j=main;j<n;j++) {
            require(r[j].side==j-main && main>0,"Bad alternative position");
            llama_memory_seq_cp(mem,0,r[j].side+1,0,r[0].pos);
        }
        input.n_tokens=n;
        for(int b=0;b<n;b++){
            input.token[b]=r[b].id; input.pos[b]=r[b].pos;
            input.n_seq_id[b]=1;
            input.seq_id[b][0]=b<main?r[b].stream:r[b].side+1;
            // The new portion of the shared prefix is in this same batch.
            if(b<main) for(int j=main;j<n;j++)
                if(r[b].pos<r[j].pos) input.seq_id[b][input.n_seq_id[b]++]=r[j].side+1;
            input.logits[b]=want_logits;
        }
        require(llama_decode(ctx,input)==0,"llama_decode failed");
        llama_synchronize(ctx);
    }
    void clear(){
        llama_memory_clear(llama_get_memory(ctx),false);
        active_leaves=0;
    }
    void commit(const Request &leaf){
        rewind(leaf.pos);
        llama_memory_seq_cp(llama_get_memory(ctx),leaf.side+1,0,leaf.pos,leaf.pos+1);
    }
    void rewind(int pos){
        require(llama_memory_seq_rm(llama_get_memory(ctx),0,pos,-1),"KV rollback failed");
    }
    const float *row(int i){ return llama_get_logits_ith(ctx,i); }
};
} // namespace qw
