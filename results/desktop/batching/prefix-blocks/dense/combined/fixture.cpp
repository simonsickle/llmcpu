// Model-free Linux guard. Based on results/desktop/batching/prefix-blocks/dense/fixture.cpp.
// Compile with the corresponding fixture include directory and the candidate's src/desktop.
// The opaque address values here represent metadata and are never dereferenced.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

enum { LLM_ARCH_QWEN2, LLM_ARCH_QWEN3, LLM_ARCH_GRANITE_MOE,
       LLAMA_FTYPE_MOSTLY_Q4_K_M, LLAMA_FTYPE_MOSTLY_Q8_0,
       GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, LLAMA_LOAD_MODE_MMAP,
       LLAMA_CONTEXT_TYPE_DEFAULT, LLAMA_PROCESS_TYPE_DECODE };

struct ggml_tensor {
    int type;
    int64_t ne[2];
    void * data=reinterpret_cast<void *>(uintptr_t(0x11000));
    bool matrix=true, contiguous=true;
};
static bool ggml_is_matrix(const ggml_tensor * t) { return t->matrix; }
static bool ggml_is_contiguous(const ggml_tensor * t) { return t->contiguous; }
static size_t ggml_nbytes(const ggml_tensor * t) {
    return size_t(t->ne[0]/256 * t->ne[1]) * (t->type==GGML_TYPE_Q6_K ? 210 : 144);
}
struct layer {
    ggml_tensor * wq, * wk, * wv, * wo, * ffn_gate, * ffn_up, * ffn_down, * wqkv=nullptr;
};
struct hp {
    uint32_t layers, n_embd, heads, kv, ff;
    uint32_t n_expert=0, head_size=128, n_swa=0;
    uint32_t n_layer() const { return layers; }
    uint32_t n_head(uint32_t) const { return heads; }
    uint32_t n_head_kv(uint32_t) const { return kv; }
    uint32_t n_embd_head_k(uint32_t) const { return head_size; }
    uint32_t n_embd_head_v(uint32_t) const { return head_size; }
    uint32_t n_ff(uint32_t) const { return ff; }
};
struct memory { virtual ~memory() = default; };
struct llama_kv_cache : memory {
    int k=GGML_TYPE_F16, v=GGML_TYPE_F16;
    uint32_t count=1, ctx=2048;
    int type_k() const { return k; }
    int type_v() const { return v; }
    uint32_t get_n_stream() const { return count; }
    uint32_t get_size() const { return ctx; }
};
struct params {
    bool training=false, embeddings=false, embeddings_nextn=false, causal_attn=true,
         kv_unified=false, kv_quantized=false, moe_random_routing=false, flash_attn=true;
    int ctx_type=LLAMA_CONTEXT_TYPE_DEFAULT, n_threads=3, n_threads_batch=3;
    uint32_t n_seq_max=1, n_ctx_seq=2048, n_ubatch=256, n_batch=2048, n_outputs_max_per_seq=1;
};
struct mapping { std::string path; const void * addr; size_t size; };
struct model {
    struct { int n=151936; int n_tokens() const { return n; } } vocab;
    hp hparams{};
    int arch=LLM_ARCH_QWEN2, gpu=0, mode=LLAMA_LOAD_MODE_MMAP, kind=LLAMA_FTYPE_MOSTLY_Q4_K_M;
    ggml_tensor * output=nullptr, * output_b=nullptr, * tok_embd=nullptr;
    std::vector<layer> layers;
    std::vector<mapping> files;
    int n_gpu_layers() const { return gpu; }
    int load_mode() const { return mode; }
    int ftype() const { return kind; }
    const auto & get_mappings() const { return files; }
};
static uint32_t llama_model_n_swa(const model * m) { return m->hparams.n_swa; }
struct llama_context {
    model m;
    params p;
    llama_kv_cache kv;
    const auto & get_model() const { return m; }
    const auto & get_cparams() const { return p; }
    const memory * get_memory() const { return &kv; }
};
struct llama_batch_ext {};
static int llama_process(llama_context *, int, llama_batch_ext *) { return 0; }

// Include the actual private implementation under test.
#include <slot_context.inc>

int main() {
    int n=0;
    const auto expect=[&](bool value,int line) {
        if (!value) {
            std::fprintf(stderr,"guard fixture mismatch at line %d\n",line);
            std::exit(1);
        }
        ++n;
    };
#define TEST(x) expect((x),__LINE__)
#define DECLINE(field,bad) do { auto saved=(field); (field)=(bad); TEST(!dense()); (field)=saved; } while (0)
    for (bool q25 : {false,true}) {
        clearenv();
        llama_context ctx;
        auto & m=ctx.m;
        auto & p=ctx.p;
        auto & cache=ctx.kv;
        const auto * name=q25 ? "qwen2.5-1.5b" : "qwen3-4b";
        const auto * other=q25 ? "qwen3-4b" : "qwen2.5-1.5b";
        const int cols=q25 ? 1536 : 2560, kv=q25 ? 256 : 1024, query=q25 ? 1536 : 4096;
        const int ff=q25 ? 8960 : 9728;
        ggml_tensor head{GGML_TYPE_Q6_K,{cols,151936}};
        ggml_tensor q{GGML_TYPE_Q4_K,{cols,query}}, k{GGML_TYPE_Q4_K,{cols,kv}};
        ggml_tensor v{GGML_TYPE_Q6_K,{cols,kv}}, o{GGML_TYPE_Q4_K,{query,cols}};
        ggml_tensor gate{GGML_TYPE_Q4_K,{cols,ff}}, up{GGML_TYPE_Q4_K,{cols,ff}}, down{GGML_TYPE_Q6_K,{ff,cols}};
        m.arch=q25 ? LLM_ARCH_QWEN2 : LLM_ARCH_QWEN3;
        m.hparams=q25 ? hp{28,1536,12,2,8960} : hp{36,2560,32,8,9728};
        m.output=&head;
        m.layers.resize(m.hparams.n_layer(),layer{&q,&k,&v,&o,&gate,&up,&down});
        m.files.push_back({q25 ? "/models/qwen2.5-1.5b-instruct-q4_k_m.gguf" : "C:\\models\\Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
                           reinterpret_cast<const void *>(uintptr_t(0x10000)),q25 ? 1117320736ULL : 2497281120ULL});
        auto dense=[&]{return llmcpu_slots::prefix_dense(&ctx);};
        setenv("LLMCPU_INDEPENDENT","kv",1);
        TEST(!dense());
        setenv("LLMCPU_PREFIX_DENSE",other,1);
        TEST(!dense());
        setenv("LLMCPU_PREFIX_DENSE","",1);
        TEST(!dense());
        setenv("LLMCPU_PREFIX_DENSE",name,1);
        unsetenv("LLMCPU_INDEPENDENT");
        TEST(!dense());
        setenv("LLMCPU_INDEPENDENT","1",1);
        TEST(!dense());
        setenv("LLMCPU_INDEPENDENT","kv",1);
        TEST(dense());
        TEST(!llmcpu_slots::prefix_dense(nullptr));
        TEST(!llmcpu_slots::partial_qwen(&ctx));
        for (const auto * key : {"LLMCPU_SLOT_DENSE","LLMCPU_SLOT_POLICY","LLMCPU_GROUPED_KV",
                                 "LLMCPU_SLOT_OSS","LLMCPU_PREFIX_PARTIAL","LLMCPU_PREFIX_OSS","LLMCPU_PREFIX_BANKS"}) {
            setenv(key,"1",1);
            TEST(!dense());
            unsetenv(key);
        }
        DECLINE(m.kind,LLAMA_FTYPE_MOSTLY_Q8_0);
        DECLINE(m.arch,LLM_ARCH_GRANITE_MOE);
        DECLINE(m.hparams.n_expert,8);
        DECLINE(m.hparams.n_swa,128);
        DECLINE(m.hparams.layers,24);
        DECLINE(m.hparams.n_embd,1024);
        DECLINE(m.hparams.heads,8);
        DECLINE(m.hparams.kv,1);
        DECLINE(m.hparams.ff,1024);
        DECLINE(m.hparams.head_size,64);
        DECLINE(m.vocab.n,151937);
        DECLINE(m.output_b,&head);
        DECLINE(m.output,nullptr);
        DECLINE(head.type,GGML_TYPE_Q4_K);
        DECLINE(m.gpu,1);
        DECLINE(m.mode,-1);
        DECLINE(m.files[0].path,"renamed.gguf");
        DECLINE(m.files[0].size,m.files[0].size+1);
        DECLINE(m.files[0].addr,nullptr);
        m.files.push_back(m.files.front());
        TEST(!dense());
        m.files.pop_back();
        DECLINE(m.layers.back().wqkv,&q);
        DECLINE(m.layers.back().wk,nullptr);
        DECLINE(k.type,GGML_TYPE_F16);
        for (auto * t : {&head,&q,&k,&v,&o,&gate,&up,&down}) {
            DECLINE(t->data,nullptr);
            DECLINE(t->data,reinterpret_cast<void *>(uintptr_t(0xffff)));
            DECLINE(t->data,reinterpret_cast<void *>(uintptr_t(0x10000+m.files[0].size-1)));
            DECLINE(t->ne[0],t->ne[0]+1);
            DECLINE(t->ne[1],t->ne[1]+1);
            DECLINE(t->matrix,false);
            DECLINE(t->contiguous,false);
        }
        DECLINE(p.ctx_type,-1);
        DECLINE(p.training,true);
        DECLINE(p.embeddings,true);
        DECLINE(p.embeddings_nextn,true);
        DECLINE(p.causal_attn,false);
        DECLINE(p.kv_unified,true);
        DECLINE(p.kv_quantized,true);
        DECLINE(p.moe_random_routing,true);
        DECLINE(p.flash_attn,false);
        DECLINE(p.n_seq_max,2);
        DECLINE(p.n_ctx_seq,512);
        DECLINE(p.n_ubatch,512);
        DECLINE(p.n_batch,1024);
        DECLINE(p.n_batch,4096);
        DECLINE(p.n_outputs_max_per_seq,2);
        DECLINE(p.n_threads_batch,4);
        DECLINE(cache.k,GGML_TYPE_Q4_K);
        DECLINE(cache.v,GGML_TYPE_Q4_K);
        DECLINE(cache.count,2);
        DECLINE(cache.ctx,1024);
        for (int w : {0,1,3,64,65,256,257}) {
            p.n_threads=p.n_threads_batch=w;
            TEST(dense()==(w>=1 && w<=(q25 ? 64 : 256)));
        }
        p.n_threads=p.n_threads_batch=3;
        TEST(dense());
        // Existing multi-slot mode stays independent of the prefix selector.
        p.n_seq_max=cache.count=4;
        p.n_ctx_seq=p.n_ubatch=cache.ctx=512;
        setenv("LLMCPU_SLOT_POLICY","exact",1);
        TEST(!dense());
        TEST(llmcpu_slots::supported(&ctx)==llmcpu_slots::native);
        setenv("LLMCPU_SLOT_DENSE",name,1);
        TEST(llmcpu_slots::supported(&ctx)==llmcpu_slots::exact);
        setenv("LLMCPU_SLOT_DENSE",other,1);
        TEST(llmcpu_slots::supported(&ctx)==llmcpu_slots::native);
    }
    std::printf("%d synthetic dense prefix gate checks passed\n",n);
}
