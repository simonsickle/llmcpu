// Synthetic metadata for the real private context selector and server gate.
// No GGUF, KV data or HTTP worker is required.
#include "slots.hpp"
#include "prefix_blocks.hpp"
#include <array>
#include <cstdio>
#include <string>
#include <vector>

#define CHECK(x) do { if (!(x)) { \
    std::fprintf(stderr, "check failed at line %d: %s\n", __LINE__, #x); std::exit(1); \
} } while (false)

enum { LLM_ARCH_QWEN2, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, LLM_ARCH_QWEN3, LLM_ARCH_GRANITE_MOE, LLAMA_FTYPE_MOSTLY_Q8_0, LLAMA_FTYPE_MOSTLY_Q4_K_M,
       LLAMA_LOAD_MODE_MMAP, LLAMA_CONTEXT_TYPE_DEFAULT, GGML_TYPE_F16 };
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
struct mapping { std::string path; const void * addr; size_t size; };
struct Memory { virtual ~Memory() = default; };
struct llama_kv_cache : Memory {
    int k=GGML_TYPE_F16, v=GGML_TYPE_F16;
    uint32_t count=4, size=2048;
    int type_k() const { return k; }
    int type_v() const { return v; }
    uint32_t get_n_stream() const { return count; }
    uint32_t get_size() const { return size; }
};
struct Model {
    std::vector<layer> layers;
    std::vector<mapping> files;
    int trained=4096;
    bool encoder=false, hybrid=false, recurrent=false;
    ggml_tensor * output=nullptr, * output_b=nullptr;
    const auto & get_mappings() const { return files; }
    int arch=LLM_ARCH_QWEN3, gpu=0, mode=LLAMA_LOAD_MODE_MMAP, type=LLAMA_FTYPE_MOSTLY_Q8_0;
    struct {
        int n=151936;
        int n_tokens() const { return n; }
    } vocab;
    struct {
        uint32_t layers=28, n_embd=1024, n_expert=0, n_swa=0, width=128;
        uint32_t heads=16, kv=8, ff=3072;
        uint32_t n_ff(uint32_t) const { return ff; }
        bool wrong_heads=false, wrong_kv=false, wrong_key=false, wrong_value=false;
        uint32_t n_layer() const { return layers; }
        uint32_t n_head(uint32_t i) const { return (wrong_heads && i+1==layers) ? 8 : heads; }
        uint32_t n_head_kv(uint32_t i) const { return (wrong_kv && i==0) ? 4 : kv; }
        uint32_t n_embd_head_k(uint32_t i) const { return (wrong_key && i==11) ? 72 : width; }
        uint32_t n_embd_head_v(uint32_t i) const { return (wrong_value && i==17) ? 32 : width; }
    } hparams;
    int n_gpu_layers() const { return gpu; }
    int load_mode() const { return mode; }
    int ftype() const { return type; }
};
struct llama_context {
    struct {
        bool training=false, embeddings=false, embeddings_nextn=false, causal_attn=true,
             kv_unified=false, kv_quantized=false, moe_random_routing=false, flash_attn=true;
        int ctx_type=LLAMA_CONTEXT_TYPE_DEFAULT, n_threads=3, n_threads_batch=3;
        uint32_t n_seq_max=4, n_ctx_seq=2048, n_ubatch=256, n_batch=8192, n_outputs_max_per_seq=1;
    } p;
    Model m;
    llama_kv_cache kv;
    Memory other;
    bool ordinary=true;
    const auto & get_model() const { return m; }
    const auto & get_cparams() const { return p; }
    const Memory * get_memory() const { return ordinary ? static_cast<const Memory *>(&kv) : &other; }
};
uint32_t llama_n_seq_max(const llama_context * c) { return c->p.n_seq_max; }
uint32_t llama_n_batch(const llama_context * c) { return c->p.n_batch; }
uint32_t llama_n_ubatch(const llama_context * c) { return c->p.n_ubatch; }
uint32_t llama_n_ctx_seq(const llama_context * c) { return c->p.n_ctx_seq; }
const Model * llama_get_model(const llama_context * c) { return &c->m; }
const Memory * llama_get_memory(const llama_context * c) { return c->get_memory(); }
const auto * llama_model_get_vocab(const Model * m) { return &m->vocab; }
int llama_vocab_n_tokens(const decltype(Model::vocab) * v) { return v->n_tokens(); }
uint32_t llama_model_n_layer(const Model * m) { return m->hparams.n_layer(); }
uint32_t llama_model_n_embd(const Model * m) { return m->hparams.n_embd; }
uint32_t llama_model_n_swa(const Model * m) { return m->hparams.n_swa; }
int llama_model_n_ctx_train(const Model * m) { return m->trained; }
bool llama_model_has_encoder(const Model * m) { return m->encoder; }
bool llama_model_is_hybrid(const Model * m) { return m->hybrid; }
bool llama_model_is_recurrent(const Model * m) { return m->recurrent; }
int llama_model_meta_val_str(const Model * m, const char *, char * out, size_t size) {
    return std::snprintf(out,size,"%s",m->arch==LLM_ARCH_GRANITE_MOE ? "granitemoe" :
                         m->arch==LLM_ARCH_QWEN3 ? "qwen3" : "qwen2");
}
namespace llmcpu_slots {
#include "selector.inc"
// Unselected single-stream paths use separate model requirements.
bool prefix_oss(const llama_context *) { return false; }
bool partial_qwen(const llama_context *) { return false; }
}

struct Profile {
    llama_context model;
    struct {
        int n_parallel=4, load_mode=LLAMA_LOAD_MODE_MMAP, n_gpu_layers=0, n_cache_reuse=0,
            n_ctx_checkpoints=0, cache_ram_mib=0;
        bool cont_batching=true, no_extra_bufts=true, kv_unified=false, ctx_shift=false, cache_prompt=false;
        std::string slot_save_path;
        bool swa_full=false;
    } params_base;
    struct {
        int n_ctx=2048;
        bool llmcpu_blocks=false, llmcpu_prefix_slots=false, llmcpu_partial=false;
        bool llmcpu_oss=false, llmcpu_oss_reads=false, llmcpu_extend_rewind=false;
        std::string llmcpu_dense;
    } slot;
    bool mctx=false, spec=false, ctx_dft=false;
    bool accepts() const {
        const auto * ctx_tgt=&model;
        constexpr bool layer_reads=false;
        auto slot=this->slot;
#include "server.inc"
        if (slot.llmcpu_blocks) {
            CHECK(slot.llmcpu_prefix_slots==(params_base.n_parallel==4));
            const char * alias=std::getenv("LLMCPU_PREFIX_DENSE");
            CHECK(slot.llmcpu_dense==(alias ? alias : ""));
            CHECK(!slot.llmcpu_oss);
            CHECK(slot.llmcpu_partial==bool(std::getenv("LLMCPU_PREFIX_PARTIAL")));
        }
        return slot.llmcpu_blocks;
    }
};

static void set(const char * key, const char * value) {
    CHECK((value ? setenv(key,value,1) : unsetenv(key))==0);
}

static void profile(bool granite) {
    Profile good;
    if (granite) {
        Model & m=good.model.m;
        m.arch=LLM_ARCH_GRANITE_MOE;
        m.type=LLAMA_FTYPE_MOSTLY_Q4_K_M;
        m.vocab.n=49155;
        m.hparams.layers=24;
        m.hparams.n_expert=32;
        m.hparams.width=64;
    }
    CHECK(good.accepts());
    CHECK(!llmcpu_slots::prefix_slots(nullptr));
#define BAD(field,value) do { Profile x=good; x.field=value; CHECK(!x.accepts()); } while (false)
    BAD(model.m.arch,-1); BAD(model.m.type,-1); BAD(model.m.vocab.n,1024);
    BAD(model.m.gpu,1); BAD(model.m.mode,-1); BAD(model.m.hparams.layers,23);
    BAD(model.m.hparams.n_expert,1); BAD(model.m.hparams.n_embd,512); BAD(model.m.hparams.n_swa,1);
    BAD(model.m.hparams.wrong_heads,true); BAD(model.m.hparams.wrong_kv,true);
    BAD(model.m.hparams.wrong_key,true); BAD(model.m.hparams.wrong_value,true);
    BAD(model.p.training,true); BAD(model.p.ctx_type,-1); BAD(model.p.embeddings,true);
    BAD(model.p.embeddings_nextn,true); BAD(model.p.causal_attn,false); BAD(model.p.kv_unified,true);
    BAD(model.p.kv_quantized,true); BAD(model.p.moe_random_routing,true); BAD(model.p.flash_attn,false);
    BAD(model.p.n_seq_max,3); BAD(model.p.n_ctx_seq,1024); BAD(model.p.n_ubatch,128);
    BAD(model.p.n_batch,2048); BAD(model.p.n_outputs_max_per_seq,2);
    BAD(model.p.n_threads,2); BAD(model.p.n_threads_batch,4);
    BAD(model.ordinary,false); BAD(model.kv.count,1); BAD(model.kv.size,8192);
    BAD(model.kv.k,-1); BAD(model.kv.v,-1);
    BAD(params_base.n_parallel,1); BAD(params_base.n_parallel,3);
    BAD(params_base.no_extra_bufts,false); BAD(params_base.load_mode,-1); BAD(params_base.cont_batching,false);
    BAD(params_base.n_gpu_layers,1); BAD(params_base.ctx_shift,true); BAD(params_base.kv_unified,true);
    BAD(params_base.cache_prompt,true); BAD(params_base.cache_ram_mib,1); BAD(params_base.slot_save_path,"test");
    BAD(params_base.n_cache_reuse,1); BAD(params_base.n_ctx_checkpoints,1); BAD(slot.n_ctx,1024);
    BAD(mctx,true); BAD(spec,true); BAD(ctx_dft,true);
#undef BAD
    for (const char * key : {"LLMCPU_PREFIX_SLOTS","LLMCPU_KV_PAGES","LLMCPU_PREFIX_BLOCKS","LLMCPU_STOCK",
                          "LLMCPU_INDEPENDENT","LLMCPU_DEMAND","LLMCPU_MATRIX_ROWS","LLMCPU_BATCH_MIN"}) {
        std::string old=std::getenv(key);
        set(key,nullptr); CHECK(!good.accepts());
        set(key,"04"); CHECK(!good.accepts());
        set(key,old.c_str());
    }
    for (const char * key : {"LLMCPU_SLOT_POLICY","LLMCPU_SLOT_DENSE","LLMCPU_SLOT_GAPS","LLMCPU_SLOT_OSS",
                          "LLMCPU_GROUPED_KV","LLMCPU_KV512","LLMCPU_FA512","LLMCPU_NO_F32",
                          "LLMCPU_PREFIX_PARTIAL","LLMCPU_PREFIX_BANKS","LLMCPU_PREFIX_DENSE","LLMCPU_PREFIX_OSS",
                          "LLMCPU_PACK_DIR","LLMCPU_PREFETCH"}) {
        set(key,"1"); CHECK(!good.accepts()); set(key,nullptr);
    }
    set("LLMCPU_AVX512","0"); set("LLMCPU_VNNI","0");
    CHECK(good.accepts());
    set("LLMCPU_AVX512",nullptr); set("LLMCPU_VNNI",nullptr);
    // The four-slot request cannot downgrade to one, even when the caller
    // supplies an otherwise eligible one-slot context.
    good.params_base.n_parallel=1;
    good.model.p.n_seq_max=good.model.kv.count=1;
    good.model.p.n_batch=2048;
    CHECK(!good.accepts());
    set("LLMCPU_PREFIX_SLOTS",nullptr);
    CHECK(good.accepts());
    set("LLMCPU_PREFIX_SLOTS","4");
}

static void dense_profile(bool q25) {
    Profile good;
    auto & m=good.model.m;
    auto & p=good.model.p;
    auto & cache=good.model.kv;
    const auto * name=q25 ? "qwen2.5-1.5b" : "qwen3-4b";
    const auto * other=q25 ? "qwen3-4b" : "qwen2.5-1.5b";
    const int cols=q25 ? 1536 : 2560, kv=q25 ? 256 : 1024, query=q25 ? 1536 : 4096;
    const int ff=q25 ? 8960 : 9728;
    ggml_tensor head{GGML_TYPE_Q6_K,{cols,151936}};
    ggml_tensor q{GGML_TYPE_Q4_K,{cols,query}}, k{GGML_TYPE_Q4_K,{cols,kv}};
    ggml_tensor v{GGML_TYPE_Q6_K,{cols,kv}}, o{GGML_TYPE_Q4_K,{query,cols}};
    ggml_tensor gate{GGML_TYPE_Q4_K,{cols,ff}}, up{GGML_TYPE_Q4_K,{cols,ff}}, down{GGML_TYPE_Q6_K,{ff,cols}};
    m.arch=q25 ? LLM_ARCH_QWEN2 : LLM_ARCH_QWEN3;
    m.type=LLAMA_FTYPE_MOSTLY_Q4_K_M;
    m.hparams.n_embd=cols;
    m.hparams.layers=q25 ? 28 : 36;
    m.hparams.heads=q25 ? 12 : 32;
    m.hparams.kv=q25 ? 2 : 8;
    m.hparams.ff=ff;
    m.output=&head;
    m.layers.resize(m.hparams.n_layer(),layer{&q,&k,&v,&o,&gate,&up,&down});
    m.files.push_back({q25 ? "/models/qwen2.5-1.5b-instruct-q4_k_m.gguf" : "C:\\models\\Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
                       reinterpret_cast<const void *>(uintptr_t(0x10000)),q25 ? 1117320736ULL : 2497281120ULL});

    // Address metadata only. No tensor data or KV pages are touched.
    CHECK(!good.accepts());
    set("LLMCPU_PREFIX_DENSE",other); CHECK(!good.accepts());
    set("LLMCPU_PREFIX_DENSE",""); CHECK(!good.accepts());
    set("LLMCPU_PREFIX_DENSE",name);
    CHECK(good.accepts());
    CHECK(!llmcpu_slots::prefix_dense(&good.model));
    CHECK(llmcpu_slots::prefix_slots(&good.model));
#define DECLINE(field,value) do { auto saved=(field); (field)=(value); CHECK(!good.accepts()); (field)=saved; } while (0)
    DECLINE(m.type,LLAMA_FTYPE_MOSTLY_Q8_0);
    DECLINE(m.arch,LLM_ARCH_GRANITE_MOE);
    DECLINE(m.hparams.n_expert,8);
    DECLINE(m.hparams.n_swa,128);
    DECLINE(m.hparams.layers,24);
    DECLINE(m.hparams.n_embd,1024);
    DECLINE(m.hparams.heads,8);
    DECLINE(m.hparams.kv,1);
    DECLINE(m.hparams.ff,1024);
    DECLINE(m.hparams.width,64);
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
    CHECK(!good.accepts());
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
    DECLINE(cache.size,1024);
    DECLINE(m.trained,2047);
    DECLINE(m.encoder,true); DECLINE(m.recurrent,true); DECLINE(m.hybrid,true);
    DECLINE(good.params_base.no_extra_bufts,false);
    DECLINE(good.params_base.load_mode,-1);
    DECLINE(good.params_base.cont_batching,false);
    DECLINE(good.params_base.n_parallel,1);
    DECLINE(good.params_base.kv_unified,true);
    DECLINE(good.params_base.cache_prompt,true);
    DECLINE(good.params_base.n_cache_reuse,32);
    DECLINE(good.params_base.n_ctx_checkpoints,1);
    DECLINE(good.params_base.slot_save_path,"saved");
    DECLINE(good.params_base.cache_ram_mib,32);
    DECLINE(good.spec,true);
    DECLINE(good.model.ordinary,false);
    DECLINE(good.slot.n_ctx,4096);
    DECLINE(cache.size,8192);
    DECLINE(cache.count,1);
    DECLINE(p.n_batch,2048);
    DECLINE(p.n_threads,1);
    DECLINE(p.n_threads_batch,2);
    for (int w : {1,2,4}) {
        p.n_threads=p.n_threads_batch=w;
        CHECK(!good.accepts());
    }
    p.n_threads=p.n_threads_batch=3;
    CHECK(good.accepts());
    for (const auto * key : {"LLMCPU_PREFIX_SLOTS","LLMCPU_KV_PAGES","LLMCPU_PREFIX_BLOCKS","LLMCPU_STOCK",
                            "LLMCPU_INDEPENDENT","LLMCPU_DEMAND","LLMCPU_MATRIX_ROWS","LLMCPU_BATCH_MIN"}) {
        std::string old=std::getenv(key);
        set(key,nullptr); CHECK(!good.accepts());
        set(key,"04"); CHECK(!good.accepts());
        set(key,old.c_str());
    }
    for (const auto * key : {"LLMCPU_SLOT_DENSE","LLMCPU_SLOT_POLICY","LLMCPU_SLOT_GAPS","LLMCPU_SLOT_OSS",
                            "LLMCPU_PREFIX_OSS","LLMCPU_PREFIX_BANKS","LLMCPU_NO_F32","LLMCPU_KV512",
                            "LLMCPU_PANEL","LLMCPU_ORDERED","LLMCPU_GROUPED_KV","LLMCPU_FA512",
                            "LLMCPU_Q4_GEMV4","LLMCPU_Q6_GEMV","LLMCPU_PACK_DIR","LLMCPU_PREFETCH"}) {
        set(key,"1"); CHECK(!good.accepts()); set(key,nullptr);
    }
    set("LLMCPU_PREFIX_PARTIAL",name); CHECK(!good.accepts()); set("LLMCPU_PREFIX_PARTIAL",nullptr);
    set("LLMCPU_VNNI","0"); CHECK(!good.accepts());
    set("LLMCPU_AVX512","0"); CHECK(good.accepts());
    set("LLMCPU_VNNI","1"); CHECK(!good.accepts());
    set("LLMCPU_AVX512","1"); CHECK(!good.accepts());
    set("LLMCPU_VNNI",nullptr); set("LLMCPU_AVX512",nullptr);
    p.n_ctx_seq=good.slot.n_ctx=cache.size=4096;
    CHECK(!good.accepts());
    p.n_ctx_seq=good.slot.n_ctx=cache.size=p.n_batch=2048;
    p.n_seq_max=cache.count=good.params_base.n_parallel=1;
    CHECK(!good.accepts());
    set("LLMCPU_PREFIX_SLOTS",nullptr);
    CHECK(good.accepts());
    CHECK(llmcpu_slots::prefix_dense(&good.model));
    CHECK(!llmcpu_slots::prefix_slots(&good.model));
    set("LLMCPU_PREFIX_PARTIAL",name); CHECK(good.accepts());
    p.n_ctx_seq=good.slot.n_ctx=cache.size=p.n_batch=4096;
    CHECK(!good.accepts());
    set("LLMCPU_PREFIX_PARTIAL",nullptr); CHECK(good.accepts());
    set("LLMCPU_PREFIX_SLOTS","4");
    set("LLMCPU_PREFIX_DENSE",nullptr);
#undef DECLINE
}

struct Slot {
    int id;
    bool busy=false, llmcpu_prefix_slots=true;
    bool is_processing() const { return busy; }
};
struct Task {
    int id_slot=0, n_tokens_shared=0, length=2030;
    bool parent=false, child=false;
    struct {
        int n_cache_reuse=0, n_cmpl=1, n_predict=16;
        struct { float temp=0; bool backend_sampling=false; } sampling;
    } params;
    bool is_parent() const { return parent; }
    bool is_child() const { return child; }
    int n_tokens() const { return length; }
};
static void ownership() {
    using llmcpu_slots::prefix_request;
    std::array<Slot,4> slots={Slot{0},Slot{1},Slot{2},Slot{3}};
    for (int i=0; i<4; ++i) {
        Task task;
        task.id_slot=i;
        CHECK(prefix_request(slots,task));
        for (int j=0; j<4; ++j) {
            auto bad=slots;
            bad[j].busy=true; CHECK(!prefix_request(bad,task));
            bad[j]=slots[j]; bad[j].llmcpu_prefix_slots=false; CHECK(!prefix_request(bad,task));
            bad[j]=slots[j]; bad[j].id=(j+1)%4; CHECK(!prefix_request(bad,task));
        }
    }
#define BAD(field,value) do { Task t; t.field=value; CHECK(!prefix_request(slots,t)); } while (false)
    BAD(id_slot,-1); BAD(id_slot,4); BAD(id_slot,5); BAD(parent,true); BAD(child,true);
    BAD(n_tokens_shared,1); BAD(params.n_cache_reuse,8); BAD(params.n_cmpl,2);
    BAD(params.sampling.temp,1); BAD(params.sampling.backend_sampling,true);
    BAD(params.n_predict,0); BAD(params.n_predict,INT32_MAX); BAD(length,0); BAD(length,2031);
#undef BAD
}

// Drive the server's decision block with independent synthetic prompt
// lengths. Physical sequence separation is checked by the model run.
static int cut(int n_past, int prior_tokens, int current_tokens, bool plain=true, int n_decision_first=-1) {
    Task task;
    task.length=current_tokens;
    struct {
        int llmcpu_prefilled;
        const Task * task;
        bool plain;
        bool llmcpu_plain() const { return plain; }
        bool llmcpu_partial=false;
        std::string llmcpu_dense="qwen3-4b";
    } slot{prior_tokens,&task,plain};
#include "reuse.inc"
    return n_past;
}
static void blocks() {
    for (int i=256;i<=1792;i+=256) {
        CHECK(cut(i-1,i+1,i+1)==i-256);
        CHECK(cut(i,i+1,i+1)==i);
        CHECK(cut(i,i,i+1)==i-256);
        CHECK(cut(i,i+1,i)==i-256);
        CHECK(cut(i+96,i+192,i+192)==i);
        CHECK(cut(i,i+1,i+1,false)==0);
        CHECK(cut(i,i+1,i+1,true,0)==0);
    }
    for (int miss=0;miss<4;++miss) {
        std::array<int,4> prior{};
        for (int id=0;id<4;++id) {
            CHECK(cut(0,prior[id],512+256*id+37)==0);
            prior[id]=512+256*id+37;
        }
        for (int id : {2,0,3,1}) {
            const int shared=id==miss ? 255 : prior[id];
            CHECK(cut(shared,prior[id],1537)==(id==miss ? 0 : 512+256*id));
            prior[id]=1537;
        }
        for (int id=3;id>=0;--id) CHECK(cut(1537,prior[id],1600)==1536);
    }
}

int main() {
    profile(false);
    profile(true);
    dense_profile(true);
    dense_profile(false);
    ownership();
    blocks();
    std::puts("PASS four prefix histories, two mapped Qwen profiles, old gates, request and block isolation");
}
