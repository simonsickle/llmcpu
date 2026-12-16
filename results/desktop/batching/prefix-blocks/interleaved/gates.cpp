// Synthetic metadata for the real private context selector and server gate.
// No GGUF, KV data or HTTP worker is required.
#include "slots.hpp"
#include "prefix_blocks.hpp"
#include <array>
#include <cstdio>
#include <string>

#define CHECK(x) do { if (!(x)) { \
    std::fprintf(stderr, "check failed at line %d: %s\n", __LINE__, #x); std::exit(1); \
} } while (false)

enum { LLM_ARCH_QWEN3, LLM_ARCH_GRANITE_MOE, LLAMA_FTYPE_MOSTLY_Q8_0, LLAMA_FTYPE_MOSTLY_Q4_K_M,
       LLAMA_LOAD_MODE_MMAP, LLAMA_CONTEXT_TYPE_DEFAULT, GGML_TYPE_F16 };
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
    int arch=LLM_ARCH_QWEN3, gpu=0, mode=LLAMA_LOAD_MODE_MMAP, type=LLAMA_FTYPE_MOSTLY_Q8_0;
    struct {
        int n=151936;
        int n_tokens() const { return n; }
    } vocab;
    struct {
        uint32_t layers=28, n_embd=1024, n_expert=0, n_swa=0, width=128;
        bool wrong_heads=false, wrong_kv=false, wrong_key=false, wrong_value=false;
        uint32_t n_layer() const { return layers; }
        uint32_t n_head(uint32_t i) const { return (wrong_heads && i+1==layers) ? 8 : 16; }
        uint32_t n_head_kv(uint32_t i) const { return (wrong_kv && i==0) ? 4 : 8; }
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
namespace llmcpu_slots {
#include "selector.inc"
}

struct Profile {
    llama_context model;
    struct {
        int n_parallel=4, load_mode=LLAMA_LOAD_MODE_MMAP, n_gpu_layers=0, n_cache_reuse=0,
            n_ctx_checkpoints=0, cache_ram_mib=0;
        bool cont_batching=true, no_extra_bufts=true, kv_unified=false, ctx_shift=false, cache_prompt=false;
        std::string slot_save_path;
    } params_base;
    struct { int n_ctx=2048; } slot;
    bool mctx=false, spec=false, ctx_dft=false;
    bool accepts() const {
        const auto * ctx_tgt=&model;
        constexpr bool layer_reads=false;
#include "server.inc"
            return true;
        }
        return false;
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
    good.model.p.n_seq_max=1;
    good.model.p.n_batch=2048;
    CHECK(!good.accepts());
    set("LLMCPU_PREFIX_SLOTS",nullptr);
    CHECK(good.accepts());
    set("LLMCPU_PREFIX_SLOTS","4");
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

int main() {
    profile(false);
    profile(true);
    ownership();
    std::puts("PASS four prefix slots, Qwen3 and Granite, context and server gates, request isolation");
}
