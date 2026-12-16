#include "slots.hpp"
#include "llama-batch.h"
#include "llama-kv-cache.h"
namespace llmcpu_slots {
static bool plain_kv(const llama_context * ctx) {
    const auto & p=ctx->get_cparams();
    const auto * kv=dynamic_cast<const llama_kv_cache *>(ctx->get_memory());
    return p.flash_attn && kv && kv->type_k()==GGML_TYPE_F16 && kv->type_v()==GGML_TYPE_F16 &&
           kv->get_n_stream()==p.n_seq_max && kv->get_size()==p.n_ctx_seq &&
           !option("LLMCPU_GROUPED_KV","1");
}

// Only the requested Q4_K_M model can opt in. Check the actual projections
// once at slot creation. A file type alone does not describe every matrix.
static bool dense_qwen(const llama_context * ctx, const char * selector="LLMCPU_SLOT_DENSE") {
    const auto & m=ctx->get_model();
    const auto & h=m.hparams;
    const bool q25=m.arch==LLM_ARCH_QWEN2 && option(selector,"qwen2.5-1.5b") &&
                   h.n_layer()==28 && h.n_embd==1536;
    const bool q3=m.arch==LLM_ARCH_QWEN3 && option(selector,"qwen3-4b") &&
                  h.n_layer()==36 && h.n_embd==2560;
    if (!(q25 || q3) || h.n_expert || m.ftype()!=LLAMA_FTYPE_MOSTLY_Q4_K_M ||
        m.layers.size()!=h.n_layer() || m.vocab.n_tokens()!=151936 || m.output_b ||
        !m.output || m.output->type!=GGML_TYPE_Q6_K) return false;
    const auto & p=ctx->get_cparams();
    if (!plain_kv(ctx)) return false;
    for (uint32_t i=0; i<h.n_layer(); ++i) {
        const auto & l=m.layers[i];
        if (h.n_head(i)!=(q25 ? 12u : 32u) || h.n_head_kv(i)!=(q25 ? 2u : 8u) ||
            h.n_embd_head_k(i)!=128 || h.n_embd_head_v(i)!=128 ||
            h.n_ff(i)!=(q25 ? 8960u : 9728u) || l.wqkv) return false;
        // Keep four output rows per worker even at the narrower K/V heads.
        for (const auto * w : {l.wq,l.wk,l.wv,l.wo,l.ffn_gate,l.ffn_up,l.ffn_down})
            if (!w || (w->type!=GGML_TYPE_Q4_K && w->type!=GGML_TYPE_Q6_K) ||
                w->ne[1]<4LL*p.n_threads) return false;
    }
    return true;
}

// Only the two pinned single-file Q4_K_M layouts may request dense prefix reuse.
// Check the actual mapping and attention context once during slot creation.
static bool dense_prefix_layout(const llama_context * ctx, bool four) {
    if (!ctx || !option("LLMCPU_INDEPENDENT","kv") ||
        std::getenv("LLMCPU_PREFIX_OSS") || std::getenv("LLMCPU_PREFIX_BANKS") ||
        std::getenv("LLMCPU_SLOT_OSS")) return false;
    const auto & m=ctx->get_model();
    const auto & p=ctx->get_cparams();
    if (m.hparams.n_swa || m.n_gpu_layers() || m.load_mode()!=LLAMA_LOAD_MODE_MMAP ||
        p.ctx_type!=LLAMA_CONTEXT_TYPE_DEFAULT || p.training || p.embeddings || p.embeddings_nextn ||
        !p.causal_attn || p.kv_unified || p.kv_quantized || p.moe_random_routing ||
        p.n_seq_max!=(four ? 4u : 1u) || (p.n_ctx_seq!=2048 && p.n_ctx_seq!=4096) ||
        p.n_ubatch!=256 || p.n_batch!=(four ? 8192u : p.n_ctx_seq) ||
        p.n_outputs_max_per_seq!=1 || !worker_layout(p.n_threads,p.n_threads_batch,false,false) ||
        std::getenv("LLMCPU_SLOT_DENSE") || std::getenv("LLMCPU_SLOT_POLICY") ||
        !dense_qwen(ctx,"LLMCPU_PREFIX_DENSE")) return false;

    // Four independent histories use the ordinary three-worker CPU
    // layout. Their complete blocks stay in the original KV streams.
    if (four) {
        if (p.n_ctx_seq!=2048 || p.n_threads!=3 || p.n_threads_batch!=3 ||
            std::getenv("LLMCPU_PREFIX_PARTIAL") || std::getenv("LLMCPU_ORDERED") ||
            std::getenv("LLMCPU_PANEL") || std::getenv("LLMCPU_Q4_GEMV4") ||
            std::getenv("LLMCPU_Q6_GEMV")) return false;
        if ((std::getenv("LLMCPU_AVX512") || std::getenv("LLMCPU_VNNI")) &&
            !(option("LLMCPU_AVX512","0") && option("LLMCPU_VNNI","0"))) return false;
    }

    // The longer queue keeps complete 256-token blocks and equal pools
    // of three workers. The partial-block experiment stays at 2048.
    if (p.n_ctx_seq==4096 && (p.n_threads!=3 || std::getenv("LLMCPU_PREFIX_PARTIAL"))) return false;

    // The partial path is a narrower opt-in within the validated dense
    // layout. Both selectors must identify the same mapped model.
    if (const auto * partial=std::getenv("LLMCPU_PREFIX_PARTIAL")) {
        if (!option("LLMCPU_PREFIX_DENSE",partial) || p.n_threads!=3 || p.n_threads_batch!=3 ||
            !option("LLMCPU_MATRIX_ROWS","0") || !option("LLMCPU_BATCH_MIN","2") ||
            std::getenv("LLMCPU_ORDERED") || std::getenv("LLMCPU_PANEL") ||
            std::getenv("LLMCPU_GROUPED_KV") || std::getenv("LLMCPU_FA512") ||
            std::getenv("LLMCPU_KV512")) return false;
        if ((std::getenv("LLMCPU_AVX512") || std::getenv("LLMCPU_VNNI")) &&
            !(option("LLMCPU_AVX512","0") && option("LLMCPU_VNNI","0"))) return false;
    }

    const auto files=m.get_mappings();
    const bool q25=m.arch==LLM_ARCH_QWEN2;
    if (files.size()!=1 || !files[0].addr || files[0].size!=(q25 ? 1117320736ULL : 2497281120ULL))
        return false;
    const auto & path=files[0].path;
    const auto slash=path.find_last_of("/\\");
    const auto * name=q25 ? "qwen2.5-1.5b-instruct-q4_k_m.gguf" : "Qwen3-4B-Instruct-2507-Q4_K_M.gguf";
    if (path.compare(slash==std::string::npos ? 0 : slash+1,std::string::npos,name)) return false;

    // Require ordinary contiguous matrices backed by the original file, including the head.
    const auto mapped=[&](const ggml_tensor * t, int64_t cols, int64_t rows) {
        if (!t || !t->data || t->ne[0]!=cols || t->ne[1]!=rows ||
            !ggml_is_matrix(t) || !ggml_is_contiguous(t)) return false;
        const uintptr_t start=reinterpret_cast<uintptr_t>(files[0].addr);
        const uintptr_t addr=reinterpret_cast<uintptr_t>(t->data);
        return addr>=start && addr-start<files[0].size && ggml_nbytes(t)<=files[0].size-(addr-start);
    };
    const int cols=q25 ? 1536 : 2560, query=q25 ? 1536 : 4096, kv=q25 ? 256 : 1024;
    const int ff=q25 ? 8960 : 9728;
    if (!mapped(m.output,cols,151936)) return false;
    for (const auto & l : m.layers) {
        if (!mapped(l.wq,cols,query) || !mapped(l.wk,cols,kv) || !mapped(l.wv,cols,kv) ||
            !mapped(l.wo,query,cols) || !mapped(l.ffn_gate,cols,ff) ||
            !mapped(l.ffn_up,cols,ff) || !mapped(l.ffn_down,ff,cols)) return false;
    }
    return true;
}

bool prefix_dense(const llama_context * ctx) {
    return !std::getenv("LLMCPU_PREFIX_SLOTS") && dense_prefix_layout(ctx,false);
}

// Only the tested Qwen3 0.6B model and single-slot attention layout.
// The proof runner also verifies the executable and GGUF SHA-256.
bool partial_qwen(const llama_context * ctx) {
    if (!ctx || !option("LLMCPU_PREFIX_PARTIAL","qwen3-0.6b") ||
        !option("LLMCPU_INDEPENDENT","kv") ||
        std::getenv("LLMCPU_PREFIX_OSS") || std::getenv("LLMCPU_PREFIX_BANKS") ||
        std::getenv("LLMCPU_PREFIX_DENSE") || std::getenv("LLMCPU_SLOT_POLICY") ||
        std::getenv("LLMCPU_SLOT_DENSE") || std::getenv("LLMCPU_GROUPED_KV") ||
        std::getenv("LLMCPU_ORDERED") || std::getenv("LLMCPU_Q8_REUSE") ||
        std::getenv("LLMCPU_NO_Q8_TILE16") || std::getenv("LLMCPU_PANEL") ||
        !option("LLMCPU_MATRIX_ROWS","0") || !option("LLMCPU_BATCH_MIN","2")) return false;
    const auto & m=ctx->get_model();
    const auto & h=m.hparams;
    const auto & p=ctx->get_cparams();
    const auto * kv=dynamic_cast<const llama_kv_cache *>(ctx->get_memory());
    if (m.arch!=LLM_ARCH_QWEN3 || h.n_layer()!=28 || m.layers.size()!=28 ||
        h.n_embd!=1024 || h.n_expert || h.n_swa || m.vocab.n_tokens()!=151936 ||
        m.ftype()!=LLAMA_FTYPE_MOSTLY_Q8_0 || m.output_b || m.n_gpu_layers() ||
        m.load_mode()!=LLAMA_LOAD_MODE_MMAP || p.ctx_type!=LLAMA_CONTEXT_TYPE_DEFAULT ||
        p.training || p.embeddings || p.embeddings_nextn || !p.flash_attn || !p.causal_attn ||
        p.moe_random_routing || p.kv_unified || p.kv_quantized || p.n_seq_max!=1 ||
        p.n_ctx_seq!=2048 || p.n_ubatch!=256 || p.n_batch!=2048 || p.n_outputs_max_per_seq!=1 ||
        p.n_threads!=3 || p.n_threads_batch!=3 || !kv || kv->get_n_stream()!=1 ||
        kv->get_size()!=2048 || kv->type_k()!=GGML_TYPE_F16 || kv->type_v()!=GGML_TYPE_F16)
        return false;
    const auto files=m.get_mappings();
    if (files.size()!=1 || !files[0].addr || files[0].size!=639446688ULL) return false;
    const auto & path=files[0].path;
    const auto slash=path.find_last_of("/\\");
    if (path.compare(slash==std::string::npos ? 0 : slash+1,std::string::npos,
                     "Qwen3-0.6B-Q8_0.gguf")) return false;
    const auto mapped=[&](const ggml_tensor * t, int cols, int rows) {
        if (!t || !t->data || t->type!=GGML_TYPE_Q8_0 || t->ne[0]!=cols || t->ne[1]!=rows ||
            !ggml_is_matrix(t) || !ggml_is_contiguous(t)) return false;
        const uintptr_t start=reinterpret_cast<uintptr_t>(files[0].addr);
        const uintptr_t addr=reinterpret_cast<uintptr_t>(t->data);
        return addr>=start && addr-start<files[0].size && ggml_nbytes(t)<=files[0].size-(addr-start);
    };
    if (!mapped(m.output,1024,151936) || !mapped(m.tok_embd,1024,151936)) return false;
    for (uint32_t i=0; i<28; ++i) {
        const auto & l=m.layers[i];
        if (h.n_head(i)!=16 || h.n_head_kv(i)!=8 || h.n_embd_head_k(i)!=128 ||
            h.n_embd_head_v(i)!=128 || h.n_ff(i)!=3072 || l.wqkv ||
            !mapped(l.wq,1024,2048) || !mapped(l.wk,1024,1024) || !mapped(l.wv,1024,1024) ||
            !mapped(l.wo,2048,1024) || !mapped(l.ffn_gate,1024,3072) ||
            !mapped(l.ffn_up,1024,3072) || !mapped(l.ffn_down,3072,1024)) return false;
    }
    return true;
}

// Each document has its own unquantized K/V stream. Never offer this
// profile to the concurrent decode scheduler or the partial-prefix paths.
bool prefix_slots(const llama_context * ctx) {
#if defined(__linux__) && defined(__x86_64__)
    if (!ctx || !option("LLMCPU_PREFIX_SLOTS","4") || !option("LLMCPU_KV_PAGES","1") ||
        !option("LLMCPU_INDEPENDENT","kv") || !option("LLMCPU_BATCH_MIN","2") ||
        !option("LLMCPU_MATRIX_ROWS","0") || std::getenv("LLMCPU_PREFIX_PARTIAL") ||
        std::getenv("LLMCPU_PREFIX_OSS") || std::getenv("LLMCPU_PREFIX_BANKS") ||
        std::getenv("LLMCPU_PREFETCH") ||
        std::getenv("LLMCPU_SLOT_POLICY") || std::getenv("LLMCPU_SLOT_DENSE") ||
        std::getenv("LLMCPU_SLOT_GAPS") || std::getenv("LLMCPU_SLOT_OSS") ||
        std::getenv("LLMCPU_KV512") || std::getenv("LLMCPU_FA512") ||
        std::getenv("LLMCPU_GROUPED_KV") || std::getenv("LLMCPU_NO_F32")) return false;
    if (std::getenv("LLMCPU_PREFIX_DENSE")) return dense_prefix_layout(ctx,true);
    const auto & m=ctx->get_model();
    const auto & p=ctx->get_cparams();
    const auto & h=m.hparams;
    const bool qwen=m.arch==LLM_ARCH_QWEN3 && h.n_layer()==28 && !h.n_expert &&
                    m.ftype()==LLAMA_FTYPE_MOSTLY_Q8_0 && m.vocab.n_tokens()==151936;
    const bool granite=m.arch==LLM_ARCH_GRANITE_MOE && h.n_layer()==24 && h.n_expert==32 &&
                       m.ftype()==LLAMA_FTYPE_MOSTLY_Q4_K_M && m.vocab.n_tokens()==49155;
    if (!(qwen || granite) || h.n_embd!=1024 || h.n_swa || m.n_gpu_layers() ||
        m.load_mode()!=LLAMA_LOAD_MODE_MMAP || p.ctx_type!=LLAMA_CONTEXT_TYPE_DEFAULT ||
        p.training || p.embeddings || p.embeddings_nextn || !p.causal_attn ||
        p.kv_unified || p.kv_quantized || p.moe_random_routing || p.n_seq_max!=4 ||
        p.n_ctx_seq!=2048 || p.n_ubatch!=256 || p.n_batch!=8192 ||
        p.n_outputs_max_per_seq!=1 || p.n_threads!=3 || p.n_threads_batch!=3 ||
        !plain_kv(ctx)) return false;
    const uint32_t width=granite ? 64u : 128u;
    for (uint32_t i=0; i<h.n_layer(); ++i) {
        if (h.n_head(i)!=16 || h.n_head_kv(i)!=8 ||
            h.n_embd_head_k(i)!=width || h.n_embd_head_v(i)!=width) return false;
    }
    return true;
#else
    (void)ctx;
    return false;
#endif
}

policy supported(const llama_context * ctx) {
    const policy requested=option("LLMCPU_SLOT_POLICY","exact") ? exact :
                           option("LLMCPU_SLOT_POLICY","pool8") ? pool8 :
                           option("LLMCPU_SLOT_POLICY","serial") ? serial : native;
    if (requested==native) return native;
    const auto & p=ctx->get_cparams();
    const auto & m=ctx->get_model();
    if (m.n_gpu_layers() || p.ctx_type!=LLAMA_CONTEXT_TYPE_DEFAULT || p.training ||
        p.embeddings || p.embeddings_nextn || !p.causal_attn || p.kv_unified || p.kv_quantized ||
        !pool_layout(requested,p.n_seq_max,p.n_ctx_seq) ||
        p.n_outputs_max_per_seq!=1 || p.n_ubatch!=p.n_ctx_seq || p.n_batch<p.n_seq_max*p.n_ctx_seq ||
        p.moe_random_routing) return native;
    const bool qwen=m.arch==LLM_ARCH_QWEN3 && m.hparams.n_layer()==28 && m.hparams.n_embd==1024 &&
                    m.hparams.n_expert==0 && m.ftype()==LLAMA_FTYPE_MOSTLY_Q8_0;
    const bool granite=m.arch==LLM_ARCH_GRANITE_MOE && m.hparams.n_layer()==24 &&
                       m.hparams.n_embd==1024 && m.hparams.n_expert==32 &&
                       m.ftype()==LLAMA_FTYPE_MOSTLY_Q4_K_M;
    if (requested==pool8 && (p.n_batch!=2048 || std::getenv("LLMCPU_DEMAND") ||
            std::getenv("LLMCPU_PREFETCH") || std::getenv("LLMCPU_PACK_DIR") ||
            std::getenv("LLMCPU_PREFIX_BLOCKS") || std::getenv("LLMCPU_SLOT_OSS"))) return native;
    if (requested==pool8) {
        if (allow_gaps() && (p.n_threads!=3 || p.n_threads_batch!=3)) return native;
        // The eight-slot path is independent of any dense-model opt-in. Check the
        // memory object and each layer before advertising it to the client.
        if (!(qwen || granite) || std::getenv("LLMCPU_SLOT_DENSE") || !plain_kv(ctx) ||
            llama_model_n_swa(&m) || m.vocab.n_tokens()!=(granite ? 49155 : 151936)) return native;
        const auto & h=m.hparams;
        const uint32_t width=granite ? 64u : 128u;
        for (uint32_t i=0; i<h.n_layer(); ++i) {
            if (h.n_head(i)!=16 || h.n_head_kv(i)!=8 ||
                h.n_embd_head_k(i)!=width || h.n_embd_head_v(i)!=width) return native;
        }
    } else if (!(qwen || granite || dense_qwen(ctx))) return native;
    if (!worker_layout(p.n_threads,p.n_threads_batch,granite,
            std::getenv("LLMCPU_NO_F32")!=nullptr)) return native;
    return requested;
}

// The server owns eligibility. Bind the explicitly-rendered window only
// while llama_process is executing, including if unwinding after failure.
struct active_rows {
    const llama_context * owner=nullptr;
    int count=0;
    const llama_kv_cache * cache=nullptr;
    gap_plan plan;
};
static thread_local active_rows active;
const gap_plan * cache_plan(const void * cache) {
    return active.cache && active.cache==cache && active.plan.sparse() ? &active.plan : nullptr;
}
bool sparse_cache(const void * cache) {
    return cache_plan(cache)!=nullptr;
}
static thread_local graph_binding bound;
const gap_plan * gap_rows(const void * data) {
    return bound.lookup(data);
}
struct execution_scope {
    graph_binding previous=bound;
    execution_scope(const llama_context * owner,const llama_ubatch & u) {
        bound={};
        if (active.owner==owner && active.cache && active.plan.sparse()) {
            GGML_ASSERT(u.data && active.plan.matches(u.seq_id_unq,u.n_seqs_unq));
            bound={u.data.get(),&active.plan};
        }
    }
    ~execution_scope() { bound=previous; }
    execution_scope(const execution_scope &)=delete;
    execution_scope & operator=(const execution_scope &)=delete;
};
int32_t process(llama_context * ctx, llama_batch_ext * batch, int count) {
    struct restore {
        active_rows previous;
        ~restore() { active=previous; }
    } guard{active};
    active={ctx,count,nullptr,{}};
    if (allow_gaps() && ctx && batch && ctx->get_cparams().n_seq_max==8) {
        if (count<2 || count>8 || batch->tokens.size()!=size_t(count) ||
            supported(ctx)!=pool8) return -1;
        for (const auto & t : batch->tokens) {
            if (t.has_embd || t.has_state || !t.output || t.span || t.attn_scope ||
                    t.pos[0]<=0 || t.pos[0]>=256 || t.seq_ids.size()!=1 ||
                    !active.plan.push(*t.seq_ids.begin())) return -1;
        }
        if (active.plan.sparse()) {
            active.cache=dynamic_cast<const llama_kv_cache *>(ctx->get_memory());
            if (!active.cache) return -1;
        }
    }
    return llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch);
}
} // namespace llmcpu_slots
