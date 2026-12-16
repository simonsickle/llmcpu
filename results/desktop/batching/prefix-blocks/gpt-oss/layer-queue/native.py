"""Extract the real slot selector and metadata branch for a model-free test."""
from argparse import ArgumentParser
from pathlib import Path


def between(source, first, last):
    if source.count(first) != 1:
        raise ValueError(first)
    tail = source.split(first, 1)[1]
    if last not in tail:
        raise ValueError(last)
    return tail.split(last, 1)[0]


def render(base):
    source = (base / "src/desktop/prefix_blocks.cmake").read_text()
    fields = between(source, '[=[struct server_slot {\n', '    bool llmcpu_plain() const {')
    policy = between(source, 'slot.n_ctx   = n_ctx_slot();" [=[\n', '\n]=])')
    status = between(source, 'task ? task : task_prev;" [=[\n', '        const auto & ptask =')
    return FIXTURE.replace("@FIELDS@", fields).replace("@POLICY@", policy).replace("@STATUS@", status)


FIXTURE = r'''// Model-free test of the CMake slot admission policy and /slots fields.
// The nested model and cache checks return a synthetic eligibility signal.
// Server integration must still verify the actual model, contexts and dispatch.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <variant>
#include <slots.hpp>
#include <prefix_blocks.hpp>

enum { LLAMA_LOAD_MODE_MMAP = 1 };
struct model {
    const char * arch = "gpt-oss";
    int swa = 128, layers = 24, vocab = 201088, width = 2880, trained = 131072;
    bool encoder = false, hybrid = false, recurrent = false;
};
struct llama_context {
    model m;
    int workers = 3, prompt = 3;
    uint32_t sequences = 1, ubatch = 256, batch = 2048, ctx = 2048;
    bool memory = true, oss = true, dense = false;
};
inline int llama_n_threads(llama_context * c) { return c->workers; }
inline int llama_n_threads_batch(llama_context * c) { return c->prompt; }
inline uint32_t llama_n_seq_max(llama_context * c) { return c->sequences; }
inline uint32_t llama_n_ubatch(llama_context * c) { return c->ubatch; }
inline uint32_t llama_n_batch(llama_context * c) { return c->batch; }
inline uint32_t llama_n_ctx_seq(llama_context * c) { return c->ctx; }
inline bool llama_get_memory(llama_context * c) { return c->memory; }
inline const model * llama_get_model(llama_context * c) { return &c->m; }
inline const model * llama_model_get_vocab(const model * m) { return m; }
inline int llama_vocab_n_tokens(const model * m) { return m->vocab; }
inline int llama_model_n_layer(const model * m) { return m->layers; }
inline int llama_model_n_embd(const model * m) { return m->width; }
inline int llama_model_n_ctx_train(const model * m) { return m->trained; }
inline int llama_model_n_swa(const model * m) { return m->swa; }
inline bool llama_model_has_encoder(const model * m) { return m->encoder; }
inline bool llama_model_is_hybrid(const model * m) { return m->hybrid; }
inline bool llama_model_is_recurrent(const model * m) { return m->recurrent; }
inline int llama_model_meta_val_str(const model * m, const char * key, char * out, size_t n) {
    if (std::strcmp(key,"general.architecture")) std::abort();
    return std::snprintf(out,n,"%s",m->arch);
}
namespace llmcpu_slots {
bool prefix_oss(const llama_context * c) { return c->oss; }
bool partial_qwen(const llama_context *) { return false; }
bool prefix_dense(const llama_context * c) { return c->dense; }
}

using reply = std::map<std::string,std::variant<int,std::string>>;
struct server_slot {
    int n_ctx = 0;
@FIELDS@
    reply metadata() const {
        reply res;
@STATUS@
        return res;
    }
};
struct config {
    std::string slot_save_path;
    int n_parallel = 1, n_gpu_layers = 0, load_mode = LLAMA_LOAD_MODE_MMAP;
    bool kv_unified = false, ctx_shift = false, cache_prompt = false, n_cache_reuse = false;
    bool n_ctx_checkpoints = false, cache_ram_mib = false, no_extra_bufts = true, swa_full = false;
};

#ifdef WITHOUT_LINUX_GATE
// Use Linux libc for the synthetic metadata. Compile the other selector branch.
#undef __linux__
#endif
struct runtime {
    config params_base;
    bool mctx = false, spec = false, ctx_dft = false;
    int size = 2048;
    int n_ctx_slot() const { return size; }

    reply start(llama_context * ctx_tgt) const {
        server_slot slot;
@POLICY@
        return slot.metadata();
    }
};

int main() {
    runtime host;
    auto & p = host.params_base;
    llama_context context;
    auto & c = context;
    int tests = 0;
    const reply off{};
    const reply block{{"llmcpu_prefix_block",256}};
    auto plain = block;
    plain["llmcpu_prefix_oss"] = "gpt-oss-20b";
    auto dense = block;
    dense["llmcpu_prefix_dense"] = "qwen3-4b";
#ifdef __linux__
    auto on = plain;
    on["llmcpu_prefix_reads"] = "layer";
    const char * platform = "Linux";
#else
    const auto & on = off;
    const char * platform = "disabled";
#endif
    const auto check = [&](const reply & actual,const reply & target,int line) {
        if (actual!=target) {
            std::fprintf(stderr,"slot selector mismatch at %d\n",line);
            std::exit(1);
        }
        ++tests;
    };
#define EXPECT(target) check(host.start(&c),target,__LINE__)
#define DENY(field,value) do { auto old=(field); (field)=value; EXPECT(off); (field)=old; } while (0)
    const auto put = [](const char * key,const char * value) {
        if (value ? setenv(key,value,1) : unsetenv(key)) std::abort();
    };
    const char * profile[][2] = {
        {"LLMCPU_PREFIX_BLOCKS","1"}, {"LLMCPU_STOCK","0"}, {"LLMCPU_DEMAND","1"},
        {"LLMCPU_PREFIX_OSS","gpt-oss-20b"}, {"LLMCPU_PREFETCH","gguf"},
        {"LLMCPU_RAW_DEMAND","1"}, {"LLMCPU_RAW_META","0"}, {"LLMCPU_RAW_NEXT","0"}
    };
    if (clearenv()) return 1;
    for (const auto & pair : profile) put(pair[0],pair[1]);
    EXPECT(on);
    check(host.start(nullptr),off,__LINE__);
    for (const auto & pair : profile) {
        put(pair[0],nullptr);
        EXPECT(!std::strcmp(pair[0],"LLMCPU_PREFETCH") ? plain : off);
        for (const char * bad : {"","wrong","issue","gguf ","00","01"}) {
            put(pair[0],bad);
            EXPECT(off);
        }
        put(pair[0],pair[1]);
    }
    for (const char * key : {"LLMCPU_PREFIX_DENSE","LLMCPU_PREFIX_PARTIAL","LLMCPU_PACK_CREATE",
                             "LLMCPU_PACK_DIR","LLMCPU_PACK_SOURCE"}) {
        put(key,"");
        EXPECT(off);
        put(key,"1");
        EXPECT(off);
        put(key,nullptr);
    }
    for (int workers : {0,1,2,4,16}) {
        DENY(c.workers,workers);
        DENY(c.prompt,workers);
        c.workers=c.prompt=workers;
        EXPECT(off);
        c.workers=c.prompt=3;
    }
    DENY(host.size,4096);
    DENY(host.mctx,true);
    DENY(host.spec,true);
    DENY(host.ctx_dft,true);
    DENY(p.slot_save_path,"stashed");
    DENY(p.n_parallel,2);
    DENY(p.n_gpu_layers,1);
    DENY(p.kv_unified,true);
    DENY(p.ctx_shift,true);
    DENY(p.cache_prompt,true);
    DENY(p.n_cache_reuse,true);
    DENY(p.n_ctx_checkpoints,true);
    DENY(p.cache_ram_mib,true);
    DENY(p.no_extra_bufts,false);
    DENY(p.load_mode,0);
    DENY(p.swa_full,true);
    DENY(c.sequences,2);
    DENY(c.ubatch,512);
    DENY(c.batch,512);
    DENY(c.oss,false);
    DENY(c.memory,false);
    DENY(c.m.arch,"qwen3");
    DENY(c.m.swa,0);
    DENY(c.m.encoder,true);
    DENY(c.m.hybrid,true);
    DENY(c.m.recurrent,true);
    EXPECT(on);

    // The original unhinted GPT-OSS path can still use its other worker counts.
    put("LLMCPU_PREFETCH",nullptr);
    for (int workers : {1,2,3,4,16}) {
        c.workers=c.prompt=workers;
        EXPECT(plain);
    }
    c.workers=c.prompt=3;
    c.oss=false;
    put("LLMCPU_PREFIX_OSS",nullptr);
    for (const char * arch : {"granitemoe","qwen3"}) {
        c.m = !std::strcmp(arch,"granitemoe") ? model{arch,0,24,49155,1024,4096}
                                               : model{arch,0,28,151936,1024,40960};
        EXPECT(block);
        put("LLMCPU_PREFETCH","gguf");
        EXPECT(off);
        put("LLMCPU_PREFETCH",nullptr);
    }
    c.dense=true;
    c.m=model{"qwen3",0,36,151936,2560,40960};
    put("LLMCPU_PREFIX_DENSE","qwen3-4b");
    EXPECT(dense);
    put("LLMCPU_PREFETCH","gguf");
    EXPECT(off);
    put("LLMCPU_PREFIX_OSS","gpt-oss-20b");
    EXPECT(off);
    std::printf("PASS %s prefix reader selector %d cases\n",platform,tests);
}
'''


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    generated = render(args.source)
    with args.output.open("xb") as output:
        output.write(generated.encode())
