// Private GNU ld experiment on the unmodified Linux llama-server objects.
#include "llama.h"
#include "rows.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <mutex>

namespace {
bool flag(const char *key,const char *value) {
    const char *s=std::getenv(key);
    return s && !std::strcmp(s,value);
}
void require(bool ok,const char *why) {
    if (!ok) {
        std::fprintf(stderr,"llmcpu mxexact failed %s\n",why);
        std::exit(2);
    }
}
struct Settings {
    int width=0;
    bool tracing=false;
    bool active=false;

    Settings() {
        if (!std::getenv("LLMCPU_MX_EXACT_WIDTH")) return;
        active=true;
        tracing=flag("LLMCPU_TEST_SLOT_LOGITS","1");
        for (int w:{0,64,160,320,480,960}) {
            char text[12]{};
            std::snprintf(text,sizeof text,"%d",w);
            if (flag("LLMCPU_MX_EXACT_WIDTH",text)) { width=w; break; }
        }
        require(width || flag("LLMCPU_MX_EXACT_WIDTH","0"),"width");
        require(flag("LLMCPU_STOCK","0") && flag("LLMCPU_DEMAND","1") &&
                flag("LLMCPU_TRACE","1") && flag("LLMCPU_TEST_IDS","1") &&
                flag("LLMCPU_STABLE","15") && flag("LLMCPU_AVX512","1") &&
                (!width || flag("LLMCPU_SUFFIX","suffix")) &&
                !std::getenv("LLMCPU_MX_STRIP") && !std::getenv("LLMCPU_PREFETCH") &&
                !std::getenv("LLMCPU_PACK_DIR") && !std::getenv("LLMCPU_SLOT_POLICY") &&
                !std::getenv("LLMCPU_PREFIX_BLOCKS") && !std::getenv("LLMCPU_GRAMMAR_ROWS"),"configuration");
        std::fprintf(stderr,"llmcpu mxexact configured %d proof %d\n",width,int(tracing));
    }
};
const Settings & settings() {
    static const Settings cfg;
    return cfg;
}

// One graph, 24 layers, three projections, three workers. A prompt or
// startup probe requests the final token only. Its last layer receives
// one input after the gather, even when the preceding 23 layers saw more.
// Ordered pairs request both outputs and keep both inputs throughout.
// No mutexes, accounting or input tracing in the timed path.
void record(int64_t n,const llmcpu_verify_range &v,int before,int after) {
    struct Key { int n, start, tokens, flags, before, after; };
    static std::mutex mu;
    static int calls=0;
    static Key expected{};
    const std::lock_guard<std::mutex> hold(mu);
    const Key key{int(n),v.start,v.tokens,v.flags,before,after};
    if (!calls) expected=key;
    const bool crop=expected.n>1 && !expected.tokens && calls>=207;
    require(n>0 && n<=2048 && before==(n>=32 ? 128 : 0) &&
            (crop ? 1 : expected.n)==key.n && expected.start==key.start && expected.tokens==key.tokens &&
            expected.flags==key.flags && (crop ? 0 : expected.before)==key.before &&
            (crop ? 0 : expected.after)==key.after,
            "inconsistent graph selection");
    if (++calls==216) {
        std::fprintf(stderr,"llmcpu mxexact graph %d %d %d %d %d %d %d %d\n",
                     expected.n,expected.start,expected.tokens,expected.flags,
                     expected.before,expected.after,crop ? 207 : 216,crop ? 9 : 0);
        calls=0;
    }
}
} // namespace

extern "C" {
int __real_llmcpu_mx_strip(int64_t tokens);
int __wrap_llmcpu_mx_strip(int64_t tokens) {
    const int before=__real_llmcpu_mx_strip(tokens);
    const auto &cfg=settings();
    if (!cfg.active || (tokens!=2 && !cfg.tracing)) return before;
    const auto v=llmcpu_get_verify();
    const bool eligible=tokens==2 && v.start>0 && v.tokens==2 && v.flags==15 &&
                        !v.kv_splits && !v.selection && !v.records && before==0;
    const int after=eligible ? cfg.width : before;
    if (cfg.tracing) record(tokens,v,before,after);
    return after;
}

int32_t __real_llama_batch_ext_add_token(llama_batch_ext *,llama_seq_id,llama_token);
int32_t __wrap_llama_batch_ext_add_token(llama_batch_ext *batch,llama_seq_id seq,llama_token id) {
    const auto index=__real_llama_batch_ext_add_token(batch,seq,id);
    if (settings().tracing) {
        require(seq==0 && index>=0 && index<2048 && id>=0 && id<201088,"rendered input");
        std::fprintf(stderr,"llmcpu mxexact input %d %d\n",int(index),int(id));
    }
    return index;
}
}
