// Included beside common_sampler_sample in the private b13171 build.
// Preserve the original sampler for other clients, draft models, random
// sampling, grammars, penalties, ambiguous results and probability requests.
#include "structured.hpp"
#include "legal.hpp"
#include <exception>
#include "recent.hpp"
#include <atomic>
#include <cstdlib>
#include <cstdio>
extern "C" int llmcpu_unique_max(int, const float *);

static bool llmcpu_plain_greedy(const common_sampler * s, bool grammar = false) {
    const auto & p = s->params;
    static const auto defaults = common_params_sampling().samplers;
    if ((!grammar && (s->grmr || s->rbudget)) || p.backend_sampling || p.n_probs || p.mirostat ||
        p.temp != 0 || p.dynatemp_range != 0 || p.penalty_repeat != 1 ||
        p.penalty_freq != 0 || p.penalty_present != 0 || p.dry_multiplier != 0 ||
        p.typ_p != 1 || p.top_n_sigma >= 0 || p.xtc_probability != 0 ||
        p.samplers != defaults) return false;
    return true;
}

static bool llmcpu_watch_rows() {
    static const bool enabled = [] {
        const auto * value = std::getenv("LLMCPU_GRAMMAR_ROWS");
        return value && (!std::strcmp(value,"1") || !std::strcmp(value,"check"));
    }();
    return enabled;
}

static bool llmcpu_grammar_active(const common_sampler * s) {
    bool active = s->grmr && llmcpu_plain_greedy(s,true) && s->params.logit_bias.empty();
    if (active && s->rbudget) {
        const auto state = common_reasoning_budget_get_state(s->rbudget);
        active = state == REASONING_BUDGET_IDLE || state == REASONING_BUDGET_DONE;
    }
    return active;
}

// Probe the same parser as the ordinary sampler without accepting any
// token. At temperature zero a unique allowed maximum wins both the
// grammar-first and rejection paths. Keep all other sampler settings
// on their existing path, including a reasoning budget forcing tokens.
static llama_token llmcpu_scan_grammar(common_sampler * s, llama_context * ctx, int idx, bool check) {
    if (!llmcpu_grammar_active(s) || !llmcpu_grammar_state(s->grmr) ||
        llama_get_sampled_token_ith(ctx,idx)!=LLAMA_TOKEN_NULL ||
        llama_get_sampled_logits_ith(ctx,idx) || llama_get_sampled_probs_ith(ctx,idx))
        return LLAMA_TOKEN_NULL;
    const auto * vocab=llama_model_get_vocab(llama_get_model(ctx));
    const float * logits=llama_get_logits_ith(ctx,idx);
    auto pick=llmcpu::legal_choice(llama_vocab_n_tokens(vocab),logits,[&](llama_token_data_array & list) {
        llama_sampler_apply(s->grmr,&list);
    });
    if (pick.id>=0) {
        int32_t n=0;
        const auto * suppressed=llama_vocab_get_suppress_tokens(vocab,&n);
        for (int32_t j=0; j<n; ++j)
            if (suppressed[j]==pick.id) pick.id=LLAMA_TOKEN_NULL;
    }
    if (std::getenv("LLMCPU_TRACE"))
        std::fprintf(stderr,"llmcpu legal scan %s %d %d\n",check ? "check" : "timed",pick.checked,int(pick.id>=0));
    if (!check && pick.id>=0) {
        s->cur.assign(1,llama_token_data{pick.id,logits[pick.id],1.0f});
        s->cur_p={s->cur.data(),1,0,true};
    }
    return pick.id;
}

// The full sampler can try a raw winner and then reject it. Compare
// against the final ID after either return path in the shadow build.
struct llmcpu_legal_check {
    llama_token guess;
    const llama_token & actual;
    ~llmcpu_legal_check() {
        if (guess>=0 && !std::uncaught_exceptions()) GGML_ASSERT(guess==actual);
    }
};

static void llmcpu_update_grammar(common_sampler * s) {
    if (!llmcpu_watch_rows()) return;
    // A schema-draft verification can roll back. Bind that sampler at
    // the actual target decode, after the decision to restore it.
    static const bool deferred=std::getenv("LLMCPU_SUFFIX")!=nullptr;
    if (!deferred) llmcpu_grammar_watch(s,llmcpu_grammar_active(s) ? s->grmr : nullptr);
}

// Bind the exact sampler to the thread running this target decode.
// The server can use different threads for drafting and evaluation.
// Rebuild from the live grammar after any rejection or rollback.
void llmcpu_bind_schema_rows(const common_sampler * s, llama_token anchor, const llama_tokens & draft) {
    const auto * sampler = s && llmcpu_grammar_active(s) ? s->grmr : nullptr;
    llmcpu_stage_grammar(s, sampler, anchor, draft);
}

// The queue can move work between threads. Make and consume the guess
// inside the same callback, using the live sampler after any rollback.
thread_local std::vector<llama_token> llmcpu_schema_guess;
thread_local bool llmcpu_schema_active = false;
void llmcpu_prepare_schema(const common_sampler * s, llama_token last, int limit, int generated) {
    llmcpu_schema_guess.clear();
    llmcpu_schema_active = false;
    if (!s || !s->grmr || !llmcpu_plain_greedy(s,true)) return;
    if (s->rbudget) {
        const auto state = common_reasoning_budget_get_state(s->rbudget);
        if (state != REASONING_BUDGET_IDLE && state != REASONING_BUDGET_DONE) return;
    }
    // A sampler may also contain the prompt. Only use the suffix of
    // tokens generated in this request, including the current anchor.
    static const bool indent=[] {
        const auto * value=std::getenv("LLMCPU_SCHEMA_INDENT");
        return !value || std::strcmp(value,"0")!=0;
    }();
    llama_tokens recent;
    if (indent && generated>0 && !s->prev.empty() && s->prev.rat(0)==last) {
        const int count=std::min({generated,64,int(s->prev.size())});
        recent.reserve(count);
        for (int i=count; i>0; --i) recent.push_back(s->prev.rat(i-1));
    }
    const auto * grammar = llmcpu_grammar_state(s->grmr);
    llmcpu_schema_active = limit>0 && s->params.logit_bias.empty() && llmcpu_schema_ready(grammar,last);
    llmcpu_schema_guess = llmcpu_literal_draft(grammar, last, limit, recent);
}

// Only the server's target sampler can authorize a screened projection.
// Draft samplers can be recreated in the middle of a request. They need
// all of their top scores for confidence and must never change this flag.
static std::atomic<llama_context *> llmcpu_sampler_target{nullptr};

void llmcpu_bind_target(const common_sampler * s, llama_context * ctx) {
    llmcpu_sampler_target.store(s ? ctx : nullptr,std::memory_order_relaxed);
    if (!std::getenv("LLMCPU_SCREEN")) return;
    extern void llmcpu_screen_permit(bool);
    bool eligible = s && ctx && llmcpu_plain_greedy(s);
    if (eligible) {
        const auto * vocab = llama_model_get_vocab(llama_get_model(ctx));
        for (const auto & b : s->params.logit_bias)
            if (!(b.bias <= 0) || b.token < 0 || b.token >= llama_vocab_n_tokens(vocab) ||
                !llama_vocab_is_eog(vocab, b.token)) eligible = false;
    }
    llmcpu_screen_permit(eligible);
    if (eligible && std::getenv("LLMCPU_SCREEN_BATCH")) {
        static const bool logged = [ctx] {
            if (std::getenv("LLMCPU_TRACE"))
                std::fprintf(stderr,"\nllmcpu rollback window %u\n",llama_n_rs_seq(ctx));
            return true;
        }();
        (void)logged;
    }
}

static llama_token llmcpu_greedy(common_sampler * s, llama_context * ctx, int idx, bool shadow) {
    const auto & p = s->params;
    static const bool target_only = std::getenv("LLMCPU_TARGET_GREEDY") != nullptr;
    if ((target_only && ctx != llmcpu_sampler_target.load(std::memory_order_relaxed)) ||
        !llmcpu_plain_greedy(s) ||
        llama_get_sampled_token_ith(ctx, idx) != LLAMA_TOKEN_NULL ||
        llama_get_sampled_logits_ith(ctx, idx) || llama_get_sampled_probs_ith(ctx, idx))
        return LLAMA_TOKEN_NULL;

    const auto * vocab = llama_model_get_vocab(llama_get_model(ctx));
    const float * logits = llama_get_logits_ith(ctx, idx);
    if (!logits) return LLAMA_TOKEN_NULL;
    const int best = llmcpu_unique_max(llama_vocab_n_tokens(vocab), logits);
    if (best < 0) return LLAMA_TOKEN_NULL;
    // Top-k, top-p and min-p retain the unique largest score. A negative
    // bias on another ID cannot promote it past the winner. This includes
    // the ignore-EOS mask on fixed-length benchmark requests.
    for (const auto & b : p.logit_bias) {
        if (b.token == best || !(b.bias <= 0)) return LLAMA_TOKEN_NULL;
    }
    int32_t count = 0;
    const auto * suppressed = llama_vocab_get_suppress_tokens(vocab, &count);
    for (int32_t i = 0; i < count; ++i)
        if (suppressed[i] == best) return LLAMA_TOKEN_NULL;

    static const bool traced = [] {
        if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr, "llmcpu greedy AVX2\n");
        return true;
    }();
    (void)traced;
    if (target_only) {
        static const bool logged = [] {
            if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr,"llmcpu neural target greedy AVX2\n");
            return true;
        }();
        (void)logged;
    }
    if (!shadow) {
        s->cur.assign(1, llama_token_data{best, logits[best], 1.0f});
        s->cur_p = {s->cur.data(), 1, 0, true};
    }
    return best;
}
