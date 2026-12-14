// Restrict the final matrix to tokens that the current grammar admits.
// A prefix index only reduces the work of the pinned grammar evaluator.
// It never decides token legality or changes how the sampler advances.
#include "structured.hpp"
#include "rows.h"
#include "llama-grammar.h"
#include "llama-vocab.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

namespace {
using IDs = std::vector<llama_token>;
constexpr int uncertain = 128;
using Buckets = std::array<IDs,uncertain+1>;

// The first code point of a valid piece must match at least one active
// terminal. Only prove this for positive ASCII character classes. Preserve
// the original implementation for partial sequences, tokens, negative
// ranges and free text. Empty stacks can still allow an end-of-text ID.
bool initial_set(const llama_grammar & g, std::array<bool,uncertain+1> & first) {
    if (g.awaiting_trigger || g.partial_utf8.n_remain || g.stacks.empty()) return false;
    first[uncertain] = true;
    for (const auto & stack : g.stacks) {
        if (stack.empty()) continue;
        auto * p = stack.back();
        if (p->type != LLAMA_GRETYPE_CHAR) return false;
        do {
            const uint32_t lo = (p++)->value;
            const uint32_t hi = p->type == LLAMA_GRETYPE_CHAR_RNG_UPPER ? (p++)->value : lo;
            if (hi >= uncertain || lo > hi) return false;
            std::fill(first.begin()+lo,first.begin()+hi+1,true);
        } while (p->type == LLAMA_GRETYPE_CHAR_ALT);
    }
    return true;
}

void group_by_first(Buckets & index, const llama_vocab & vocab) {
    for (auto & group : index) group.clear();
    for (uint32_t i=0; i<vocab.n_tokens(); ++i) {
        const auto & piece = vocab.token_to_piece(i);
        if (vocab.is_eog(i)) {
            index[uncertain].push_back(i);
            continue;
        }
        if (piece.empty() || !piece[0]) continue; // rejected by ggml unconditionally
        uint32_t ch = static_cast<unsigned char>(piece[0]);
        if (ch >= uncertain) {
            // Partial and malformed pieces need the original grammar too.
            // Use its decoder, including its handling of noncanonical UTF-8.
            const auto decoded = llama_grammar_decode_utf8(piece,{});
            ch = decoded.first.empty() ? 0 : decoded.first[0];
            if (ch == 0) ch = uncertain;
            else if (ch >= uncertain) continue;
        }
        index[ch].push_back(i);
    }
}

void filter(const llama_grammar & g, IDs & ids) {
    std::vector<llama_token_data> data;
    data.reserve(ids.size());
    for (auto id : ids) data.push_back({id,0.f,0.f});
    llama_token_data_array array{data.data(),data.size(),-1,false};
    llama_grammar_apply_impl(g,&array);
    ids.clear();
    for (const auto & t : data) if (t.logit != -INFINITY) ids.push_back(t.id);
}

// Only the submitting thread owns the buffers. CPU workers borrow a
// constant plan for one synchronous graph, just like the verification
// range in the same thread pool. A new sampler always starts unselected.
struct Current {
    const void * owner = nullptr;
    const llama_vocab * vocab = nullptr;
    Buckets index;
    IDs ids;
    llmcpu_selection plan{};
    bool ready = false;
};
thread_local Current state;
} // namespace

void llmcpu_grammar_clear(const void * owner) {
    if (owner == state.owner) {
        state.owner = nullptr;
        state.ready = false;
        state.vocab = nullptr;
    }
}

void llmcpu_grammar_watch(const void * owner, const llama_sampler * sampler) {
    auto & current = state;
    current.ready = false;
    if (owner != current.owner) current.vocab = nullptr;
    current.owner = owner;
    const auto * g = llmcpu_grammar_state(sampler);
    std::array<bool,uncertain+1> first{};
    if (!g || !g->vocab || !initial_set(*g,first)) return;
    const auto & vocab = *g->vocab;
    if (vocab.n_tokens()<65536 || vocab.n_tokens()>1048576) return;
    if (&vocab != current.vocab) {
        group_by_first(current.index,vocab);
        current.vocab = &vocab;
    }
    size_t count = 0;
    for (size_t i=0; i<first.size(); ++i) if (first[i]) count+=current.index[i].size();
    if (!count || count > vocab.n_tokens()/8) return;
    auto & ids = current.ids;
    ids.clear();
    ids.reserve(count);
    for (size_t i=0; i<first.size(); ++i) if (first[i]) {
        const auto & group = current.index[i];
        ids.insert(ids.end(),group.begin(),group.end());
    }
    filter(*g,ids);
    std::sort(ids.begin(),ids.end());
    const char * setting = std::getenv("LLMCPU_GRAMMAR_ROWS");
    const bool check = setting && !std::strcmp(setting,"check");
    if (check) {
        IDs all(vocab.n_tokens());
        std::iota(all.begin(),all.end(),0);
        filter(*g,all);
        GGML_ASSERT(all == ids);
        std::fprintf(stderr,"llmcpu grammar mask %u %zu\n",vocab.n_tokens(),ids.size());
    }
    if (ids.empty()) return;
    current.plan = {nullptr,ids.data(),int(ids.size()),int(vocab.n_tokens()),check};
    current.ready = true;
}

const llmcpu_selection * llmcpu_grammar_plan(const ggml_tensor * output, const llama_vocab * vocab) {
    if (!state.ready || !output || state.vocab != vocab || output->ne[1]<state.plan.vocab) return nullptr;
    state.plan.weight = output;
    return &state.plan;
}

// An object key often has just one possible next printable character.
// There may still be many legal tokens, since the tokenizer can cut the
// literal in different places. Walk a copy of the character automaton,
// then tokenize the entire run. Whitespace is a guess. No candidate is
// committed until the target checks it, including the last token of a
// run whose piece could have continued into the following field.
std::vector<llama_token> llmcpu_literal_draft(const llama_grammar * g, llama_token last, int limit) {
    if (!g || !g->vocab || g->awaiting_trigger || g->partial_utf8.n_remain ||
        !g->opaque_tokens.empty() || limit < 1 || last < 0 || uint32_t(last)>=g->vocab->n_tokens())
        return {};
    const auto & vocab = *g->vocab;
    const auto & piece = vocab.token_to_piece(last);
    if (piece.empty() || vocab.is_eog(last)) return {};
    auto shadow = *g; // the immutable rule storage is shared
    std::string text;
    char prev = piece.back();
    const int max_chars = 16*std::min(limit,32);
    for (int i=0; i<max_chars; ++i) {
        std::array<bool,uncertain+1> set{};
        if (!initial_set(shadow,set) || shadow.stacks.size()>128 ||
            std::any_of(shadow.stacks.begin(),shadow.stacks.end(),[](const auto & stack){ return stack.empty(); }))
            break;
        int next = 0;
        for (int ch=33; ch<127; ++ch) {
            if (!set[ch]) continue;
            if (next) { next = -1; break; }
            next = ch;
        }
        if (next < 0) break;
        if (set[' '] && (!next || prev==':' || prev==',')) next=' ';
        if (!next) break;
        llama_grammar_accept(&shadow,uint32_t(next));
        if (shadow.stacks.empty()) break;
        prev = char(next);
        text.push_back(prev);
    }
    while (!text.empty() && text.back()==' ') text.pop_back();
    if (text.empty()) return {};
    auto ids = vocab.tokenize(text,false,false);
    if (ids.size()>size_t(limit)) ids.resize(limit);
    for (const auto id : ids)
        if (id<0 || uint32_t(id)>=vocab.n_tokens() || vocab.is_control(id) || vocab.is_eog(id)) return {};
    return ids;
}
