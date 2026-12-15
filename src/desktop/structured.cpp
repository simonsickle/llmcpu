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
#include <string_view>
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

void group_by_first(Buckets & index, Buckets & spaced, const llama_vocab & vocab) {
    for (auto & group : index) group.clear();
    for (auto & group : spaced) group.clear();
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
        if (ch==' ') {
            // Never split a UTF-8 sequence. A bare space, a noncanonical
            // first character or a multibyte suffix goes to the evaluator.
            const auto next=piece[0]==' ' && piece.size()>1 ? static_cast<unsigned char>(piece[1]) : 0;
            spaced[next>0 && next<uncertain ? next : uncertain].push_back(i);
        }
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
    Buckets index, spaced;
    IDs ids;
    llmcpu_selection plan{};
    bool ready = false;
    IDs inputs;
    std::array<IDs,15> rows;
    std::array<llmcpu_selection,16> batch{};
};
thread_local Current state;

bool select_rows(Current & current, const llama_grammar & grammar,
                 const std::array<bool,uncertain+1> & first, IDs & ids, bool check) {
    const auto & vocab = *grammar.vocab;
    size_t count = 0;
    for (size_t i=0; i<first.size(); ++i) if (first[i]) count+=current.index[i].size();
    // A single space can introduce nearly every word in the vocabulary.
    // Walk the grammar past it only when this would otherwise be a full
    // projection. Tokenize nothing and keep the live sampler untouched.
    std::array<bool,uncertain+1> second{};
    const bool split=first[' '] && count>vocab.n_tokens()/8;
    if (split) {
        auto shadow=grammar;
        llama_grammar_accept_str(shadow," ");
        if (!initial_set(shadow,second)) return false;
        count-=current.index[' '].size();
        for (size_t i=0; i<second.size(); ++i) if (second[i]) count+=current.spaced[i].size();
    }
    if (!count || count > vocab.n_tokens()/8) return false;
    ids.clear();
    ids.reserve(count);
    for (size_t i=0; i<first.size(); ++i) {
        if (first[i] && !(split && i==' ')) {
            const auto & group=current.index[i];
            ids.insert(ids.end(),group.begin(),group.end());
        }
        if (second[i]) {
            const auto & group=current.spaced[i];
            ids.insert(ids.end(),group.begin(),group.end());
        }
    }
    filter(grammar,ids);
    std::sort(ids.begin(),ids.end());
    if (check) {
        IDs all(vocab.n_tokens());
        std::iota(all.begin(),all.end(),0);
        filter(grammar,all);
        GGML_ASSERT(all == ids);
        std::fprintf(stderr,"llmcpu grammar mask %u %zu\n",vocab.n_tokens(),ids.size());
    }
    return !ids.empty();
}
} // namespace

void llmcpu_grammar_clear(const void * owner) {
    if (owner == state.owner) {
        state.inputs.clear();
        state.owner = nullptr;
        state.ready = false;
        state.vocab = nullptr;
    }
}

void llmcpu_grammar_watch(const void * owner, const llama_sampler * sampler) {
    auto & current = state;
    current.inputs.clear();
    current.ready = false;
    if (owner != current.owner) current.vocab = nullptr;
    current.owner = owner;
    const auto * g = llmcpu_grammar_state(sampler);
    std::array<bool,uncertain+1> first{};
    if (!g || !g->vocab || !initial_set(*g,first)) return;
    const auto & vocab = *g->vocab;
    if (vocab.n_tokens()<65536 || vocab.n_tokens()>1048576) return;
    if (&vocab != current.vocab) {
        group_by_first(current.index,current.spaced,vocab);
        current.vocab = &vocab;
    }
    const char * setting = std::getenv("LLMCPU_GRAMMAR_ROWS");
    const bool check = setting && !std::strcmp(setting,"check");
    auto & ids = current.ids;
    if (!select_rows(current,*g,first,ids,check)) return;
    current.plan = {nullptr,ids.data(),int(ids.size()),int(vocab.n_tokens()),check};
    current.ready = true;
}

const llmcpu_selection * llmcpu_grammar_plan(const ggml_tensor * output, const llama_vocab * vocab) {
    if (!state.ready || !output || state.vocab != vocab || output->ne[1]<state.plan.vocab) return nullptr;
    state.plan.weight = output;
    return &state.plan;
}

// An ordered verification graph consumes [last, d0, d1, ...]. Its
// column j predicts the next token after j accepted proposals. Advance
// only a copy of the grammar, and only along IDs it admits. If the
// target rejects an earlier proposal, all later scores are discarded.
void llmcpu_stage_grammar(const void * owner, const llama_sampler * sampler,
                          llama_token anchor, const std::vector<llama_token> & draft) {
    auto & current=state;
    llmcpu_grammar_watch(owner,sampler);
    if (draft.empty()) return; // the usual single-output plan
    // No direct plan may leak into a split/partial speculative batch.
    const bool ready=current.ready;
    current.ready=false;
    if (!ready || anchor<0 || draft.size()>=current.batch.size()) return;
    const auto * g=llmcpu_grammar_state(sampler);
    if (!g) return;
    auto shadow=*g; // the original sampler owns the immutable rules
    const int n=int(draft.size())+1;
    const int vocab=current.plan.vocab;
    const bool check=current.plan.check;
    current.batch[0]=current.plan;
    for (int j=1; j<n; ++j) {
        const auto & prev=current.batch[j-1];
        const llama_token id=draft[j-1];
        if (id<0 || id>=vocab || !std::binary_search(prev.ids,prev.ids+prev.count,id) ||
            g->vocab->is_control(id) || g->vocab->is_eog(id) || llama_grammar_is_opaque(shadow,id)) return;
        llama_grammar_accept_impl(shadow,id);
        auto & ids=current.rows[j-1];
        std::array<bool,uncertain+1> first{};
        if (initial_set(shadow,first) && select_rows(current,shadow,first,ids,check)) {
            current.batch[j]={nullptr,ids.data(),int(ids.size()),vocab,check};
        } else if (j==n-1) {
            // The token after a fixed key can be unconstrained text.
            // Keep its entire output matrix while pruning the literal.
            current.batch[j]={nullptr,nullptr,vocab,vocab,check};
        } else {
            return;
        }
    }
    current.inputs.push_back(anchor);
    current.inputs.insert(current.inputs.end(),draft.begin(),draft.end());
}

const llmcpu_selection * llmcpu_grammar_batch(const ggml_tensor * output, const llama_vocab * vocab,
                                             const llama_token * ids, int count) {
    auto & current=state;
    if (!output || !ids || !vocab || vocab!=current.vocab || count<2 ||
        count!=int(current.inputs.size()) || output->ne[1]<current.plan.vocab || output->ne[1]>1048576 ||
        !std::equal(current.inputs.begin(),current.inputs.end(),ids)) return nullptr;
    for (int j=0; j<count; ++j) {
        auto & selection=current.batch[j];
        selection.weight=output;
        // Inkling has 201024 rows for 200058 token IDs. A dense tail
        // must initialize all physical rows, including the padding.
        // Sparse columns already fill their masked gaps to that boundary.
        if (!selection.ids) selection.count=selection.vocab=int(output->ne[1]);
    }
    return current.batch.data();
}

namespace {
// When the model has emitted a bare opening brace, the following
// indentation often arrives as a newline, spaces, then a space fused
// with the first quote. Predict the complete literal before tokenizing.
// Copy a sibling's indentation, add two spaces for a child and remove
// them for a closing delimiter. Never use this to authorize a token.
int literal_space(std::string_view before, int next) {
    if (next!='"' && next!='{' && next!='[' && next!='}' && next!=']') return 0;
    const auto prev=before.find_last_not_of(" \t\r\n");
    if (prev==std::string_view::npos) return 0;
    const bool child=before[prev]=='{' || before[prev]=='[';
    const bool closing=next=='}' || next==']';
    if (!child && !closing && before[prev]!=',') return 0;
    const auto tail=before.substr(prev+1);
    const auto br=before.rfind('\n',prev);
    // Preserve inline objects and arrays if this line has no indent.
    if (!child && br==std::string_view::npos && tail.empty()) return 0;
    const auto line=before.substr(br==std::string_view::npos ? 0 : br+1);
    const size_t indent=line.find_first_not_of(' ');
    if (indent>30) return 0;
    const size_t want=closing ? (indent>=2 ? indent-2 : 0) : indent+2*child;
    if (tail.empty()) return '\n';
    if (tail.front()=='\n' && tail.size()-1<want && tail.find_first_not_of(' ',1)==std::string_view::npos)
        return ' ';
    return 0;
}
} // namespace

// A source prediction can be useful inside an open string, even if no
// literal is forced. Distinguish that case from a suspended grammar.
bool llmcpu_schema_ready(const llama_grammar * g, llama_token last) {
    return g && g->vocab && !g->awaiting_trigger && !g->partial_utf8.n_remain &&
           !g->stacks.empty() && last>=0 && uint32_t(last)<g->vocab->n_tokens() &&
           !g->vocab->is_eog(last);
}

// An object key often has just one possible next printable character.
// There may still be many legal tokens, since the tokenizer can cut the
// literal in different places. Walk a copy of the character automaton,
// then tokenize the entire run. Whitespace is a guess. No candidate is
// committed until the target checks it, including the last token of a
// run whose piece could have continued into the following field.
std::vector<llama_token> llmcpu_literal_draft(const llama_grammar * g, llama_token last, int limit,
                                              const std::vector<llama_token> & recent) {
    // A template can reserve opaque control tokens in distant branches.
    // Reject such IDs locally, while still predicting ordinary ASCII keys.
    if (limit < 1 || !llmcpu_schema_ready(g,last)) return {};
    const auto & vocab = *g->vocab;
    const auto & piece = vocab.token_to_piece(last);
    if (piece.empty()) return {};
    auto shadow = *g; // the immutable rule storage is shared
    std::string text;
    if (!recent.empty() && recent.back()==last) {
        for (auto id : recent) {
            if (id<0 || uint32_t(id)>=vocab.n_tokens() || vocab.is_control(id)) {
                text.clear();
                continue;
            }
            const auto & token=vocab.token_to_piece(id);
            if (text.size()+token.size()>2048) text.clear();
            if (token.size()<=2048) text+=token;
        }
    }
    const size_t start=text.size();
    bool number_space=false;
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
        if (next < 0) {
            // Digits are unconstrained. Just guess the separator and
            // let the target model choose the first digit.
            number_space=start && prev==':' && set[' '] && set['0'] && set['1'];
            if (number_space) text+=' ';
            break;
        }
        const int ws=start ? literal_space(text,next) : 0;
        if (ws && set[ws]) next=ws;
        else if (set[' '] && (!next || prev==':' || prev==',')) next=' ';
        if (!next) break;
        llama_grammar_accept(&shadow,uint32_t(next));
        if (shadow.stacks.empty()) break;
        prev = char(next);
        text.push_back(prev);
    }
    text.erase(0,start);
    if (!number_space)
        while (!text.empty() && text.back()==' ') text.pop_back();
    if (text.empty()) return {};
    auto ids = vocab.tokenize(text,false,false);
    if (ids.size()>size_t(limit)) ids.resize(limit);
    for (const auto id : ids)
        if (id<0 || uint32_t(id)>=vocab.n_tokens() || vocab.is_control(id) || vocab.is_eog(id) ||
            llama_grammar_is_opaque(*g,id)) return {};
    return ids;
}
