#pragma once
#include "suffix.hpp"
#include "row_forecast.hpp"
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>

struct llama_context;

namespace llmcpu {
// Optional prediction for edits of a supplied document. The result is
// never returned to the client directly. Even a completely wrong guess
// is subject to the usual per-token comparison by the target model.
struct Splice {
    using View = std::string_view;
    using Tokens = std::vector<int32_t>;
    struct Change { View before, after; bool whole; };
    Tokens candidate;
    size_t prefix = 0;
    std::string instruction;
    size_t retry = 0;
    RowForecast rows;
    size_t learned_at = 0;
    bool try_row=false;
    Tokens trial;
    struct CopyCursor {
        bool enabled=false, waiting=false;
        size_t emitted=0, source=0;
    } copy;

    bool needs_refit() const { return !instruction.empty() || !rows.empty() || learned_at; }

    // A list can continue past a fixed JSON delimiter. Only replace
    // the grammar's guess with an extension of the exact token prefix.
    static bool extend_literal(Tokens & literal, Tokens proposed) {
        if (proposed.size()<=literal.size() ||
            !std::equal(literal.begin(),literal.end(),proposed.begin())) return false;
        literal=std::move(proposed);
        return true;
    }

    static bool space(char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; }
    static bool word(char c) {
        return (c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
               c == '_' || static_cast<unsigned char>(c) >= 128;
    }
    static View trim(View s) {
        while (!s.empty() && space(s.front())) s.remove_prefix(1);
        while (!s.empty() && space(s.back())) s.remove_suffix(1);
        return s;
    }
    static bool take(View & s, View literal) {
        if (s.size() < literal.size()) return false;
        for (size_t i = 0; i < literal.size(); ++i) {
            char c = s[i];
            if (c >= 'A' && c <= 'Z') c = char(c + 'a' - 'A');
            if (c != literal[i]) return false;
        }
        if (s.size() > literal.size() && word(literal.back()) && word(s[literal.size()])) return false;
        s = trim(s.substr(literal.size()));
        return true;
    }
    static bool term(View & rest, View & value, bool & quoted) {
        if (rest.empty()) return false;
        const char quote = rest.front();
        quoted = quote == '"' || quote == '\'' || quote == 96;
        if (quoted) {
            const size_t n = rest.find(quote,1);
            if (n == View::npos || n > 257) return false;
            value = rest.substr(1,n-1);
            rest = trim(rest.substr(n+1));
        } else {
            size_t n = 0;
            while (n < rest.size() && word(rest[n])) ++n;
            if (!n || n > 128) return false;
            value = rest.substr(0,n);
            rest = trim(rest.substr(n));
        }
        return true;
    }

    // Interpret only simple, explicit substitutions in a short instruction.
    // Simultaneous, nonrecursive replacement protects against A -> AA and
    // ambiguous instructions. Keep text within the source opaque.
    static std::vector<Change> changes(View instruction) {
        std::vector<Change> result;
        if (instruction.size() > 4096) return result;
        while (!instruction.empty()) {
            View p = instruction;
            if (take(p,"replace") || take(p,"change") || take(p,"rename") || take(p,"substitute")) {
                if (!take(p,"all") && !take(p,"every")) take(p,"each");
                if (take(p,"occurrences") || take(p,"instances") || take(p,"uses") ||
                    take(p,"occurrence") || take(p,"instance") || take(p,"use")) take(p,"of");
                take(p,"the");
                if (!take(p,"identifier") && !take(p,"word") && !take(p,"variable")) take(p,"phrase");
                Change rule{};
                bool q1 = false, q2 = false;
                if (term(p,rule.before,q1) && !rule.before.empty() &&
                    (take(p,"with") || take(p,"to") || take(p,"by") || take(p,"->")) &&
                    term(p,rule.after,q2) && rule.before != rule.after && (q1 || rule.after.size())) {
                    rule.whole = !q1;
                    if (result.size() == 16) return {};
                    for (const auto & r : result)
                        if (r.before == rule.before && r.after != rule.after) return {};
                    result.push_back(rule);
                    instruction = p;
                    continue;
                }
            }
            if (word(instruction.front())) {
                do instruction.remove_prefix(1); while (!instruction.empty() && word(instruction.front()));
            } else instruction.remove_prefix(1);
        }
        return result;
    }

    static std::pair<View,View> sections(View request, bool allow_list=false, View * after_example=nullptr) {
        if (after_example) *after_example={};
        if (request.size() > (1u<<20)) return {};
        View instruction, source;
        constexpr View open = "<document>\n", close = "\n</document>";
        const size_t marker = request.find(open);
        if (marker != View::npos) {
            const size_t pos = marker+open.size(), end = request.rfind(close);
            if (end == View::npos || end <= pos) return {};
            source = request.substr(pos,end-pos);
            instruction = trim(request.substr(end+close.size()));
        } else {
            const size_t lf = request.find("\n\n"), cr = request.find("\r\n\r\n");
            const size_t split = std::min(lf,cr);
            // A short lead-in often goes straight into a list or fence.
            // Do not change the instruction boundary for explicit edits.
            if (allow_list) {
                const auto head=request.substr(0,std::min<size_t>(split,4096));
                const auto at=std::min({head.find(":\n"),head.find(":\r\n"),head.find("\n```")});
                if (at!=View::npos) {
                    const auto begin=head.find('\n',at)+1;
                    // A colon can introduce one worked example before a
                    // blank line. Keep the list boundary for every other
                    // planner and let only the JSON parser try the tail.
                    if (after_example && head[at]==':' && split==head.size()) {
                        const auto line=trim(head.substr(begin));
                        if (!line.empty() && word(line.front()) &&
                            line.find_first_of("\r\n\0",0,3)==View::npos)
                            *after_example=request.substr(split+(lf < cr ? 2 : 4));
                    }
                    return {request.substr(0,at),request.substr(begin)};
                }
            }
            if (split == View::npos) return {};
            instruction = request.substr(0,split);
            source = request.substr(split+(lf < cr ? 2 : 4));
        }
        return {instruction,source};
    }

    static bool copy_request(View instruction) {
        if (instruction.size()>4096) return false;
        while (!instruction.empty()) {
            if (take(instruction,"verbatim") || take(instruction,"copy") || take(instruction,"repeat")) return true;
            if (word(instruction.front())) {
                do instruction.remove_prefix(1); while (!instruction.empty() && word(instruction.front()));
            } else instruction.remove_prefix(1);
        }
        return false;
    }

    static std::string edit(View request) {
        const auto [instruction,source]=sections(request);
        const auto rules = changes(instruction);
        if (rules.empty() || source.size() < 32) return {};
        std::string result;
        result.reserve(source.size());
        bool changed = false;
        for (size_t i=0; i<source.size();) {
            const Change * best = nullptr;
            for (const auto & r : rules) {
                if (r.before[0] != source[i] || (best && r.before.size() <= best->before.size()) ||
                    source.substr(i,r.before.size()) != r.before) continue;
                size_t end = i + r.before.size();
                if (r.whole && ((i && word(source[i-1])) || (end < source.size() && word(source[end])))) continue;
                best = &r;
            }
            if (best) {
                result.append(best->after);
                i += best->before.size();
                changed = true;
            } else result += source[i++];
            if (result.size() > (1u<<20) || result.size() > 3*source.size()+4096) return {};
        }
        return changed ? result : std::string{};
    }

    void begin(llama_context * ctx, const Tokens & prompt);
    void refit(llama_context * ctx, const Tokens & ids, int32_t last);

    bool aligned(const Tokens & ids, int32_t last) const {
        if (ids.size()<prefix) return false;
        const size_t offset=ids.size()-prefix;
        return offset<candidate.size() && candidate[offset]==last &&
               std::equal(ids.begin()+prefix,ids.end(),candidate.begin());
    }

    // Equal text need not have identical BPE boundaries. If the model
    // committed [",", "Mad"] where we predicted [",M", "ad"], rejoin
    // the next field without waiting for another six-token exact suffix.
    // Keep every ID from the model. Only future IDs are still guesses.
    template<class Append>
    bool realign(const Tokens & ids, int32_t last, Append append) {
        if (!learned_at || ids.size()<prefix || ids.size()-prefix>=(1u<<18)) return false;
        const size_t emitted=ids.size()-prefix+1;
        const auto start=ids.begin()+prefix;
        const auto diff=std::mismatch(start,ids.end(),candidate.begin(),candidate.end());
        const size_t at=size_t(diff.first-start);
        if (at<learned_at || at==candidate.size() || emitted-at>8) return false;
        std::string actual, guess;
        for (size_t i=at; i<emitted; ++i)
            if (!append(i+1==emitted ? last : start[i],actual)) return false;
        size_t next=at;
        while (next<candidate.size() && next-at<8 && guess.size()<actual.size())
            if (!append(candidate[next++],guess)) return false;
        if (actual.empty() || actual!=guess || candidate.size()-next+emitted>(1u<<18)) return false;
        if (next<emitted) candidate.insert(candidate.begin()+next,emitted-next,0);
        if (next>emitted) candidate.erase(candidate.begin()+emitted,candidate.begin()+next);
        std::copy(diff.first,ids.end(),candidate.begin()+at);
        candidate[emitted-1]=last;
        return true;
    }

    // A bounded forecast can end at an explicit exception. The generic
    // suffix still sees four regular rows there and would extrapolate a
    // whole new page across the change. Use short drafts until the next
    // reliable alignment or refit. The sampled ID is not yet in committed.
    size_t fallback_limit(size_t committed, size_t limit) const {
        if (copy.waiting) return 0;
        if (instruction.empty() || candidate.empty() || committed<prefix) return limit;
        const size_t offset=committed-prefix;
        if (offset>=candidate.size()-1) {
            // The first words after an endpoint can also be the end of
            // the answer. Limit the cost of one last failed prediction.
            return std::min<size_t>(limit,offset-(candidate.size()-1)<4 ? 7 : 31);
        }
        return std::min({limit,size_t(31),candidate.size()-1-offset});
    }

    // Use committed output as an alignment anchor. An exact start can
    // grow quickly. After a disagreement require a unique match of at
    // least six tokens. The model may include a fence or a preamble.
    Tokens propose(const Tokens & ids, int32_t last, size_t minimum, size_t limit) {
        const size_t n = ids.size();
        copy.waiting=false;
        if (!trial.empty()) {
            auto out=std::exchange(trial,Tokens{});
            if (n<=prefix) return {};
            out.resize(std::min({out.size(),limit,size_t(15)}));
            return out;
        }
        if (candidate.empty() || !limit || n < prefix || n-prefix < 1) return {};
        const size_t emitted = n-prefix+1;
        if (aligned(ids,last)) {
            // The first two transitions teach the row format. Confirm
            // some predictions before expanding to the full budget.
            const size_t initial = copy.enabled ? 15 : 31;
            const size_t budget = emitted >= learned_at+16 ? limit : std::min(initial,limit);
            const size_t count = std::min(budget,candidate.size()-emitted);
            if (copy.enabled) copy.emitted=copy.source=emitted;
            return {candidate.begin()+emitted,candidate.begin()+emitted+count};
        }
        const size_t anchor = std::max<size_t>(6,minimum);
        if (emitted < anchor) return {};
        // A paraphrase can depart from an otherwise literal copy. Walk
        // the cursor only over committed IDs, never the offered length.
        if (copy.enabled && copy.emitted && emitted>copy.emitted) {
            while (copy.emitted<emitted-1 && copy.source<candidate.size() &&
                   ids[prefix+copy.emitted]==candidate[copy.source]) {
                ++copy.emitted;
                ++copy.source;
            }
            if (copy.emitted>=anchor && emitted-copy.emitted<24) {
                // Prefer a short wait for a unique local match over
                // repeatedly verifying the suffix before the same edit.
                copy.waiting=true;
                const auto expected=copy.source+(emitted-copy.emitted);
                const auto first=std::max({size_t(2),copy.source,expected>12 ? expected-12 : 0});
                const auto end=std::min(candidate.size(),expected+12);
                size_t best=1, pos=0;
                for (size_t j=first; j<=end; ++j) {
                    if (candidate[j-1]!=last) continue;
                    size_t k=1;
                    while (k<j && k<emitted && k<32 && candidate[j-1-k]==ids[n-k]) ++k;
                    if (k>best) { best=k; pos=j; }
                    else if (k==best) pos=0;
                }
                if (!pos || pos==candidate.size()) return {};
                copy={true,false,emitted,pos};
                const auto count=std::min({limit,candidate.size()-pos,best<16 ? size_t(7) : 4*best});
                return {candidate.begin()+pos,candidate.begin()+pos+count};
            }
            copy.emitted=0;
        }
        const size_t cap = std::min<size_t>(emitted,128);
        size_t end = candidate.size(), best = 0, pos = 0, seen = 0;
        bool tied = false;
        while (end >= anchor && seen++ < 256) {
            const auto next = llmcpu_previous(candidate.data(),end,last);
            if (next < anchor) break;
            size_t k = 1;
            while (k < next && k < cap && candidate[next-1-k] == ids[n-k]) ++k;
            if (k > best) {
                pos = next;
                best = k;
                tied = false;
            } else if (k == best) tied = true;
            end = next-1;
        }
        if (best < anchor || tied || seen > 256 || pos >= candidate.size()) return {};
        if (copy.enabled) copy={true,false,emitted,pos};
        const size_t count = std::min({limit,candidate.size()-pos,4*best});
        return {candidate.begin()+pos,candidate.begin()+pos+count};
    }
};
} // namespace llmcpu
