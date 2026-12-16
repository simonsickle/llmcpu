#pragma once
#include "splice.hpp"
#include <cstdlib>
#include <cstring>

namespace llmcpu {

// The only state beyond this request is the two fixed experiment switches.
// Guesses never advance either the grammar or the alignment cursor.
struct SchemaForecast {
    using Tokens=Splice::Tokens;
    enum class Source { literal, probe, seed, wide };
    bool seed=false, wide=false, tried=false;

    static SchemaForecast configured(bool lookup_only) {
        auto set=[](const char * name,const char * value) {
            const auto * s=std::getenv(name);
            return s && !std::strcmp(s,value);
        };
        if (!lookup_only || !set("LLMCPU_STOCK","0") || !set("LLMCPU_STABLE","15") ||
            !set("LLMCPU_SUFFIX","schema") || !set("LLMCPU_SCHEMA_SOURCE","1") ||
            set("LLMCPU_SOURCE","0") || std::getenv("LLMCPU_GRAMMAR_ROWS") ||
            std::getenv("LLMCPU_GRAMMAR_SCAN") || std::getenv("LLMCPU_SCREEN") ||
            !(set("LLMCPU_QWEN_GRAMMAR","qwen3-0.6b") ||
              set("LLMCPU_QWEN_GRAMMAR","qwen2.5-1.5b"))) return {};
        return {set("LLMCPU_SCHEMA_SEED","1"),set("LLMCPU_SCHEMA_WIDE","1"),false};
    }

    void begin() { tried=false; }

    // The target must have begun an indented array of simple strings.
    // Consume the actual token pieces through the most recent anchor.
    // End at the third value so that the original two-span learner can
    // independently confirm the format using only accepted IDs.
    template<class Append, class Encode>
    Tokens initial(const Splice & s, const Tokens & ids, int32_t last, size_t cap,
                   Append append, Encode encode) {
        if (!seed || tried || !cap || !s.try_row || s.learned_at || !s.trial.empty() ||
            !s.candidate.empty() || ids.size()<=s.prefix || ids.size()-s.prefix>=16)
            return {};
        std::string emitted;
        for (size_t i=s.prefix; i<ids.size(); ++i)
            if (!append(ids[i],emitted)) return {};
        if (!append(last,emitted)) return {};
        const auto text=s.rows.schema_prefix(emitted);
        if (text.empty()) return {};
        tried=true;
        auto proposals=encode(text);
        std::string rendered;
        for (auto id : proposals) if (!append(id,rendered)) return {};
        if (rendered!=text) return {};
        proposals.resize(std::min({cap,proposals.size(),size_t(15)}));
        return proposals;
    }

    // A partial text match or a recovered suffix stays on the original
    // 15-token budget. Aligned proposals use Splice's existing 31-token
    // first group and grow only after at least 16 committed positions.
    size_t limit(const Splice & s, const Tokens & ids, int32_t last, size_t cap) const {
        const bool aligned=wide && s.learned_at && s.trial.empty() && !s.copy.enabled &&
                           s.aligned(ids,last);
        return std::min<size_t>(cap,aligned ? 63 : 15);
    }

    template<class Append, class Encode>
    Source offer(Splice & s, const Tokens & ids, int32_t last, size_t minimum, size_t cap,
                 Tokens & literal, Append append, Encode encode) {
        if (Splice::extend_literal(literal,initial(s,ids,last,cap,append,encode)))
            return Source::seed;
        const auto budget=limit(s,ids,last,cap);
        if (!Splice::extend_literal(literal,s.propose(ids,last,minimum,budget))) return Source::literal;
        return literal.size()>15 ? Source::wide : Source::probe;
    }

    void extend(Splice &, llama_context *, const Tokens &, int32_t, size_t, size_t, Tokens &);
};

} // namespace llmcpu
