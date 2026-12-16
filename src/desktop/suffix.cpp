#include "ngram-map.h"
#include "suffix.hpp"
#include "series.hpp"
#include "range_forecast.hpp"
#include "consensus.hpp"
#include "splice.hpp"
#include "schema_forecast.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>

// The bundled launcher runs a single target per server process. Refresh
// the table at model load, before the first request or after a reload.
static std::shared_ptr<const llmcpu::DecimalTokens> decimals;

static std::vector<llama_token> splice_tokens(const llama_vocab * vocab, const std::string & text) {
    std::vector<llama_token> candidate;
    const int needed = llama_tokenize(vocab,text.data(),int(text.size()),nullptr,0,false,false);
    if (needed >= -2 || needed < -(1<<18)) return {};
    candidate.resize(-needed);
    if (llama_tokenize(vocab,text.data(),int(text.size()),candidate.data(),-needed,false,false) != -needed ||
        std::any_of(candidate.begin(), candidate.end(), [&](auto id) {
            return id < 0 || llama_vocab_is_control(vocab,id) || llama_vocab_is_eog(vocab,id);
        })) {
        return {};
    }
    return candidate;
}

void llmcpu::Splice::begin(llama_context * ctx, const Tokens & prompt) {
    *this={};
    prefix = prompt.size();
    if (!ctx || prefix > (1u<<18)) return;
    const auto * kind=std::getenv("LLMCPU_SUFFIX");
    const bool series=kind && !std::strcmp(kind,"extrapolate");
    if (series) {
        const char * use=std::getenv("LLMCPU_SEQUENCE_RANGE");
        const char * period=std::getenv("LLMCPU_PERIOD");
        if ((use && !std::strcmp(use,"0")) || (period && !std::strcmp(period,"0"))) return;
    }
    const auto * vocab = llama_model_get_vocab(llama_get_model(ctx));
    // Work backwards over sections delimited by control tokens. Ignore
    // the assistant header. Never interpret a predicted control token.
    size_t end = prefix;
    std::string request;
    while (end) {
        while (end && llama_vocab_is_control(vocab,prompt[end-1])) --end;
        size_t start = end;
        while (start && !llama_vocab_is_control(vocab,prompt[start-1])) --start;
        request.clear();
        for (size_t i=start; i<end; ++i) {
            char piece[1024];
            const int count = llama_token_to_piece(vocab,prompt[i],piece,sizeof piece,0,false);
            if (count < 0 || request.size()+count > (1u<<20)) return;
            request.append(piece,count);
        }
        if (request.size() >= 48) break;
        end = start;
    }
    auto text = series ? RangeForecast::predict(request) : std::string{};
    if (!text.empty()) {
        const auto trimmed=trim(request);
        const auto pos=std::min(trimmed.find("\n\n"),trimmed.find("\r\n\r\n"));
        instruction=trimmed.substr(0,pos);
    } else {
        // Explicit substitutions are useful even when no table fits.
        const bool schema=kind && !std::strcmp(kind,"schema");
        if (!schema) text=edit(request);
        const char * flag=std::getenv("LLMCPU_SOURCE");
        if (text.empty() && (!flag || std::strcmp(flag,"0"))) {
            View after_example;
            const auto [command,source]=sections(request,true,&after_example);
            if (!schema && source.size()>=32 && copy_request(command)) {
                text=source;
                const char * rejoin=std::getenv("LLMCPU_COPY_REJOIN");
                copy.enabled=!rejoin || !std::strcmp(rejoin,"1");
                if (copy.enabled && std::getenv("LLMCPU_TRACE"))
                    std::fprintf(stderr,"llmcpu copy rejoin\n");
            }
            // "Repeat for each field" need not mean a literal copy.
            // refit() only learns rows if the copy fails to align.
            const char * json=std::getenv("LLMCPU_JSON_ROWS");
            if (kind && !std::strcmp(kind,"splice") && (!json || std::strcmp(json,"0"))) {
                rows=RowForecast::json_rows(after_example.empty() ? source : after_example);
                if (!rows.empty() && std::getenv("LLMCPU_TRACE"))
                    std::fprintf(stderr,"llmcpu JSON rows\n");
            }
            if (rows.empty()) rows=RowForecast::parse(source);
            retry=5;
            const char * probe=std::getenv("LLMCPU_ROW_PROBE");
            try_row=(!probe || !std::strcmp(probe,"1")) && text.empty() && !rows.empty();
        }
    }
    if (text.empty()) return;
    candidate=splice_tokens(vocab,text);
    if (candidate.empty()) {
        instruction.clear();
        return;
    }
    if (std::getenv("LLMCPU_TRACE"))
        std::fprintf(stderr, "llmcpu splice %zu candidate tokens\n",candidate.size());
}

void llmcpu::Splice::refit(llama_context * ctx, const Tokens & ids, int32_t last) {
    if (!ctx || !needs_refit() || ids.size()<prefix || aligned(ids,last)) return;
    const auto * vocab=llama_model_get_vocab(llama_get_model(ctx));
    auto append=[&](int32_t id,std::string & text) {
        if (id<0 || llama_vocab_is_control(vocab,id) || llama_vocab_is_eog(vocab,id)) return false;
        char piece[1024];
        const int count=llama_token_to_piece(vocab,id,piece,sizeof piece,0,false);
        if (count<=0 || text.size()+count>16384) return false;
        text.append(piece,count);
        return true;
    };
    if (learned_at) {
        if (realign(ids,last,append) && std::getenv("LLMCPU_TRACE"))
            std::fprintf(stderr,"llmcpu row tokens realigned\n");
        return;
    }
    const bool learn = !rows.empty();
    const size_t emitted=ids.size()-prefix+1;
    if (emitted<retry || emitted>(1u<<18)) return;
    // Stop learning a format if the answer hasn't followed the source
    // early on. Leave later free-form text to the ordinary suffix matcher.
    if (learn && emitted>512) {
        rows={};
        return;
    }
    if (emitted>64) try_row=false;
    retry=emitted+(try_row ? 1 : learn ? 4 : 8);
    std::string text;
    for (size_t j=emitted>1024 ? emitted-1024 : 0; j<emitted; ++j)
        if (!append(j+1<emitted ? ids[prefix+j] : last,text)) return;
    const auto remaining=learn ? rows.remaining(text) : RangeForecast::remaining(instruction,text);
    if (remaining.empty() && try_row) {
        const auto guess=rows.probe(text);
        if (guess.empty() || (static_cast<unsigned char>(guess.front())&0xc0)==0x80) return;
        try_row=false;
        // Leave the source and full learner intact. A tokenizer that adds
        // spaces or normalizes the bytes cannot justify this short probe.
        auto proposed=splice_tokens(vocab,guess);
        if (proposed.empty()) return;
        std::string rendered;
        for (auto id : proposed) if (!append(id,rendered)) return;
        if (rendered!=guess) return;
        trial=std::move(proposed);
        if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr,"llmcpu row probe %zu candidate tokens\n",trial.size());
        return;
    }
    if (remaining.empty()) return;
    // Byte-fallback tokens can end partway through a code point. Wait
    // for the rest of it before tokenizing a standalone continuation.
    if ((static_cast<unsigned char>(remaining.front()) & 0xc0) == 0x80) {
        retry=emitted+1;
        return;
    }
    const auto fresh=splice_tokens(vocab,remaining);
    if (fresh.empty() || emitted+fresh.size()>(1u<<18)) return;
    // Keep the real, possibly noncanonical, committed tokenization.
    candidate.assign(ids.begin()+prefix,ids.end());
    candidate.push_back(last);
    candidate.insert(candidate.end(),fresh.begin(),fresh.end());
    if (learn) {
        rows={};
        copy={};
        learned_at=emitted;
    }
    if (std::getenv("LLMCPU_TRACE"))
        std::fprintf(stderr,"llmcpu %s %zu candidate tokens\n",learn ? "row forecast" : "range update",fresh.size());
}

// Called only by the existing active Qwen schema path. All IDs,
// including a source prefix beyond a fixed literal, remain guesses.
void llmcpu::SchemaForecast::extend(Splice & s, llama_context * ctx, const Tokens & ids,
                                    int32_t last, size_t minimum, size_t cap, Tokens & literal) {
    const auto * vocab=seed && !tried ? llama_model_get_vocab(llama_get_model(ctx)) : nullptr;
    auto append=[&](int32_t id,std::string & text) {
        if (!vocab || id<0 || llama_vocab_is_control(vocab,id) || llama_vocab_is_eog(vocab,id))
            return false;
        char piece[1024];
        const int n=llama_token_to_piece(vocab,id,piece,sizeof piece,0,false);
        if (n<=0 || text.size()+n>1024) return false;
        text.append(piece,n);
        return true;
    };
    auto encode=[&](const std::string & text) { return splice_tokens(vocab,text); };
    const auto kind=offer(s,ids,last,minimum,cap,literal,append,encode);
    if (kind==Source::literal || !std::getenv("LLMCPU_TRACE")) return;
    if (kind==Source::seed) std::fprintf(stderr,"llmcpu schema seed %zu\n",literal.size());
    if (kind==Source::wide) std::fprintf(stderr,"llmcpu schema wide %zu\n",literal.size());
    std::fprintf(stderr,"llmcpu schema source %zu\n",literal.size());
}

void llmcpu_prepare_series(llama_context * ctx) {
    const char * mode = std::getenv("LLMCPU_SUFFIX");
    if (!mode || (std::strcmp(mode,"edit") && std::strcmp(mode,"splice") &&
                  std::strcmp(mode,"consensus") && std::strcmp(mode,"extrapolate"))) return;
    const char * flag = std::getenv("LLMCPU_PERIOD");
    if (flag && !std::strcmp(flag, "0")) return;
    const auto * vocab = llama_model_get_vocab(llama_get_model(ctx));
    auto table = std::make_shared<llmcpu::DecimalTokens>(llama_vocab_n_tokens(vocab));
    for (int width = 1, bound = 10; width <= 3; ++width, bound *= 10) {
        for (int i = 0; i < bound; ++i) {
            char digits[3];
            for (int j = width-1, v = i; j >= 0; --j, v /= 10) digits[j] = char('0' + v%10);
            llama_token id;
            char piece[3];
            if (llama_tokenize(vocab, digits, width, &id, 1, false, false) == 1 &&
                llama_token_to_piece(vocab, id, piece, sizeof piece, 0, false) == width &&
                !std::memcmp(digits, piece, width))
                table->add(id, i, width);
        }
    }
    std::atomic_store(&decimals, std::shared_ptr<const llmcpu::DecimalTokens>(std::move(table)));
}

llama_tokens stock_ngram_simple_draft(const common_ngram_simple_config &, const llama_tokens &, llama_token);

llama_tokens common_ngram_simple_draft(const common_ngram_simple_config & config,
                                       const llama_tokens & tokens, llama_token sampled) {
    // Preserve upstream behavior for plain llama-server invocations.
    const char * mode = std::getenv("LLMCPU_SUFFIX");
    if (!mode) return stock_ngram_simple_draft(config, tokens, sampled);
    if (!std::strcmp(mode,"schema")) {
        extern thread_local llama_tokens llmcpu_schema_guess;
        llama_tokens guess;
        guess.swap(llmcpu_schema_guess);
        if (guess.size()>size_t(config.size_mgram)) guess.resize(config.size_mgram);
        if (!guess.empty() && std::getenv("LLMCPU_TRACE"))
            std::fprintf(stderr,"llmcpu schema draft %zu\n",guess.size());
        return guess;
    }
    const bool vote = !std::strcmp(mode,"consensus");
    const bool extrapolate = !std::strcmp(mode,"extrapolate");
    if (extrapolate) {
        static const bool traced=[] {
            if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr,"llmcpu sequence drafter\n");
            return true;
        }();
        (void)traced;
    }
    const bool edit = vote || extrapolate || !std::strcmp(mode,"edit") || !std::strcmp(mode,"splice");
    if (vote) {
        static const bool traced=[] {
            if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr,"llmcpu suffix vote AVX2\n");
            return true;
        }();
        (void)traced;
    }
    if (edit) {
        if (const auto table = std::atomic_load(&decimals)) {
            auto result = table->propose(tokens.data(), tokens.size(), sampled, config.size_ngram,
                                         config.size_mgram, extrapolate);
            if (!result.empty()) return result;
        }
    }
    auto match = llmcpu::continuation(tokens.data(), tokens.size(), sampled,
                                       config.size_ngram, config.size_mgram);
    if (edit) {
        if (!std::getenv("LLMCPU_NO_BRIDGE")) {
            match = llmcpu::resume_after_edit(tokens.data(), tokens.size(), sampled, match,
                                               config.size_ngram, config.size_mgram);
        }
        // With a second drafter available, allow it to propose a longer
        // block in place of a one- or two-token coincidence.
        if (const auto * value = std::getenv("LLMCPU_LOOKUP_MIN")) {
            const int minimum = std::atoi(value);
            static const bool traced=[minimum] {
                if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr,"llmcpu lookup minimum %d\n",minimum);
                return true;
            }();
            (void)traced;
            if (minimum > 0 && match.count < size_t(minimum)) return {};
        }
        auto proposed=llmcpu::edit_proposals(tokens.data(),tokens.size(),match,config.size_mgram);
        // A short anchor can identify a long, consistent substitution.
        // Compare the vote with the actual edited block, not its anchor.
        if (vote && proposed.size()<5) {
            const auto agreed=llmcpu::consensus(tokens,sampled,{},config.size_mgram);
            if (agreed.count>proposed.size())
                return {tokens.begin()+agreed.start,tokens.begin()+agreed.start+agreed.count};
        }
        return proposed;
    }
    return {tokens.begin() + match.start, tokens.begin() + match.start + match.count};
}
