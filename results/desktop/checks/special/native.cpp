// Include the four actual upstream special-token passes, once per table type.
// Preserve the iteration order of the original unordered_map in every fixture.
#include "vocab.hpp"
#include "llama-vocab.h"
#include <algorithm>
#include <cstdarg>
#include <set>
#include <tuple>
#include <unordered_map>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "failed at %d: %s\n", __LINE__, #expr); std::abort(); } } while (false)

using Table = std::unordered_map<std::string, llama_token>;
struct Token {
    llama_token_attr attr;
    bool operator==(const Token & other) const { return attr == other.attr; }
};

struct State {
    std::vector<Token> id_to_token;
    std::set<llama_token> special_eog_ids;
    llama_vocab_pre_type pre_type = LLAMA_VOCAB_PRE_TYPE_QWEN2;
    llama_token special_eot_id = LLAMA_TOKEN_NULL, special_eom_id = LLAMA_TOKEN_NULL;
    llama_token special_fim_pre_id = LLAMA_TOKEN_NULL, special_fim_suf_id = LLAMA_TOKEN_NULL;
    llama_token special_fim_mid_id = LLAMA_TOKEN_NULL, special_fim_pad_id = LLAMA_TOKEN_NULL;
    llama_token special_fim_rep_id = LLAMA_TOKEN_NULL, special_fim_sep_id = LLAMA_TOKEN_NULL;
    std::vector<std::string> events;

    auto fields() const {
        return std::tie(id_to_token, special_eog_ids, pre_type, special_eot_id, special_eom_id,
                special_fim_pre_id, special_fim_suf_id, special_fim_mid_id, special_fim_pad_id,
                special_fim_rep_id, special_fim_sep_id, events);
    }

    void record(const char * format, ...) {
        char buffer[2048];
        va_list args;
        va_start(args,format);
        const int length = std::vsnprintf(buffer,sizeof buffer,format,args);
        va_end(args);
        CHECK(length >= 0 && size_t(length) < sizeof buffer);
        events.emplace_back(buffer,length);
    }

    template<class Map>
    void classify(const Map & token_to_id) {
#define LLAMA_LOG_DEBUG(...) record(__VA_ARGS__)
#define LLAMA_LOG_INFO(...) record(__VA_ARGS__)
#define LLAMA_LOG_WARN(...) record(__VA_ARGS__)
#include "passes.inc"
#undef LLAMA_LOG_DEBUG
#undef LLAMA_LOG_INFO
#undef LLAMA_LOG_WARN
    }
};

static const std::vector<std::string> literals = {
#include "literals.inc"
};

static int checks = 0, active = 0;

struct Fixture {
    Table map;
    State seed;

    void add(const std::string & key, llama_token_attr attr = LLAMA_TOKEN_ATTR_NORMAL) {
        const auto id = llama_token(seed.id_to_token.size());
        CHECK(map.emplace(key,id).second);
        seed.id_to_token.push_back({attr});
    }

    void fill(size_t count) {
        while (map.size() < count) add("plain" + std::to_string(map.size()));
    }

    State test(bool enabled, bool bpe = true) const {
        State reference = seed, measured = seed;
        const auto control = [&](llama_token id) {
            return (measured.id_to_token.at(id).attr & LLAMA_TOKEN_ATTR_CONTROL) != 0;
        };
        const llmcpu::SpecialTokens<Table> range(map,bpe,control);
        CHECK(range.indexed() == enabled);
        // Check order, identity and completeness before attributes change.
        auto it = range.begin();
        for (const auto & entry : map) {
            if (!enabled || llmcpu::special_prefix(entry.first) || control(entry.second)) {
                CHECK(it != range.end() && &*it == &entry);
                ++it;
            }
        }
        CHECK(!(it != range.end()));
        reference.classify(map);
        measured.classify(range);
        CHECK(reference.fields() == measured.fields());
        ++checks;
        active += enabled;
        return measured;
    }
};

static void passes() {
    CHECK(literals.size() == 69);
    for (const auto & key : literals) CHECK(llmcpu::special_prefix(key));
    for (int order = 0; order < 4; ++order) {
        Fixture f;
        f.map.reserve(order & 1 ? 130000 : 65536);
        for (size_t i = 0; i < literals.size(); ++i) {
            auto j = order & 1 ? literals.size()-1-i : i;
            f.add(literals[j], (order & 2) && i%2 ? LLAMA_TOKEN_ATTR_CONTROL : LLAMA_TOKEN_ATTR_NORMAL);
        }
        f.add("plain-unused-token",LLAMA_TOKEN_ATTR_CONTROL);
        f.add("plain-control-token",LLAMA_TOKEN_ATTR_CONTROL);
        f.add("already-unused",llama_token_attr(LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_UNUSED));
        f.add("plain-unused");
        f.add("");
        f.add(std::string("\xe2",1));
        f.add(std::string("\xff",1));
        f.add(std::string("a\0<|end|>",9));
        f.fill(65536);
        for (auto pre : {LLAMA_VOCAB_PRE_TYPE_QWEN2,LLAMA_VOCAB_PRE_TYPE_FLINT}) {
            f.seed.pre_type = pre;
            const auto end = f.test(true);
            CHECK(end.special_eot_id != LLAMA_TOKEN_NULL && end.special_eom_id != LLAMA_TOKEN_NULL);
            CHECK(end.special_eog_ids.count(f.map.at("<|user|>")) == (pre == LLAMA_VOCAB_PRE_TYPE_FLINT));
            CHECK(end.special_eog_ids.count(f.map.at("[e~[")));
            CHECK(end.id_to_token[f.map.at("plain-unused-token")].attr & LLAMA_TOKEN_ATTR_UNUSED);
            CHECK(end.id_to_token[f.map.at("plain-unused")].attr == LLAMA_TOKEN_ATTR_NORMAL);
            CHECK(end.id_to_token[f.map.at("<|message|>")].attr == LLAMA_TOKEN_ATTR_USER_DEFINED);
        }
        // Metadata can take precedence over the first matching literal.
        f.seed.special_eot_id = f.map.at("plain-control-token");
        f.seed.special_fim_pad_id = f.map.at("plain-unused");
        CHECK(f.test(true).special_eot_id == f.seed.special_eot_id);
    }
}

static void controls() {
    Fixture f;
    f.test(false);
    f.fill(65535);
    f.test(false);
    f.fill(65536);
    f.test(true); // empty candidate set
    f.test(false,false);
    for (auto * value : {"", "0", "01", "1 ", "-1", "true"}) {
        CHECK(!setenv("LLMCPU_SPECIAL_INDEX",value,1));
        f.test(false);
    }
    CHECK(!setenv("LLMCPU_SPECIAL_INDEX","1",1));
    f.test(true);
    CHECK(!setenv("LLMCPU_NO_VOCAB","0",1));
    f.test(false);
    CHECK(!unsetenv("LLMCPU_NO_VOCAB"));
    CHECK(!setenv("LLMCPU_STOCK","1",1));
    f.test(false);
    CHECK(!unsetenv("LLMCPU_STOCK"));
    f.test(false);
    CHECK(!setenv("LLMCPU_STOCK","0",1));
    CHECK(!unsetenv("LLMCPU_SPECIAL_INDEX"));
    for (int i = 0; i < 16384; ++i) f.add("<entry" + std::to_string(i));
    f.test(true);
    f.add("extra-control",LLAMA_TOKEN_ATTR_CONTROL);
    f.test(false); // all entries must remain visible on overflow
}

int main() {
    CHECK(!setenv("LLMCPU_STOCK","0",1));
    passes();
    controls();
    std::printf("%zu %d %d\n",literals.size(),checks,active);
}
