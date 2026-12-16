#pragma once

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <new>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace llmcpu {
inline bool fast_vocab() {
    const auto * stock = std::getenv("LLMCPU_STOCK");
    return stock && !std::strcmp(stock, "0") && !std::getenv("LLMCPU_NO_VOCAB");
}

// All literal tests in the four pinned passes start with one of these
// bytes. The non-ASCII prefix covers U+2581 in CodeLlama's FIM tokens.
// Also retain every control, including plain text marked unused. The
// first pass can only add controls whose names already pass this test.
inline bool special_prefix(std::string_view token) {
    if (token.empty()) return false;
    const unsigned char c = token.front();
    return c == '<' || c == '[' || c == '_' || c == 0xe2;
}

// Preserve the map's iteration order. More than one literal can denote
// a special ID, and b13171 accepts the first match. Only token attributes
// change during these passes. No entries are inserted or erased.
template<class Map>
class SpecialTokens {
    using Entry = typename Map::value_type;
    using List = std::vector<const Entry *>;
    const Map & tokens;
    List selected;
    bool ready = false;

    struct Iterator {
        typename Map::const_iterator it;
        const List * list;
        size_t pos;

        bool operator!=(const Iterator & end) const { return list ? pos != end.pos : it != end.it; }
        const Entry & operator*() const { return list ? *(*list)[pos] : *it; }
        void operator++() { if (list) ++pos; else ++it; }
    };

public:
    template<class IsControl>
    SpecialTokens(const Map & map, bool bpe, IsControl control) : tokens(map) {
        if (!bpe || map.size() < 65536 || !fast_vocab()) return;
        const char * setting = std::getenv("LLMCPU_SPECIAL_INDEX");
        if (setting && std::strcmp(setting, "1")) return;
        // Bound the scratch space for vocabularies with many matches.
        try {
            for (const auto & item : map) {
                if (!special_prefix(item.first) && !control(item.second)) continue;
                if (selected.size() >= 16384) return;
                selected.push_back(&item);
            }
            ready = true;
        } catch (const std::bad_alloc &) {
            // The original passes can run without an index.
        }
    }

    bool indexed() const { return ready; }
    Iterator begin() const { return {tokens.begin(), ready ? &selected : nullptr, 0}; }
    Iterator end() const { return {tokens.end(), ready ? &selected : nullptr, selected.size()}; }
};

// Store one intact string per merge. Its two string_views remain valid
// for the lifetime of the rank map. No allocation per left/right half,
// and duplicate pairs still keep their first rank.
template<class Map, class Source>
void make_ranks(std::vector<std::string> & merges, Map & ranks, int count, Source source) {
    merges.resize(count);
    for (int i = 0; i < count; ++i) {
        merges[i] = source(i);
        const std::string_view word(merges[i]);
        const auto sep = word.find(' ', 1);
        const auto left = sep == word.npos ? std::string_view() : word.substr(0, sep);
        const auto right = sep == word.npos ? std::string_view() : word.substr(sep+1);
        ranks.emplace(std::make_pair(left, right), i);
    }
}

// The token table and tokenizer have finished initialization. Write
// separate ranges of the unpublished piece cache, then join all workers.
template<class Decode>
size_t fill_pieces(std::vector<std::string> & pieces, Decode decode) {
    auto fill = [&](size_t start, size_t end) {
        size_t bytes = 0;
        for (size_t i = start; i < end; ++i) {
            pieces[i] = decode(i);
            bytes += pieces[i].size();
        }
        return bytes;
    };
    std::array<std::future<size_t>, 3> workers;
    const size_t chunk = pieces.size()/4;
    for (size_t i = 0; i < workers.size(); ++i)
        workers[i] = std::async(std::launch::async | std::launch::deferred, fill, i*chunk, (i+1)*chunk);
    size_t bytes = fill(3*chunk, pieces.size());
    for (auto & job : workers) bytes += job.get();
    return bytes;
}
} // namespace llmcpu
