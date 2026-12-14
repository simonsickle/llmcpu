#pragma once

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace llmcpu {
inline bool fast_vocab() {
    const auto * stock = std::getenv("LLMCPU_STOCK");
    return stock && !std::strcmp(stock, "0") && !std::getenv("LLMCPU_NO_VOCAB");
}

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
