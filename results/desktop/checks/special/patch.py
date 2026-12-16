"""Index special-token candidates for the four b13171 detection passes."""
from argparse import ArgumentParser
from difflib import unified_diff
from pathlib import Path

CMAKE = r'''# The abbreviated traversal depends on the exact text predicates and
# control-attribute updates in these four b13171 loops. Check their scope
# before touching the generated copy, including on CRLF checkouts.
string(FIND "${VOCAB_TEXT}" "        // auto-detect special tokens by text" SPECIAL_BEGIN)
string(FIND "${VOCAB_TEXT}" "        if (pre_type == LLAMA_VOCAB_PRE_TYPE_SOPRANO)" SPECIAL_END)
if(SPECIAL_BEGIN LESS 0 OR NOT SPECIAL_END GREATER SPECIAL_BEGIN)
    message(FATAL_ERROR "Missing b13171 special-token detection passes")
endif()
math(EXPR SPECIAL_BYTES "${SPECIAL_END} - ${SPECIAL_BEGIN}")
string(SUBSTRING "${VOCAB_TEXT}" ${SPECIAL_BEGIN} ${SPECIAL_BYTES} SPECIAL_SCAN)
string(REPLACE "\r\n" "\n" SPECIAL_LF "${SPECIAL_SCAN}")
string(SHA256 SPECIAL_HASH "${SPECIAL_LF}")
if(NOT SPECIAL_HASH STREQUAL "e2ae31da66f1ebd0cf411c546f0b7a6e0c430d1ca027bfb89c7653290efa7dc5")
    message(FATAL_ERROR "Unexpected b13171 special-token predicates or attribute changes")
endif()
string(REPLACE "for (const auto & t : token_to_id)" "for (const auto & t : llmcpu_specials)"
    SPECIAL_INDEXED "${SPECIAL_SCAN}")
set(SPECIAL_INIT [=[        const llmcpu::SpecialTokens<decltype(token_to_id)> llmcpu_specials(
                token_to_id, type == LLAMA_VOCAB_TYPE_BPE, [&](llama_token id) {
                    return (id_to_token[id].attr & LLAMA_TOKEN_ATTR_CONTROL) != 0;
                });
        if (llmcpu_specials.indexed() && std::getenv("LLMCPU_TRACE"))
            std::fprintf(stderr, "llmcpu indexed BPE specials\n");

]=])
replace_once(VOCAB_TEXT "${SPECIAL_SCAN}" "${SPECIAL_INIT}${SPECIAL_INDEXED}")
'''

HEADER = r'''// All literal tests in the four pinned passes start with one of these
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

'''


def change(text, anchor, replacement):
    if text.count(anchor) != 1:
        raise ValueError("Unexpected desktop source at " + anchor)
    return text.replace(anchor, replacement)


def render(root):
    cmake = "src/desktop/CMakeLists.txt"
    header = "src/desktop/vocab.hpp"
    before = {name:(root/name).read_bytes().decode() for name in (cmake, header)}
    line = 'set(PRIVATE_VOCAB "${CMAKE_CURRENT_BINARY_DIR}/desktop-vocab.cpp")'
    anchor = "// Store one intact string per merge."
    new = change(before[header], "#include <future>\n", "#include <future>\n#include <new>\n")
    after = {cmake:change(before[cmake], line, CMAKE+line), header:change(new, anchor, HEADER+anchor)}
    result = []
    for name, old in before.items():
        result.append(f"diff --git a/{name} b/{name}\n")
        result.extend(unified_diff(old.splitlines(True), after[name].splitlines(True), "a/"+name, "b/"+name))
    return "".join(result).encode()


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    delta = render(args.source)
    with args.output.open("xb") as out:
        out.write(delta)
