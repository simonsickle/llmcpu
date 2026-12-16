"""Generate the direct BPE piece cache path in the desktop source tree."""
from argparse import ArgumentParser
from difflib import unified_diff
from pathlib import Path


UNIT = r'''            auto original = [&](size_t i) { return token_to_piece_for_cache(i, true); };
            if (llmcpu::direct_pieces() && !escape_whitespaces && pre_type != LLAMA_VOCAB_PRE_TYPE_SOPRANO) {
                const llmcpu::BytePieces bytes(unicode_byte_to_utf8);
                size_cache = llmcpu::fill_pieces(cache, [&](size_t i) {
                    const auto & token = id_to_token[i];
                    std::string piece;
                    if (token.attr == LLAMA_TOKEN_ATTR_NORMAL && bytes.decode(token.text, piece))
                        return piece;
                    return original(i);
                });
                if (bytes.valid() && std::getenv("LLMCPU_TRACE")) std::fprintf(stderr, "llmcpu direct BPE pieces\n");
            } else {
                size_cache = llmcpu::fill_pieces(cache, original);
            }'''


HEADER = r'''inline bool direct_pieces() {
    const char * setting = std::getenv("LLMCPU_BYTE_PIECES");
    return !setting || !std::strcmp(setting, "1");
}

// Invert the tokenizer's own byte alphabet once before starting the workers.
// Every symbol in b13171 is one or two UTF-8 bytes. Decline unknown symbols
// or malformed input so the original decoder handles the whole token.
class BytePieces {
    static constexpr unsigned limit = 0x800;
    std::array<short, limit> inverse;
    bool ready = false;

    static unsigned next(std::string_view text, size_t & pos) {
        const unsigned char first = text[pos++];
        if (first < 0x80) return first;
        if (first < 0xc2 || first > 0xdf || pos == text.size()) return limit;
        const unsigned char last = text[pos++];
        if ((last & 0xc0) != 0x80) return limit;
        return ((first & 31u) << 6) | (last & 63u);
    }

public:
    template<class Encode>
    explicit BytePieces(Encode encode) {
        inverse.fill(-1);
        for (unsigned i = 0; i < 256; ++i) {
            const auto & symbol = encode(static_cast<std::uint8_t>(i));
            if (symbol.empty()) return;
            size_t pos = 0;
            const unsigned code = next(symbol, pos);
            if (pos != symbol.size() || code >= limit || inverse[code] >= 0) return;
            inverse[code] = static_cast<short>(i);
        }
        ready = true;
    }

    bool valid() const { return ready; }

    // Use out only on success. A long token needs at most one allocation.
    bool decode(std::string_view text, std::string & out) const {
        if (!ready || text.size() >= INT32_MAX) return false;
        out.clear();
        out.reserve(text.size());
        for (size_t pos = 0; pos < text.size();) {
            const unsigned code = next(text, pos);
            if (code >= limit || inverse[code] < 0) return false;
            out.push_back(static_cast<char>(inverse[code]));
        }
        return true;
    }
};

'''


def change(text, anchor, replacement):
    if text.count(anchor) != 1:
        raise ValueError("Unexpected desktop source at " + anchor)
    return text.replace(anchor, replacement)


def render(root):
    cmake = "src/desktop/CMakeLists.txt"
    header = "src/desktop/vocab.hpp"
    before = {name:(root/name).read_bytes().decode() for name in (cmake,header)}
    line = "            size_cache = llmcpu::fill_pieces(cache, [&](size_t i) { return token_to_piece_for_cache(i, true); });"
    anchor = "// The token table and tokenizer have finished initialization."
    new = change(before[header], "#include <array>\n", "#include <array>\n#include <cstdint>\n")
    after = {cmake:change(before[cmake], line, UNIT), header:change(new, anchor, HEADER+anchor)}
    result = []
    for name, old in before.items():
        result.append(f"diff --git a/{name} b/{name}\n")
        result.extend(unified_diff(old.splitlines(True), after[name].splitlines(True),
                                   "a/"+name, "b/"+name))
    return "".join(result).encode()


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    delta = render(args.source)
    with args.output.open("xb") as out:
        out.write(delta)
