// Compare direct BPE decoding with the same Unicode functions that b13171 uses.
// The ordinary decoder spells out unknown code points. Any such input must
// decline the fast path so its exact rendering remains upstream's decision.
#include "vocab.hpp"
#include "unicode.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

#define CHECK(test) do { if (!(test)) { \
    std::fprintf(stderr, "line %d failed: %s\n", __LINE__, #test); std::_Exit(1); \
} } while (false)

static bool reference(const std::string & text, std::string & out) {
    for (const auto cp : unicode_cpts_from_utf8(text)) {
        try {
            out += static_cast<char>(unicode_cpt_to_byte(cp));
        } catch (const std::out_of_range &) {
            return false;
        }
    }
    return true;
}

// Place non-terminated input directly before and after inaccessible pages.
class Guard {
    size_t size;
    char * base;

public:
    Guard() {
        const long page = sysconf(_SC_PAGESIZE);
        CHECK(page >= 4096);
        size = size_t(page);
        base = static_cast<char *>(mmap(nullptr, 3*size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
        CHECK(base != MAP_FAILED);
        CHECK(mprotect(base + size, size, PROT_READ | PROT_WRITE) == 0);
    }
    Guard(const Guard &) = delete;
    Guard & operator=(const Guard &) = delete;
    ~Guard() { CHECK(munmap(base, 3*size) == 0); }

    std::string_view place(const std::string & s, bool front) {
        CHECK(s.size() <= size);
        auto * p = front ? base + size : base + 2*size - s.size();
        if (!s.empty()) std::memcpy(p, s.data(), s.size());
        return {p,s.size()};
    }
};

static bool probe(const llmcpu::BytePieces & table, Guard & guard, const std::string & text,
                  const std::string * bytes = nullptr) {
    std::string expected;
    const bool encoded = reference(text,expected);
    if (bytes) CHECK(encoded && *bytes == expected);
    for (bool front : {false,true}) {
        auto view = guard.place(text,front);
        std::string output(front ? 4 : 80, '?');
        const bool decoded = table.decode(view,output);
        CHECK(view == text);
        CHECK(decoded == encoded);
        if (decoded) CHECK(output == expected);
    }
    return encoded;
}

static void controls() {
    CHECK(unsetenv("LLMCPU_BYTE_PIECES") == 0 && llmcpu::direct_pieces());
    for (auto * s : {"0", "", "01", "1 ", "-1", "true"}) {
        CHECK(setenv("LLMCPU_BYTE_PIECES",s,1) == 0 && !llmcpu::direct_pieces());
    }
    CHECK(setenv("LLMCPU_BYTE_PIECES","1",1) == 0 && llmcpu::direct_pieces());
    CHECK(unsetenv("LLMCPU_BYTE_PIECES") == 0);
    // Substituting an already occupied symbol must reject the entire map.
    for (auto * bad : {"", "!", "!!", "\x80", "\xc0\xa1", "\xc2!", "\xe0\xa0\x80"}) {
        llmcpu::BytePieces broken([&](uint8_t byte) {
            return byte == 255 ? std::string(bad) : unicode_byte_to_utf8(byte);
        });
        CHECK(!broken.valid());
        std::string out;
        CHECK(!broken.decode("a",out));
    }
}

// Exercise the same immutable table across the four cache builder ranges.
static void parallel(const llmcpu::BytePieces & table) {
    std::vector<std::string> pieces(65539);
    const size_t count = llmcpu::fill_pieces(pieces,[&](size_t i) {
        std::string piece;
        if (i < 65536) {
            const auto text = unicode_byte_to_utf8(uint8_t(i >> 8)) + unicode_byte_to_utf8(uint8_t(i));
            CHECK(table.decode(text,piece));
        } else {
            CHECK(!table.decode("a\xc2",piece));
            piece = "fallback";
        }
        return piece;
    });
    CHECK(count == 65536*2+3*8);
    for (size_t i = 0; i < 65536; ++i) {
        CHECK(pieces[i].size() == 2);
        CHECK(uint8_t(pieces[i][0]) == i >> 8 && uint8_t(pieces[i][1]) == uint8_t(i));
    }
    for (size_t i = 65536; i < pieces.size(); ++i) CHECK(pieces[i] == "fallback");
}

int main() {
    controls();
    const llmcpu::BytePieces table(unicode_byte_to_utf8);
    CHECK(table.valid());
    parallel(table);
    Guard guard;
    CHECK(probe(table,guard,""));

    int raw = 0, accepted = 0, escaped = 0;
    std::string all, rendered;
    for (int a = 0; a < 256; ++a) {
        const auto & first = unicode_byte_to_utf8(uint8_t(a));
        all += char(a);
        rendered += first;
        for (int b = -1; b < 256; ++b) {
            std::string text = first, bytes(1,char(a));
            if (b >= 0) {
                text += unicode_byte_to_utf8(uint8_t(b));
                bytes += char(b);
            }
            accepted += probe(table,guard,bytes);
            ++raw;
            CHECK(probe(table,guard,text,&bytes));
            ++escaped;
        }
    }
    // 256 whole byte symbols plus all pairs of the 94 single-byte symbols.
    CHECK(raw == 65792 && escaped == 65792 && accepted == 256 + 94*94);
    CHECK(probe(table,guard,rendered,&all));
    for (auto * bad : {" ", "\xc2", "\xc0\xaf", "\xc2\xad", "\xdf\xbf", "\xe2\x82",
                       "\xe2\x82\xac", "\xed\xa0\x80", "\xf0\x9f\x99\x82", "\xf4\x90\x80\x80"}) {
        CHECK(!probe(table,guard,rendered + bad));
        CHECK(!probe(table,guard,std::string(bad) + rendered));
    }
    for (int n : {1,14,15,16,17,31,32,33,63,64,65,127,128,129,4095,4096}) {
        CHECK(probe(table,guard,std::string(size_t(n),'a')));
        CHECK(!probe(table,guard,std::string(size_t(n-1),'a') + '\xc2'));
    }
    for (int i = 0; i < 10; ++i) {
        all += all;
        rendered += rendered;
    }
    std::string expected, actual;
    CHECK(reference(rendered,expected) && expected == all);
    CHECK(table.decode(rendered,actual) && actual == expected);
    CHECK(!table.decode(rendered + '\xc2',actual));
    CHECK(table.decode("x",actual) && actual == "x");
    std::printf("%d %d %d %zu\n",raw,accepted,escaped,all.size());
}
