// Compile with -std=c++17 and -I/path/to/src/desktop.
#include "prefix_blocks.hpp"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {
using llmcpu_prefix::dense_partial;
static_assert(llmcpu_prefix::block == 256 && llmcpu_prefix::dense_step == 32);
static_assert(llmcpu_prefix::tiled_queries == 64);

int oracle(int common, int previous, int current) {
    // Enumerate all legal complete blocks instead of rounding. The old
    // transcript may share tokens after its prompt, including an answer.
    int whole = 0;
    while (whole + 256 <= common && whole + 256 < current && whole + 256 < previous)
        whole += 256;
    if (current > 2048 || previous > 2048 || common > current) return whole;
    if (previous > whole + 256 || current > whole + 256) return whole;
    int result = whole;
    for (int end = whole + 32; end < whole + 256 && end <= common; end += 32)
        if (end + 64 <= previous && end + 64 <= current) result = end;
    return result;
}

uint64_t cases = 0;
uint64_t extra = 0;

void check(int common, int previous, int current) {
    const int want = oracle(common, previous, current);
    const int actual = dense_partial(common, previous, current);
    if (want != actual) {
        std::fprintf(stderr, "common=%d prior=%d current=%d expected=%d actual=%d\n",
                     common, previous, current, want, actual);
        std::exit(1);
    }
    ++cases;
    extra += actual % 256 != 0;
}
}

int main() {
    // Both lengths in the candidate final block, including all exits
    // across a 32-token cut and the first crossing into a later block.
    for (int base = 0; base < 2048; base += 256) {
        for (int a = 0; a <= 257; ++a) {
            for (int b = 0; b <= 257; ++b) {
                for (int edge = 0; edge <= 256; edge += 32)
                    for (int offset = -1; offset <= 1; ++offset)
                        check(base + edge + offset, base + a, base + b);
                check(base + std::min(a, b), base + a, base + b);
                check(base + b, base + a, base + b);
            }
        }
    }
    // Multi-block crossovers and prompt/answer overlap. Include short
    // contexts, exact repeated prompts and requests above the opt-in cap.
    for (int n : {0, 1, 63, 64, 96, 256, 511, 512, 513, 741, 768, 769, 2048, 2049, 4096}) {
        for (int m : {0, 64, 256, 480, 512, 742, 769, 770, 2048, 2049, 4096}) {
            for (int common = 0; common <= m; ++common) check(common, n, m);
        }
    }
    std::printf("PASS %llu dense prompt cuts, %llu partial hits\n",
                static_cast<unsigned long long>(cases), static_cast<unsigned long long>(extra));
}
