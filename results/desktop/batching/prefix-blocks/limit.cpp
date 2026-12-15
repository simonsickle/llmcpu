#include "prefix_blocks.hpp"
#include <climits>
#include <cstdio>

int main() {
    constexpr int corners[] = {INT_MIN, -1, 0, 1, 2, 64, 255, 256, 257, 258, 511, 512,
                               513, 767, 768, 769, 1023, 1024, 2047, 2048, INT_MAX};
    int checks = 0;
    for (int prior : corners)
        for (int current : corners)
            for (int shared : corners) {
                const auto n = llmcpu_prefix::reusable(shared, prior, current);
                if (n < 0 || n % 256 || (n && (n > shared || n >= prior || n >= current))) return 1;
                const auto next = static_cast<long long>(n) + 256;
                if (next <= shared && next < prior && next < current) return 2;
                ++checks;
            }
    std::printf("%d prompt cut tests passed\n", checks);
}
