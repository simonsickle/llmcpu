#include "../src/desktop/prefix_blocks.hpp"

#include <cstdio>

int main() {
    using namespace llmcpu_prefix;
    for (int n = 0; n <= 16384; ++n) {
        const bool shorter = n == 2048 || n == 4096;
        if (supported(n, n, 40960, true, false) != (shorter || n == 8192) ||
            supported(n, n, 4096, false, true) != shorter ||
            supported(n, n, 40960, false, true) != shorter ||
            supported(n, n, 40960, false, false) ||
            supported(n, n + 1, 40960, true, false) ||
            supported(n, n, n - 1, true, false)) return 1;
        // Even a matching first answer ID cannot count as part of the old prompt.
        const int keep = n > 0 ? (n - 1) / 256 * 256 : 0;
        if (reusable(n + 1, n, n + 10) != keep ||
            reusable(n, n + 10, n) != keep ||
            reusable(n, n + 1, n + 1) != n / 256 * 256) return 1;
    }
    std::puts("Prefix context and block boundaries passed");
}
