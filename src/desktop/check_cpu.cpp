// Build this as a plain x64 program before any /arch:AVX2 code runs.
// The Windows build can run this check without Python, llama.cpp or a GGUF.
#if !defined(_M_X64) || defined(_M_ARM64EC)
#error The desktop CPU runtime requires a native x64 toolchain.
#endif
#if defined(__AVX__) || defined(__AVX2__) || defined(__AVX512F__)
#error Compile the CPU probe without /arch:AVX or newer options.
#endif
#include "cpu.hpp"
#include <cstdio>
#include <cstring>

using namespace llmcpu;

int main() {
    const auto f = detect();
    int r[4]{};
    __cpuidex(r, 0x80000000, 0);
    if (static_cast<unsigned>(r[0]) >= 0x80000004u) {
        char brand[49]{};
        for (int i = 0; i < 3; ++i) {
            __cpuidex(r, 0x80000002u + i, 0);
            std::memcpy(brand + 16 * i, r, 16);
        }
        std::printf("CPU: %s\n", brand);
    }
    auto show = [](bool present) { return present ? "yes" : "no"; };
    std::printf("Required: OS AVX state=%s AVX2=%s FMA=%s F16C=%s BMI1=%s BMI2=%s\n",
        show(f.vectors()), show(f.ebx7 & avx2), show(f.ecx1 & fma), show(f.ecx1 & f16c),
        show(f.ebx7 & bmi1), show(f.ebx7 & bmi2));
    if (!f.supported()) {
        std::puts("Missing a required CPU or OS feature for this x64 build.");
        return 1;
    }
    std::printf("Compatible with the x64 build. Optional AVX-VNNI=%s AVX-512 VNNI=%s.\n",
        show(f.vex()), show(f.evex()));
    return 0;
}
