// Build this as a plain x64 program before any AVX2 code runs.
// The probe needs no Python, llama.cpp or model file.
#if (!defined(_M_X64) && !defined(__x86_64__)) || defined(_M_ARM64EC)
#error The desktop CPU runtime requires a native x64 toolchain.
#endif
#if defined(__AVX__) || defined(__AVX2__) || defined(__AVX512F__)
#error Compile the CPU probe without /arch:AVX or newer options.
#endif
#include "cpu.hpp"
#include <cstdio>
#include <cstring>

using namespace llmcpu;

static void brand_leaf(int (&values)[4], unsigned leaf) {
#ifdef _WIN32
    __cpuidex(values, static_cast<int>(leaf), 0);
#else
    __cpuid_count(leaf, 0, values[0], values[1], values[2], values[3]);
#endif
}

int main() {
    const auto f = detect();
    int r[4]{};
    brand_leaf(r, 0x80000000u);
    if (static_cast<unsigned>(r[0]) >= 0x80000004u) {
        char brand[49]{};
        for (int i = 0; i < 3; ++i) {
            brand_leaf(r, 0x80000002u + i);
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
