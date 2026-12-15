// Build this as a plain x64 program before any /arch:AVX2 code runs.
// The Windows build can run this check without Python, llama.cpp or a GGUF.
#if !defined(_M_X64) || defined(_M_ARM64EC)
#error The desktop CPU runtime requires a native x64 toolchain.
#endif
#if defined(__AVX__) || defined(__AVX2__) || defined(__AVX512F__)
#error Compile the CPU probe without /arch:AVX or newer options.
#endif
#include <intrin.h>
#include <cstdio>
#include <cstring>

namespace {
constexpr unsigned avx = 1u << 28, osxsave = 1u << 27, xsave = 1u << 26;
constexpr unsigned f16c = 1u << 29, fma = 1u << 12;
constexpr unsigned bmi1 = 1u << 3, avx2 = 1u << 5, bmi2 = 1u << 8;
constexpr unsigned avx_vnni = 1u << 4;
constexpr unsigned ymm = 6;  // XCR0 must enable both XMM and YMM state.

struct Features {
    unsigned ecx1, ebx7, eax71, xcr0;
    constexpr bool vectors() const {
        return (ecx1 & (xsave | osxsave | avx)) == (xsave | osxsave | avx) &&
               (xcr0 & ymm) == ymm;
    }
    constexpr bool supported() const {
        return vectors() && (ecx1 & (fma | f16c)) == (fma | f16c) &&
               (ebx7 & (bmi1 | avx2 | bmi2)) == (bmi1 | avx2 | bmi2);
    }
    constexpr bool accelerated() const { return supported() && (eax71 & avx_vnni); }
};

constexpr unsigned leaf1 = avx | osxsave | xsave | f16c | fma;
constexpr unsigned leaf7 = bmi1 | avx2 | bmi2;
static_assert(Features{leaf1, leaf7, 0, ymm}.supported());
static_assert(!Features{leaf1, leaf7, 0, ymm}.accelerated());
static_assert(Features{leaf1, leaf7, avx_vnni, ymm}.accelerated());
static_assert(!Features{leaf1, leaf7, avx_vnni, 2}.supported());
static_assert(!Features{leaf1 ^ osxsave, leaf7, avx_vnni, ymm}.supported());
static_assert(!Features{leaf1 ^ f16c, leaf7, avx_vnni, ymm}.supported());
static_assert(!Features{leaf1 ^ fma, leaf7, avx_vnni, ymm}.supported());
static_assert(!Features{leaf1, leaf7 ^ bmi1, avx_vnni, ymm}.supported());
static_assert(!Features{leaf1, leaf7 ^ bmi2, avx_vnni, ymm}.supported());
static_assert(!Features{leaf1, leaf7 ^ avx2, avx_vnni, ymm}.accelerated());

Features detect() {
    int r[4]{};
    __cpuidex(r, 0, 0);
    const unsigned last = r[0];
    Features f{};
    if (last < 1) return f;
    __cpuidex(r, 1, 0);
    f.ecx1 = r[2];
    if ((f.ecx1 & (xsave | osxsave)) == (xsave | osxsave))
        f.xcr0 = static_cast<unsigned>(_xgetbv(0));
    if (last >= 7) {
        __cpuidex(r, 7, 0);
        f.ebx7 = r[1];
        if (r[0] >= 1) {
            __cpuidex(r, 7, 1);
            f.eax71 = r[0];
        }
    }
    return f;
}
} // namespace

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
    std::printf("Compatible with the x64 build. Optional AVX-VNNI=%s.\n", show(f.accelerated()));
    return 0;
}
