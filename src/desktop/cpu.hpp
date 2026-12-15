#pragma once
// Shared by the plain x64 setup probe and the AVX2 runtime. Never execute
// XGETBV without checking OSXSAVE, or assume VEX and EVEX VNNI coexist.
#ifdef _WIN32
// MinGW's intrin.h declares __cpuid as a function. Including cpuid.h
// earlier would turn that declaration into a five-argument macro call.
#include <intrin.h>
#else
#include <cpuid.h>
#endif

namespace llmcpu {
constexpr unsigned avx = 1u << 28, osxsave = 1u << 27, xsave = 1u << 26;
constexpr unsigned f16c = 1u << 29, fma = 1u << 12;
constexpr unsigned bmi1 = 1u << 3, avx2 = 1u << 5, bmi2 = 1u << 8;
constexpr unsigned avx_vnni = 1u << 4, avx512_vnni = 1u << 11;
constexpr unsigned avx512 = (1u << 16) | (1u << 17) | (1u << 30) | (1u << 31); // F, DQ, BW, VL
constexpr unsigned ymm = 6, zmm = 0xe6; // XMM, YMM, opmask, ZMM_Hi256, Hi16_ZMM

struct Features {
    unsigned ecx1, ebx7, eax71, xcr0, ecx7;
    constexpr bool vectors() const {
        return (ecx1 & (xsave | osxsave | avx)) == (xsave | osxsave | avx) &&
               (xcr0 & ymm) == ymm;
    }
    constexpr bool supported() const {
        return vectors() && (ecx1 & (fma | f16c)) == (fma | f16c) &&
               (ebx7 & (bmi1 | avx2 | bmi2)) == (bmi1 | avx2 | bmi2);
    }
    constexpr bool vex() const { return supported() && (eax71 & avx_vnni); }
    constexpr bool evex() const {
        return supported() && (xcr0 & zmm) == zmm && (ebx7 & avx512) == avx512 && (ecx7 & avx512_vnni);
    }
};

inline Features detect() {
    Features f{};
    unsigned a,b,c,d;
    auto query = [&](unsigned leaf, unsigned subleaf) {
#ifdef _WIN32
        int r[4];
        __cpuidex(r, leaf, subleaf);
        a = r[0]; b = r[1]; c = r[2]; d = r[3];
#else
        __cpuid_count(leaf, subleaf, a, b, c, d);
#endif
    };
    query(0,0);
    const unsigned last = a;
    if (last < 1) return f;
    query(1,0);
    f.ecx1 = c;
    if ((c & (xsave | osxsave)) == (xsave | osxsave)) {
#ifdef _MSC_VER
        f.xcr0 = static_cast<unsigned>(_xgetbv(0));
#else
        __asm__ volatile ("xgetbv" : "=a"(f.xcr0), "=d"(d) : "c"(0));
#endif
    }
    if (last >= 7) {
        query(7,0);
        f.ebx7 = b;
        f.ecx7 = c;
        if (a >= 1) {
            query(7,1);
            f.eax71 = a;
        }
    }
    return f;
}
} // namespace llmcpu

extern "C" bool llmcpu_vnni();
extern "C" bool llmcpu_avx512();
extern "C" const bool llmcpu_use_vl;
