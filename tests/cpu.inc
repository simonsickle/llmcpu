#include "cpu.hpp"

namespace llmcpu {
constexpr unsigned leaf1 = avx | osxsave | xsave | f16c | fma;
constexpr unsigned leaf7 = bmi1 | avx2 | bmi2;
static_assert(Features{leaf1, leaf7, 0, ymm, 0}.supported());
static_assert(!Features{leaf1, leaf7, 0, ymm, 0}.vex());
static_assert(Features{leaf1, leaf7, avx_vnni, ymm, 0}.vex());
static_assert(!Features{leaf1, leaf7, avx_vnni, 2, 0}.supported());
static_assert(!Features{leaf1 ^ osxsave, leaf7, avx_vnni, ymm, 0}.supported());
static_assert(!Features{leaf1 ^ f16c, leaf7, avx_vnni, ymm, 0}.supported());
static_assert(!Features{leaf1 ^ fma, leaf7, avx_vnni, ymm, 0}.supported());
static_assert(!Features{leaf1, leaf7 ^ bmi1, avx_vnni, ymm, 0}.supported());
static_assert(!Features{leaf1, leaf7 ^ bmi2, avx_vnni, ymm, 0}.supported());
static_assert(!Features{leaf1, leaf7 ^ avx2, avx_vnni, ymm, 0}.vex());

constexpr Features zen4{leaf1, leaf7 | avx512, 0, zmm, avx512_vnni};
static_assert(zen4.evex() && !zen4.vex());
static_assert(Features{leaf1, zen4.ebx7, avx_vnni, zmm, avx512_vnni}.evex());
static_assert(!Features{leaf1, zen4.ebx7, avx_vnni, zmm, 0}.evex());
static_assert(!Features{leaf1 ^ osxsave, zen4.ebx7, 0, zmm, avx512_vnni}.evex());
constexpr bool check_state_bits() {
    for (unsigned bit = 1; bit; bit <<= 1) {
        auto f = zen4;
        if (bit & avx512) f.ebx7 ^= bit;
        if (bit & zmm) f.xcr0 ^= bit;
        if ((bit & (avx512 | zmm)) && f.evex()) return false;
    }
    return true;
}
static_assert(check_state_bits());
} // namespace llmcpu
