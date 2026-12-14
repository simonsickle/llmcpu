#pragma once
#include <cstdint>
#include <cstddef>

namespace llmcpu {
struct JointTable {
    const uint8_t * codes;
    const uint8_t * scales;
};
static_assert(sizeof(JointTable) == 16 && offsetof(JointTable,scales) == 8);
struct PaletteData {
    const void * owner;
    const void * original;
    const uint8_t * tables;
    const uint8_t * records;
    const JointTable * joint = nullptr;
};
// A table pair covers the two independent 128-bit lanes of vpshufb.
// Keep one guard entry so even an arbitrary uint16 offset times four
// is in bounds for an unaligned 32-byte load. Real offsets are 8*index.
constexpr uint32_t palette_limit = 8192;
struct PaletteHeader {
    char tag[8];
    uint32_t width, rows, experts, layer, used;
    uint8_t reserved[36];
};
struct Palette {
    uint8_t code[32];  // original Q5_0 or Q8_0 integers with 128 added
};
struct PaletteBlock {
    uint8_t index[16];
    uint16_t scale;    // original FP16 bits
    uint16_t offset;
};
struct JointBlock {
    uint8_t index[16];
    uint16_t offset; // local entry number times eight, shared by table and scale
};
static_assert(sizeof(JointBlock) == 18 && offsetof(JointBlock,offset) == 16);
constexpr size_t palette_start = sizeof(PaletteHeader) + (palette_limit+1)*sizeof(Palette);
static_assert(sizeof(PaletteHeader) == 64 && sizeof(Palette) == 32 && sizeof(PaletteBlock) == 20);
static_assert(offsetof(PaletteBlock, scale) == 16 && offsetof(PaletteBlock, offset) == 18);
} // namespace llmcpu
