#pragma once
#include <cstddef>
#include <cstdint>
namespace llmcpu {
struct DenseData {
    const void * owner;
    const void * original;
    const uint8_t * packed;
    const uint8_t * tables;
    bool diagonal = false;
};
struct DenseHeader {
    char tag[8];
    uint32_t type, count, tables;
    uint8_t reserved[44];
};
struct DenseMatrixHeader {
    char name[96];
    uint32_t width, rows;
    uint64_t bytes;
    uint8_t reserved[16];
};
static_assert(sizeof(DenseHeader)==64 && sizeof(DenseMatrixHeader)==128 &&
              offsetof(DenseMatrixHeader,bytes)==104);
constexpr unsigned dense_tables = 8192;
} // namespace llmcpu
