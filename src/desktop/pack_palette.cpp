// Standalone, offline encoder. Read one Q8_0 or Q5_0 expert tensor from
// stdin. Exit status 3 means the tensor is unsuitable and stays in GGUF.
#include "palette.hpp"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

namespace {
using namespace llmcpu;
struct Original {
    uint16_t scale;
    int8_t q[32];
};
static_assert(sizeof(Original) == 34);

struct Five {
    uint16_t scale;
    uint8_t high[4], low[16];
};
static_assert(sizeof(Five) == 22);

// The fifth bit is in a separate bit plane. Convert the unsigned
// code to its original integer in [-16, 15], without touching the scale.
void read_five(std::vector<Original> & result) {
    std::vector<Five> chunk(65536);
    for (size_t base=0; base<result.size(); base+=chunk.size()) {
        const size_t n = std::min(result.size()-base,chunk.size());
        if (std::fread(chunk.data(),sizeof(Five),n,stdin) != n)
            throw std::runtime_error("Truncated Q5_0 source");
        for (size_t i=0; i<n; ++i) {
            const auto & b = chunk[i];
            auto & out = result[base+i];
            out.scale = b.scale;
            for (int j=0; j<32; ++j) {
                const int lo = (b.low[j%16] >> (j < 16 ? 0 : 4)) & 15;
                const int hi = (b.high[j/8] >> (j%8)) & 1;
                out.q[j] = int8_t(lo + 16*hi - 16);
            }
        }
    }
}

struct Mask {
    uint64_t lo, hi;
    bool operator==(Mask b) const { return lo == b.lo && hi == b.hi; }
    bool within(Mask b) const { return !(lo & ~b.lo) && !(hi & ~b.hi); }
    int count() const {
        int n = 0;
        for (auto x : {lo, hi}) while (x) {
            x &= x-1;
            ++n;
        }
        return n;
    }
};

struct Hash {
    size_t operator()(Mask x) const {
        return (x.lo * UINT64_C(0x9e3779b97f4a7c15)) ^ (x.hi * UINT64_C(0x2545f4914f6cdd1d));
    }
};

struct Half {
    Mask mask;
    uint32_t count = 0;
    int bits = 0;
    uint32_t table = 0;
};

struct Alphabet {
    uint8_t decode[16] = {};
    uint8_t encode[256] = {};

    Alphabet(Mask set, bool five) {
        if (five && set.hi) {
            // An asymmetric subset can have more than seven magnitudes
            // while still fitting sixteen signed symbols.
            int j = 0;
            for (int i=0; i<32; ++i) {
                if (!(set.hi & (UINT64_C(1)<<i))) continue;
                if (j >= 16) throw std::runtime_error("Too many signed symbols");
                decode[j] = uint8_t(i+112);
                encode[i+112] = uint8_t(j++);
            }
            return;
        }
        // Zero has one code. A positive and a negative code for every
        // magnitude give at most 15 codes. No fitted centroids.
        decode[0] = 128;
        // Q5_0 has a negative endpoint with no positive counterpart.
        // Reserve the last, otherwise unused, slot for that one byte.
        if (five) {
            encode[128-16] = 15;
            decode[15] = 128-16;
        }
        int next = 1;
        for (int v=1; v<128; ++v) {
            if (!((v < 64 ? set.lo : set.hi) & (UINT64_C(1) << (v & 63)))) continue;
            for (int q : {128+v, 128-v}) {
                decode[next] = uint8_t(q);
                encode[q] = uint8_t(next++);
            }
        }
    }
};

int encode(PaletteHeader h, bool five) {
    const size_t n = size_t(h.width/32) * h.rows * h.experts;
    if (n == 0 || n > (1u << 25)) throw std::runtime_error("Unexpected tensor size");
    std::vector<Original> src(n);
    if (five) read_five(src);
    else if (std::fread(src.data(), sizeof(Original), n, stdin) != n)
        throw std::runtime_error("Truncated Q8_0 source");

    std::array<Mask,256> bits{};
    for (int i=1; i<128; ++i) {
        const uint64_t bit = UINT64_C(1) << (i & 63);
        bits[i] = bits[256-i] = i < 64 ? Mask{bit,0} : Mask{0,bit};
    }
    bits[128] = Mask{UINT64_MAX,UINT64_MAX}; // -128 requires the original path
    if (five) bits[256-16] = Mask{}; // represented separately by code 15
    std::unordered_map<Mask,uint32_t,Hash> masks;
    masks.reserve(16384);
    std::vector<Half> distinct;
    std::vector<uint32_t> ids(n*2);
    for (size_t i=0; i<2*n; ++i) {
        const int8_t * q = src[i/2].q + (i%2)*16;
        Mask mask{};
        for (int j=0; j<16; ++j) {
            const auto & a = bits[uint8_t(q[j])];
            mask.lo |= a.lo;
            mask.hi |= a.hi;
        }
        // Normal Q5_0 magnitudes occupy only the low word. Use the high
        // word for rare groups that need asymmetric signed alphabets.
        if (five && mask.count() > 7) {
            mask.lo = 0;
            for (int j=0; j<16; ++j) mask.hi |= UINT64_C(1) << (q[j]+16);
        }
        const auto it = masks.find(mask);
        if (it == masks.end()) {
            const int count = mask.count();
            if ((!five && count > 7) || distinct.size() >= 65536) return 3;
            ids[i] = uint32_t(distinct.size());
            distinct.push_back({mask, 1, count, 0});
            masks.emplace(mask, ids[i]);
        } else {
            ids[i] = it->second;
            ++distinct[ids[i]].count;
        }
    }
    // A frequent superset can serve a less diverse group without changing
    // a single coefficient. Deterministic ties use first occurrence.
    std::vector<uint32_t> order(distinct.size());
    std::iota(order.begin(),order.end(),0u);
    std::sort(order.begin(), order.end(), [&](unsigned i, unsigned j) {
        const auto & a = distinct[i];
        const auto & b = distinct[j];
        if (a.bits != b.bits) return a.bits > b.bits;
        return a.count == b.count ? i < j : a.count > b.count;
    });
    std::vector<Mask> masters;
    for (uint32_t i : order) {
        auto & part = distinct[i];
        uint32_t j = 0;
        if (five && part.mask.hi) {
            // Fold rare signed sets together while their union still
            // fits one lane. Emit the final alphabets after all merges.
            for (; j<masters.size(); ++j) {
                if (!masters[j].hi) continue;
                const Mask joined{0, masters[j].hi | part.mask.hi};
                if (joined.count() > 16) continue;
                masters[j] = joined;
                break;
            }
        } else {
            while (j < masters.size() && ((five && masters[j].hi) || !part.mask.within(masters[j]))) ++j;
        }
        if (j == masters.size()) {
            if (j == palette_limit) return 3;
            masters.push_back(part.mask);
        }
        part.table = j;
    }
    std::vector<Alphabet> alphabets;
    alphabets.reserve(masters.size());
    for (auto master : masters) alphabets.emplace_back(master,five);

    std::unordered_map<uint32_t,uint32_t> pairs;
    std::vector<Palette> tables(palette_limit+1);
    std::vector<PaletteBlock> dst(n);
    for (size_t i=0; i<n; ++i) {
        const uint32_t a = distinct[ids[2*i]].table;
        const uint32_t b = distinct[ids[2*i+1]].table;
        const uint32_t key = (a << 16) | b;
        auto it = pairs.find(key);
        if (it == pairs.end()) {
            if (pairs.size() == palette_limit) return 3;
            it = pairs.emplace(key,uint32_t(pairs.size())).first;
            std::memcpy(tables[it->second].code, alphabets[a].decode, 16);
            std::memcpy(tables[it->second].code+16, alphabets[b].decode, 16);
        }
        auto & out = dst[i];
        out.scale = src[i].scale;
        out.offset = uint16_t(it->second * 8);
        for (int j=0; j<16; ++j) {
            const int x = src[i].q[j]+128;
            const int y = src[i].q[16+j]+128;
            out.index[j] = alphabets[a].encode[x] | (alphabets[b].encode[y] << 4);
        }
    }

    // Check the final layout in a separate pass using only the serialized
    // offsets, table bytes and indices. Compare each original scale too.
    for (size_t i=0; i<n; ++i) {
        const auto & r = dst[i];
        const auto * lut = tables[r.offset/8].code;
        Original roundtrip;
        roundtrip.scale = r.scale;
        for (int j=0; j<16; ++j) {
            roundtrip.q[j] = int8_t(int(lut[r.index[j] & 15])-128);
            roundtrip.q[16+j] = int8_t(int(lut[16+(r.index[j] >> 4)])-128);
        }
        if (std::memcmp(&roundtrip, &src[i], sizeof(Original)))
            throw std::runtime_error("Q8_0 round trip failed");
    }
    h.used = uint32_t(pairs.size());
    if (std::fwrite(&h, sizeof h, 1, stdout) != 1 ||
        std::fwrite(tables.data(), sizeof(Palette), tables.size(), stdout) != tables.size() ||
        std::fwrite(dst.data(), sizeof(PaletteBlock), n, stdout) != n || std::fflush(stdout))
        throw std::runtime_error("Cannot write palette data");
    return 0;
}

uint32_t parse(const char * arg) {
    size_t last = 0;
    const auto value = std::stoul(arg, &last);
    if (arg[last] || value > 1048576) throw std::runtime_error("Invalid shape");
    return uint32_t(value);
}
} // namespace

int main(int argc, char ** argv) {
    const bool five = argc == 6 && !std::strcmp(argv[5],"q5");
    if (argc != 5 && !five) return 2;
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    try {
        llmcpu::PaletteHeader h{"LMCPUP1",parse(argv[1]),parse(argv[2]),parse(argv[3]),parse(argv[4]),0,{}};
        if (h.width%32 || !h.width || h.width > 8192 || !h.rows || h.rows%4 ||
                h.experts < 2 || h.experts > 1024 || h.layer >= 64) return 2;
        if (five) std::memcpy(h.tag,"LMCPU5P",8);
        return encode(h,five);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
