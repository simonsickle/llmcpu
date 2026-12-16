// A Linux caller for the actual Windows functions, with explicit scalar references.
#include "fa512_external.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

#if !defined(__x86_64__) || !defined(LLMCPU_FA512_MS_ABI) || defined(__FAST_MATH__)
#error Use the Linux x64 caller, Microsoft ABI declarations and strict FP
#endif

static void require(bool ok, const char *what, int row = -1, int at = -1) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s row=%d offset=%d\n", what, row, at);
        std::exit(1);
    }
}

// Place each tensor at a guard page or at a deliberate offset. Only the
// declared number of rows is accessible at the high end in layout 1.
class Buffer {
    const size_t page = size_t(sysconf(_SC_PAGESIZE));
    size_t bytes, span;
    char *base;
public:
    char *data;
    Buffer(size_t n, int layout, int shift) : bytes(n), span(((n+page-1)/page+1)*page) {
        void *m = mmap(nullptr, span+2*page, PROT_NONE, MAP_PRIVATE|MAP_ANONYMOUS, -1, 0);
        require(m != MAP_FAILED, "mapping");
        base = static_cast<char *>(m)+page;
        require(mprotect(base, span, PROT_READ|PROT_WRITE) == 0, "access");
        data = base+(layout == 0 ? 0 : layout == 1 ? span-n : size_t(shift));
        std::memset(base, 0xab, span);
    }
    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;
    ~Buffer() { munmap(base-page, span+2*page); }

    float *floats() { return reinterpret_cast<float *>(data); }
    void read_only() { require(mprotect(base, span, PROT_READ) == 0, "input protection"); }
    void check_edges() const {
        for (const char *p = base; p != data; ++p)
            require(static_cast<unsigned char>(*p) == 0xab, "leading guard");
        for (const char *p = data+bytes; p != base+span; ++p)
            require(static_cast<unsigned char>(*p) == 0xab, "trailing guard");
    }
};

static float sample() {
    static uint32_t state = 0x91dce71u;
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return float(int(state & 0x7fffff)-0x400000)*0x1p-21f;
}

template<int K, int N>
static int products() {
    int total = 0;
    for (int rows = 1; rows <= 64; ++rows) for (int pattern = 0; pattern < 4; ++pattern) {
        const int layout = pattern == 3 ? 1 : pattern;
        Buffer x(4*rows*K, layout, 12), w(4*K*N, layout, 28), y(4*rows*N, layout, 4);
        auto *a = x.floats(), *b = w.floats(), *c = y.floats();
        for (int i = 0; i < rows*K; ++i) a[i] = sample();
        for (int i = 0; i < K*N; ++i) b[i] = sample();
        for (int i = 0; i < rows*N; ++i) c[i] = pattern == 0 ? 0.0f : sample();
        if (pattern == 3) {
            // (1+2^-23)*(1-2^-23)-1 must leave a nonzero fused residual.
            // Alternate rows keep negative zero through the entire dot.
            for (int i = 0; i < rows; ++i) {
                for (int k = 0; k < K; ++k) a[i*K+k] = i%2 ? -0.f : k ? 0.f : 0x1.000002p+0f;
                for (int j = 0; j < N; ++j) c[i*N+j] = i%2 ? -0.f : -1.f;
            }
            for (int k = 0; k < K*N; ++k) b[k] = k < N ? 0x1.fffffcp-1f : 0.f;
        }
        x.read_only();
        w.read_only();
        std::vector<float> expected(c, c+rows*N);
        for (int i = 0; i < rows; ++i) for (int j = 0; j < N; ++j) {
            float sum = c[i*N+j];
            for (int k = 0; k < K; ++k) sum = std::fma(b[k*N+j], a[i*K+k], sum);
            expected[i*N+j] = sum;
        }
        if (pattern == 3) require(expected[0] == -0x1p-46f, "scalar FMA");
        const unsigned before = _mm_getcsr();
        if constexpr (K == 128) llmcpu_fa512_scores(c, a, b, rows);
        else llmcpu_fa512_values(c, a, b, rows);
        require((before >> 6) == (_mm_getcsr() >> 6), "FMA MXCSR controls");
        for (int i = 0; i < rows*N; ++i)
            require(!std::memcmp(c+i, &expected[i], 4), K == 128 ? "scores" : "values", rows, i);
        y.check_edges();
        total += rows*N;
    }
    return total;
}

// Return the IEEE binary32 bits of a binary16 value without FP instructions.
// Conversion quiets signaling NaNs and preserves the sign and payload.
static uint32_t expand(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    int e = h >> 10 & 31;
    uint32_t frac = h & 1023;
    if (e == 31) return sign | 0x7f800000u | (frac ? 0x400000u : 0u) | (frac << 13);
    if (!e) {
        if (!frac) return sign;
        e = 1;
        while (!(frac & 1024)) {
            --e;
            frac <<= 1;
        }
        frac &= 1023;
    }
    return sign | (uint32_t(e+112) << 23) | (frac << 13);
}

static void store(char *where, uint16_t h) { std::memcpy(where, &h, 2); }

static int transpose() {
    const int stride[] = {256,274,2048,2058};
    const int layouts[] = {0,2,1,1};
    int count = 0;
    for (int t = 0; t < 4; ++t) for (int block = 0; block < 8; ++block) {
        Buffer src(63*stride[t]+256, layouts[t], 6), dst(64*128*4, layouts[t], 12);
        uint32_t expected[64*128];
        for (int i = 0; i < 64; ++i) for (int k = 0; k < 128; ++k) {
            const uint16_t h = uint16_t(0x9e37u*(block*8192+i*128+k)+t);
            store(src.data+i*stride[t]+2*k, h);
            expected[k*64+i] = expand(h);
        }
        src.read_only();
        const unsigned saved = _mm_getcsr();
        _mm_setcsr(saved & ~63u);
        llmcpu_fa512_pack(dst.floats(), src.data, stride[t]);
        require(_mm_getcsr() == (saved & ~63u), "pack MXCSR");
        _mm_setcsr(saved);
        for (int i = 0; i < 8192; ++i)
            require(!std::memcmp(dst.data+4*i, &expected[i], 4), "transpose", block, i);
        dst.check_edges();
        count += 8192;
    }
    return count;
}

constexpr int hidden = static_cast<int>(0xfc00fc00u);
using Kind = llmcpu_fa512_mask_kind;
static_assert(int(Kind::mixed)==0 && int(Kind::hidden)==1 && int(Kind::visible)==2);

static int masks() {
    const unsigned saved = _mm_getcsr();
    int cases = 0;
    for (uint16_t fill : {0,0xfc00}) {
        const int uniform = fill ? 1 : 2;
        // Every possible half in each lane within otherwise uniform rows.
        alignas(64) uint16_t lane[64];
        for (auto &h : lane) h = fill;
        for (int j = 0; j < 64; ++j) {
            for (int h = 0; h <= 65535; ++h) {
                lane[j] = uint16_t(h);
                int got = llmcpu_fa512_classify(reinterpret_cast<char *>(lane), 128, 1, hidden);
                require(got == (h == fill ? uniform : 0), "single lane", j, h);
            }
            lane[j] = fill;
        }
        for (const auto h : lane) require(h == fill, "lane input");
        for (int rows = 1; rows <= 64; ++rows) for (int stride : {128,130,258,8192})
        for (int layout : {0,1}) {
            const int bytes = (rows-1)*stride+128;
            Buffer src(bytes, layout, 0);
            for (int i = 0; i < rows; ++i) for (int j = 0; j < 64; ++j)
                store(src.data+i*stride+2*j, fill);
            std::vector<char> original(src.data, src.data+bytes);
            require(llmcpu_fa512_classify(src.data,stride,rows,hidden)==uniform, "uniform",rows,stride);
            int offsets[] = {0, (rows/2)*stride+62, (rows/2)*stride+64, bytes-2};
            uint16_t changed[] = {uint16_t(fill ? 0 : 0xfc00),0x8000,0x7e55,0x7c01};
            for (int k = 0; k < 4; ++k) {
                store(src.data+offsets[k], changed[k]);
                require(llmcpu_fa512_classify(src.data,stride,rows,hidden)==0, "mixed",rows,offsets[k]);
                store(src.data+offsets[k], fill);
            }
            require(!std::memcmp(src.data, original.data(), bytes), "mask input");
            src.check_edges();
            cases += 5;
        }
    }
    require(_mm_getcsr() == saved, "mask MXCSR");
    return cases;
}

#ifdef CHECK_WIN64_REGISTERS
extern "C" unsigned check_win64(uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t);
static void preserved() {
    alignas(64) static float x[8192], y[8192], z[8192];
    auto test = [&](auto fn, uintptr_t a, uintptr_t b, uintptr_t c, uintptr_t d) {
        const unsigned bad = check_win64(reinterpret_cast<uintptr_t>(fn), a, b, c, d);
        require(!bad, "nonvolatile register", int(bad));
    };
    test(llmcpu_fa512_scores, uintptr_t(z), uintptr_t(x), uintptr_t(y), 63);
    test(llmcpu_fa512_values, uintptr_t(z), uintptr_t(x), uintptr_t(y), 63);
    test(llmcpu_fa512_pack, uintptr_t(z), uintptr_t(x), 256, 0);
    test(llmcpu_fa512_classify, uintptr_t(x), 128, 64, uint32_t(hidden));
    std::puts("PASS four Windows register checks, XMM6..15 low 128 bits and eight nonvolatile GPRs");
}
#endif

int main() {
    __builtin_cpu_init();
    if (!__builtin_cpu_supports("avx512f") || !__builtin_cpu_supports("avx512dq") ||
        !__builtin_cpu_supports("avx512vl") || !__builtin_cpu_supports("avx512bw") ||
        !__builtin_cpu_supports("avx512vnni") || !__builtin_cpu_supports("fma") ||
        !__builtin_cpu_supports("f16c")) return 77;
    const int a = products<128,64>(), b = products<64,128>();
    require(a == 532480 && b == 1064960, "product coverage");
    std::printf("PASS 512 Windows product cases, %d score and %d value outputs\n", a, b);
    const int count = transpose();
    require(count == 262144, "transpose coverage");
    std::printf("PASS %d transposed FP16 values, four layouts, unchanged MXCSR\n", count);
    const int n = masks();
    require(n == 5120, "mask coverage");
    std::printf("PASS 8388608 lane checks and %d strided mask classifications\n", n);
#ifdef CHECK_WIN64_REGISTERS
    preserved();
#endif
}
