// Isolate the maximum step between mask addition and the softmax update.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <sched.h>
#include <sys/resource.h>
#include <time.h>
#include "vec.h"

#if !defined(__AVX2__) || defined(__AVX512F__) || defined(__FAST_MATH__) || defined(GGML_USE_ACCELERATE)
#error This comparison needs the original Linux AVX2 operator flags
#endif

namespace {
namespace fa512 {
#include "fa512_max.inc"
}
constexpr int N = 64;
constexpr int pairs = 16;
constexpr int steps = 4096;

void check(bool ok, const char *why) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", why);
        std::exit(1);
    }
}

// Keep the two tile boundaries equivalent. In both cases the pinned
// vec.h reduction gets its real compile-time width of 64.
__attribute__((noinline))
void plain(float *dst, const float *src, int rows) {
    for (int i = 0; i < rows; ++i) {
        ggml_vec_max_f32(N, dst+i, src+i*N);
    }
}

__attribute__((noinline))
uint64_t wide(float *dst, const float *src, int rows) {
    uint64_t mask = fa512::maxima(dst, src, rows);
    for (int i = 0; i < rows; ++i) {
        if (!(mask & (uint64_t(1) << i))) ggml_vec_max_f32(N, dst+i, src+i*N);
    }
    return mask;
}

void put(float *x, uint32_t bits) {
    std::memcpy(x, &bits, sizeof(bits));
}

void exception(float *x, int index) {
    std::fill_n(x, N, -1.0f);
    switch (index % 8) {
        case 0: put(x, 0x80000000); put(x+63, 0); break;
        case 1: put(x, 0); put(x+63, 0x80000000); break;
        case 2: x[0] = 99; put(x+31, 0x7fc00311); break; // unordered resets the earlier maximum
        case 3: x[0] = 99; put(x+63, 0xffc03456); break;
        case 4: put(x+12, 1); put(x+44, 0x80000001); break;
        case 5: put(x+15, 0x807fffff); put(x+16, 0x007fffff); break;
        case 6: put(x+61, 0x7f803999); break;
        case 7: put(x+63, 0xff800001); break;
    }
}

enum Case { Hot, Dense, Diagonal, Tail, Mixed, Stress, Count };
constexpr const char *names[] = {"hot", "dense", "diagonal", "tail", "mixed", "stress"};
struct alignas(64) Tile { float scores[N*N]; };
struct Data {
    Tile tiles[8];
    int rows, pool;
    uint64_t expected;
};

void init(Data &data, int kind) {
    data.rows = kind == Tail ? 11 : N;
    data.pool = kind == Hot ? 1 : 8;
    data.expected = ~uint64_t(0) >> (N-data.rows);
    uint32_t seed = 0x1d0348c7u;
    for (int t = 0; t < data.pool; ++t) {
        for (int i = 0; i < N; ++i) {
            float *x = data.tiles[t].scores + i*N;
            for (int j = 0; j < N; ++j) {
                seed = seed * 1664525u + 1013904223u;
                int v = 2*int(seed >> 16) - 65535; // odd, nonzero, exactly representable
                x[j] = kind == Diagonal && j > i ? -INFINITY : float(v)*0x1p-13f;
            }
            if (kind == Stress || (kind == Mixed && i % 4 == 0)) {
                exception(x, t + (kind == Mixed ? i/4 : i));
                data.expected &= ~(uint64_t(1) << i);
            }
        }
    }
}

void verify(const Data &data) {
    const unsigned original = _mm_getcsr();
    alignas(64) float scores[N*N+16], a[N+2], b[N+2];
    for (unsigned denorm : {0u, 0x40u, 0x8000u, 0x8040u}) {
        unsigned control = 0x1f80u | denorm; // nearest, masked exceptions, clear status
        for (int r = 1; r <= data.rows; ++r) {
            for (int t = 0; t < data.pool; ++t) {
                float *x = scores + ((r+t) % 16);
                std::memcpy(x, data.tiles[t].scores, sizeof(data.tiles[t].scores));
                std::fill_n(a, N+2, 12345.0f);
                std::fill_n(b, N+2, 12345.0f);
                _mm_setcsr(control);
                plain(a+1, x, r);
                unsigned ref = _mm_getcsr();
                _mm_setcsr(control);
                uint64_t computed = wide(b+1, x, r);
                unsigned got = _mm_getcsr();
                check(computed == (data.expected & (~uint64_t(0) >> (N-r))), "fast row mask");
                check(ref == got, "MXCSR mismatch");
                check(!std::memcmp(a, b, sizeof(a)), "result bits or canaries differ");
                check(!std::memcmp(x, data.tiles[t].scores, sizeof(data.tiles[t].scores)), "input changed");
            }
        }
    }
    _mm_setcsr(original);
}

long long now() {
    timespec ts;
    check(clock_gettime(CLOCK_MONOTONIC_RAW, &ts) == 0, "clock");
    return ts.tv_sec*1000000000LL + ts.tv_nsec;
}

template<bool use_wide>
void measure(const Data &d, int k, int round, int order) {
    rusage before, after;
    alignas(64) float dst[N];
    const int nt = round < 0 ? steps/8 : steps;
    check(getrusage(RUSAGE_THREAD, &before) == 0, "start resource count");
    const auto start = now();
    for (int n = 0; n < nt; ++n) {
        const float *x = d.tiles[n & (d.pool-1)].scores;
        if constexpr (use_wide) wide(dst, x, d.rows);
        else plain(dst, x, d.rows);
        // Make every output visible without timing a per-row checksum.
        __asm__ volatile ("" : : "r"(dst) : "memory");
    }
    const auto end = now();
    check(getrusage(RUSAGE_THREAD, &after) == 0, "end resource count");
    std::printf("%s\t%d\t%d\t%s\t%d\t%d\t%d\t%d\t%lld\t%lld\t%ld\t%ld\n",
                names[k], round, order, use_wide ? "wide" : "plain",
                d.rows, __builtin_popcountll(d.expected), d.pool, nt, start, end,
                after.ru_nvcsw-before.ru_nvcsw, after.ru_nivcsw-before.ru_nivcsw);
}
} // namespace

int main() {
    check(__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq"), "AVX-512F/DQ");
    cpu_set_t cpus;
    check(!sched_getaffinity(0, sizeof(cpus), &cpus) && CPU_COUNT(&cpus) == 1, "pin to one CPU");
    static Data corpus[Count];
    for (int i = 0; i < Count; ++i) {
        init(corpus[i], i);
        verify(corpus[i]);
    }
    std::fprintf(stderr, "PASS six fixtures, output bits, fallback masks, input, canaries and four MXCSR modes\n");
    std::puts("case\tround\torder\tmethod\trows\teligible\tpool\ttiles\tstart_ns\tend_ns\tvoluntary\tinvoluntary");
    // Warm each case in both orders. Rotate cases as well as the first method.
    for (int r = -2; r < pairs; ++r) {
        for (int i = 0; i < Count; ++i) {
            int k = (i+r+Count) % Count;
            bool reverse = (r < 0 ? r == -1 : r%4 == 1 || r%4 == 2) != bool(k%2);
            for (int j = 0; j < 2; ++j) {
                if (bool(j) != reverse) measure<true>(corpus[k], k, r, j);
                else measure<false>(corpus[k], k, r, j);
            }
        }
    }
}
