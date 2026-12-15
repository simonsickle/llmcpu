// One thread per chosen logical processor, one read of each byte per
// sweep. Compare consecutive addresses with randomly ordered 576 KiB slabs,
// the size of a Qwen4 Q4_K expert projection. No inference or disk I/O.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include "cpu.hpp"
#include "repack.h"
#include "ggml-cpu.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <thread>
#include <vector>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <intrin.h>
#else
#include <cpuid.h>
#include <pthread.h>
#include <sched.h>
#endif

extern "C" uint64_t llmcpu_stream_read(size_t, const void *);
extern "C" const void * llmcpu_chase(size_t, const void *);

static uint64_t parse_mask(const char * value, std::vector<unsigned> & cores) {
    char * end;
    const auto mask = std::strtoull(value, &end, 16);
    if (*end || !mask || *value == '-') return 0;
    for (unsigned i=0; i<64; ++i) if ((mask >> i) & 1) cores.push_back(i);
    return mask;
}

static bool pin(unsigned logical) {
#ifdef _WIN32
    return SetThreadAffinityMask(GetCurrentThread(), DWORD_PTR(1) << logical) != 0;
#else
    cpu_set_t cpus;
    CPU_ZERO(&cpus);
    CPU_SET(logical, &cpus);
    return pthread_setaffinity_np(pthread_self(), sizeof cpus, &cpus) == 0;
#endif
}

bool pin_record_worker(const char * value) {
    std::vector<unsigned> cores;
    return parse_mask(value,cores) && cores.size()==1 && pin(cores.front());
}

// Give each logical processor a separate random cycle. Measure the slowest
// worker at each sample. No cache invalidation or system-wide counters.
int cache_latency(int argc, char ** argv) {
    if (argc != 4) {
        std::fprintf(stderr, "usage: check-kquants --cache HEX_CPU_MASK MAX_KiB_PER_WORKER\n");
        return 2;
    }
    char * end;
    std::vector<unsigned> cores;
    const auto mask = parse_mask(argv[2], cores);
    if (!mask) return 2;
    const long max_kib = std::strtol(argv[3], &end, 10);
    if (*end || max_kib < 16 || max_kib > 131072 || max_kib * cores.size() > 1024*1024) return 2;
    struct alignas(64) Link { Link * next; };
    static_assert(sizeof(Link) == 64);
    using clock = std::chrono::steady_clock;
    std::printf("{\"mask\":\"0x%llx\",\"threads\":%zu,\"line_bytes\":64,\"sizes\":[",
                (unsigned long long)mask, cores.size());
    // Probe just on either side of the 32/48 KiB L1s, 2/4 MiB L2s and
    // 36 MiB shared LLC. Translation overhead is included in these times.
    for (unsigned kib : {16, 24, 32, 40, 48, 64, 96, 128, 256, 512, 768, 1024, 1536,
                         2048, 2560, 3072, 4096, 5120, 8192, 16384, 24576, 32768, 36864,
                         40960, 49152, 65536, 98304, 131072}) {
        if (kib > unsigned(max_kib)) break;
        const size_t count = kib*1024/sizeof(Link);
        const size_t visits = ((131072+count-1)/count)*count;
        constexpr int trials = 5;
        std::atomic<unsigned> ready{0};
        std::atomic<int> go{0};
        std::vector<std::thread> workers;
        std::vector<std::vector<double>> timings(cores.size(), std::vector<double>(trials));
        for (size_t i=0; i<cores.size(); ++i) workers.emplace_back([&,i] {
            if (!pin(cores[i])) {
                std::fprintf(stderr, "Cannot pin thread to processor %u\n", cores[i]);
                std::exit(2);
            }
            std::vector<Link> data(count);
            {
                std::mt19937 rng(101 + unsigned(i));
                std::vector<unsigned> ids(count);
                std::iota(ids.begin(), ids.end(), 0u);
                std::shuffle(ids.begin(), ids.end(), rng);
                for (size_t j=0; j<count; ++j)
                    data[ids[j]].next = &data[ids[(j+1)%count]];
            }
            if (llmcpu_chase(count/8, data.data()) != data.data()) std::exit(1);
            for (int t=0; t<trials; ++t) {
                ++ready;
                while (go.load(std::memory_order_acquire) <= t) std::this_thread::yield();
                const auto start = clock::now();
                const auto p = llmcpu_chase(visits/8, data.data());
                const auto finish = clock::now();
                if (p != data.data()) std::exit(1);
                timings[i][t] = std::chrono::duration<double, std::nano>(finish-start).count()/visits;
            }
        });
        for (int t=0; t<trials; ++t) {
            while (ready.load() < (t+1)*cores.size()) std::this_thread::yield();
            go.store(t+1, std::memory_order_release);
        }
        for (auto & worker : workers) worker.join();
        std::printf("%s{\"kib_per_worker\":%u,\"loads\":%zu,\"ns\":[", kib == 16 ? "" : ",", kib, visits);
        double slowest[trials] = {};
        for (int t=0; t<trials; ++t) {
            for (const auto & series : timings) slowest[t] = std::max(slowest[t], series[t]);
            std::printf("%s%.4f", t ? "," : "", slowest[t]);
        }
        std::sort(slowest, slowest+trials);
        std::printf("],\"median_ns\":%.4f}", slowest[trials/2]);
    }
    std::puts("]}");
    return 0;
}

int bandwidth(int argc, char ** argv) {
    if (argc != 4) {
        std::fprintf(stderr, "usage: check-kquants --bandwidth HEX_CPU_MASK SIZE_MiB\n");
        return 2;
    }
    char * end;
    const long mib = std::strtol(argv[3], &end, 10);
    if (*end || mib < 64 || mib > 8192) return 2;
    std::vector<unsigned> cores;
    const auto mask = parse_mask(argv[2], cores);
    if (!mask) return 2;
    const size_t slab = 576*1024;
    const size_t count = (size_t(mib) << 20) / slab;
    const size_t bytes = count*slab;
    std::vector<size_t> order(count);
    std::iota(order.begin(), order.end(), 0);
    std::vector<uint64_t> data(bytes/8);
    uint64_t expected = 0;
    for (size_t i=0; i<data.size(); i+=512) expected ^= data[i] = (i/512)*UINT64_C(0x9e3779b97f4a7c15);
    std::mt19937 rng(43);
    std::printf("{\"mask\":\"0x%llx\",\"threads\":%zu,\"bytes\":%zu,\"slab_bytes\":%zu",
                (unsigned long long)mask, cores.size(), bytes, slab);
    for (int shuffled : {0, 1}) {
        using clock = std::chrono::steady_clock;
        if (shuffled) std::shuffle(order.begin(), order.end(), rng);
        double elapsed[9];
        for (int trial = -1; trial < 9; ++trial) {
            std::atomic<unsigned> ready{0};
            std::atomic<bool> go{false};
            std::vector<std::thread> workers;
            std::vector<clock::time_point> ends(cores.size());
            std::vector<uint64_t> sums(cores.size());
            for (size_t i=0; i<cores.size(); ++i) workers.emplace_back([&,i] {
                if (!pin(cores[i])) {
                    std::fprintf(stderr, "Cannot pin thread to processor %u\n", cores[i]);
                    std::exit(2);
                }
                const auto first = count*i/cores.size(), last = count*(i+1)/cores.size();
                ready.fetch_add(1);
                while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
                uint64_t sum = 0;
                for (size_t j=first; j<last; ++j)
                    sum ^= llmcpu_stream_read(slab/256, data.data() + order[j]*(slab/8));
                ends[i] = clock::now();
                sums[i] = sum;
            });
            while (ready.load() != cores.size()) std::this_thread::yield();
            const auto start = clock::now();
            go.store(true, std::memory_order_release);
            for (auto & worker : workers) worker.join();
            uint64_t actual = 0;
            for (auto sum : sums) actual ^= sum;
            if (actual != expected) {
                std::fprintf(stderr, "Bandwidth read checksum failed\n");
                return 1;
            }
            if (trial >= 0) elapsed[trial] = std::chrono::duration<double>(
                *std::max_element(ends.begin(), ends.end()) - start).count();
        }
        std::printf(",\"%s\":{\"seconds\":[", shuffled ? "shuffled" : "linear");
        for (int i=0; i<9; ++i) std::printf("%s%.9f", i ? "," : "", elapsed[i]);
        std::sort(elapsed, elapsed+9);
        std::printf("],\"median_GB_s\":%.4f}", bytes/elapsed[4]/1e9);
    }
    std::puts("}");
    return 0;
}

extern "C" void llmcpu_q4k(int, float *, const void *, const void *, int);
extern "C" void llmcpu_q8(int, float *, const void *, const void *);

// VNNI_VL and VNNI_512 describe enabled paths, including the OS state
// check and build/runtime overrides. AVX512_VNNI is the raw CPUID bit.
int features() {
    unsigned b,c,d;
#ifdef _MSC_VER
    int cpu[4];
    __cpuidex(cpu, 7, 0);
    b = cpu[1]; c = cpu[2]; d = cpu[3];
#else
    unsigned a;
    if (!__get_cpuid_count(7, 0, &a, &b, &c, &d)) return 1;
#endif
    std::printf("{\"AVX2\":%u,\"AVX_VNNI\":%u,\"AVX512F\":%u,\"AVX512_VNNI\":%u,"
                "\"VNNI_VL\":%u,\"VNNI_512\":%u,\"AMX_TILE\":%u,\"AMX_INT8\":%u,\"AMX_BF16\":%u}\n",
                (b>>5)&1, unsigned(llmcpu_vnni() && !llmcpu_use_vl), (b>>16)&1, (c>>11)&1,
                unsigned(llmcpu_use_vl), unsigned(llmcpu_avx512()), (d>>24)&1, (d>>25)&1, (d>>22)&1);
    return 0;
}

#include "transport.inc"

// Sweep synthetic weights through the same assembly used for decoding.
// Logical weight bytes/second can exceed DRAM bandwidth for hot sets.
// Each pinned worker owns its weights, outputs and a single activation.
int kernel_cache(int argc, char ** argv) {
    if (argc != 4 || !llmcpu_vnni()) {
        std::fprintf(stderr, "usage: check-kquants --kernel-cache HEX_CPU_MASK MAX_KiB_PER_WORKER (AVX-VNNI)\n");
        return 2;
    }
    std::vector<unsigned> cores;
    const auto mask = parse_mask(argv[2], cores);
    char * end;
    const long max_kib = std::strtol(argv[3], &end, 10);
    if (!mask || *end || max_kib < 18 || max_kib > 131072 || max_kib*cores.size() > 1024*1024) return 2;
    ggml_cpu_init();
    using clock = std::chrono::steady_clock;
    constexpr int trials = 5;
    static constexpr int width = 2048;
    std::printf("{\"mask\":\"0x%llx\",\"threads\":%zu,\"width\":%d,\"cases\":[",
                (unsigned long long)mask, cores.size(), width);
    bool first = true;
    for (int bits : {4, 8}) {
        const size_t stride = bits == 4 ? width/256 * sizeof(block_q4_K) : width/32 * sizeof(block_q8_0);
        for (int kib : {18, 27, 36, 45, 54, 72, 144, 288, 576, 1152, 1728, 2304,
                        3456, 4608, 9216, 18432, 36864, 73728, 131072}) {
            if (kib > max_kib) break;
            const size_t rows = kib*1024/stride/8*8;
            const size_t bytes = rows*stride;
            const size_t repeats = ((16 << 20)+bytes-1)/bytes;
            std::atomic<unsigned> ready{0};
            std::atomic<int> go{0};
            std::vector<std::thread> workers;
            std::vector<std::vector<clock::time_point>> ends(cores.size(), std::vector<clock::time_point>(trials));
            for (size_t i=0; i<cores.size(); ++i) workers.emplace_back([&,i] {
                if (!pin(cores[i])) {
                    std::fprintf(stderr, "Cannot pin thread to processor %u\n", cores[i]);
                    std::exit(2);
                }
                // All tiles have identical, finite FP16 scales. Check the
                // repeating eight-row output pattern outside the timing.
                std::vector<unsigned char> w(bytes, 0x31);
                std::vector<float> y(rows);
                block_q8_K xk[width/256];
                block_q8_0 x8[width/32];
                std::memset(x8, 0x2e, sizeof x8);
                for (auto & x : xk) {
                    x.d = .125f;
                    std::memset(x.qs, 3, sizeof x.qs);
                    for (auto & sum : x.bsums) sum = 48;
                }
                auto sweep = [&] {
                    if (bits == 4) llmcpu_q4k(width/256, y.data(), w.data(), xk, int(rows/8));
                    else for (size_t j=0; j<rows; ++j) llmcpu_q8(width/32, &y[j], w.data()+j*stride, x8);
                };
                sweep();
                const auto expected = y.front();
                if (!std::isfinite(expected) || expected == 0) std::exit(1);
                for (int t=0; t<trials; ++t) {
                    ++ready;
                    while (go.load(std::memory_order_acquire) <= t) std::this_thread::yield();
                    for (size_t r=0; r<repeats; ++r) sweep();
                    ends[i][t] = clock::now();
                }
                for (size_t j=0; j<rows; ++j)
                    if (!std::isfinite(y[j]) || y[j] != y[j%8]) std::exit(1);
                if (y.front() != expected) std::exit(1);
            });
            clock::time_point starts[trials];
            for (int t=0; t<trials; ++t) {
                while (ready.load() != (t+1)*cores.size()) std::this_thread::yield();
                starts[t] = clock::now();
                go.store(t+1, std::memory_order_release);
            }
            for (auto & worker : workers) worker.join();
            std::printf("%s{\"kernel\":\"%s\",\"target_kib\":%d,\"bytes_per_worker\":%zu,"
                        "\"rows\":%zu,\"repeats\":%zu,\"seconds\":[",
                        first ? "" : ",", bits == 4 ? "Q4_K" : "Q8_0", kib, bytes, rows, repeats);
            first = false;
            double times[trials] = {};
            for (int t=0; t<trials; ++t) {
                for (const auto & end_times : ends)
                    times[t] = std::max(times[t], std::chrono::duration<double>(end_times[t]-starts[t]).count());
                std::printf("%s%.9f", t ? "," : "", times[t]);
            }
            std::sort(times, times+trials);
            std::printf("],\"median_GB_s\":%.4f}", bytes*cores.size()*repeats/times[trials/2]/1e9);
        }
    }
    std::puts("]}");
    return 0;
}
