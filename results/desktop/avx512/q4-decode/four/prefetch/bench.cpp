// Linux x86-64. Compare loop variants on consecutive mapped-layout Q4_K rows.
// The clock covers only calls with an already prepared activation.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <sched.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#include <vector>

extern "C" {
void llmcpu_q4raw_prep_512(int, void *, const void *);
void llmcpu_q4raw_prepared_512(int, float *, const void *, const void *);
using Kernel = void(int, float *, const void *, const void *, int, size_t);
Kernel llmcpu_q4raw4_512;
Kernel llmcpu_q4raw4_prefetch_t0_2, llmcpu_q4raw4_prefetch_t0_4, llmcpu_q4raw4_prefetch_t0_6;
Kernel llmcpu_q4raw4_prefetch_t1_2, llmcpu_q4raw4_prefetch_t1_4, llmcpu_q4raw4_prefetch_t1_6;
}

namespace {
struct Arm { const char *name; Kernel *kernel; };
constexpr Arm arms[] = {
    {"baseline",llmcpu_q4raw4_512},
    {"t0_2",llmcpu_q4raw4_prefetch_t0_2}, {"t0_4",llmcpu_q4raw4_prefetch_t0_4},
    {"t0_6",llmcpu_q4raw4_prefetch_t0_6}, {"t1_2",llmcpu_q4raw4_prefetch_t1_2},
    {"t1_4",llmcpu_q4raw4_prefetch_t1_4}, {"t1_6",llmcpu_q4raw4_prefetch_t1_6},
};

void require(bool ok, const char *why) {
    if (ok) return;
    std::fprintf(stderr, "FAIL %s\n",why);
    std::exit(1);
}

struct Buffer {
    unsigned char *base, *p;
    size_t bytes;
    const size_t page = size_t(sysconf(_SC_PAGESIZE));
    explicit Buffer(size_t n) {
        bytes = (2+(n+page-1)/page)*page;
        base = static_cast<unsigned char *>(mmap(nullptr, bytes, PROT_NONE,
                MAP_PRIVATE|MAP_ANONYMOUS, -1, 0));
        require(base!=MAP_FAILED && !mprotect(base+page,bytes-2*page,PROT_READ|PROT_WRITE),"guard pages");
        p = base+bytes-page-n;
    }
    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;
    ~Buffer() { munmap(base,bytes); }
    void seal() { require(!mprotect(base+page,bytes-2*page,PROT_READ),"seal"); }
};

// Fill valid block scales and compute each signed Q8_K sum from its sixteen bytes.
void generate(int blocks, size_t rows, unsigned char *w, unsigned char *x) {
    uint32_t seed = 0x98276bd5;
    auto next = [&] {
        seed ^= seed<<13;
        seed ^= seed>>17;
        seed ^= seed<<5;
        return seed;
    };
    for (int b=0; b<blocks; ++b, x+=292) {
        const float scale = (next()&1) ? 0.0123f : -0.0123f;
        std::memcpy(x,&scale,4);
        for (int i=0; i<16; ++i) {
            int16_t sum=0;
            for (int j=0; j<16; ++j) {
                const int value = int(next()&255)-128;
                x[4+i*16+j] = static_cast<unsigned char>(value);
                sum += value;
            }
            std::memcpy(x+260+2*i,&sum,2);
        }
    }
    for (size_t b=0; b<rows*blocks; ++b, w+=144) {
        const uint16_t scales[] = {uint16_t(0x1100+(next()&8191)),uint16_t(0x1800+(next()&2047))};
        std::memcpy(w,scales,4);
        for (int j=4; j<144; j+=4) {
            const uint32_t value = next();
            std::memcpy(w+j,&value,4);
        }
    }
}

using Clock = unsigned long long;
Clock now() {
    timespec ts;
    require(!clock_gettime(CLOCK_MONOTONIC_RAW,&ts),"monotonic clock");
    return Clock(ts.tv_sec)*1000000000+ts.tv_nsec;
}

void sweep(int k, int strip, bool hot, bool timing) {
    const int blocks=k/256;
    const size_t stride=blocks*144, group=strip*stride;
    const int work=int(((128u<<20)+group-1)/group);
    const int strips=hot ? 1 : work, passes=hot ? work : 1;
    const size_t rows=size_t(strips)*strip;
    Buffer weight(rows*stride), input(blocks*292), panel(blocks*288), output(rows*sizeof(float));
    float *out=::new (output.p) float[rows];
    generate(blocks,rows,weight.p,input.p);
    weight.seal();
    input.seal();
    llmcpu_q4raw_prep_512(blocks,panel.p,input.p);
    panel.seal();

    std::vector<float> ref(rows);
    for (size_t i=0; i<rows; ++i) {
        llmcpu_q4raw_prepared_512(blocks,&ref[i],weight.p+i*stride,panel.p);
        require(std::isfinite(ref[i]),"nonfinite reference");
    }
    auto run = [&](const Arm &arm) {
        for (int pass=0; pass<passes; ++pass)
            for (int i=0; i<strips; ++i)
                arm.kernel(blocks,out+i*strip,weight.p+i*group,panel.p,strip,stride);
    };
    auto verify = [&] { require(!std::memcmp(out,ref.data(),rows*sizeof(float)),"changed FP32 output"); };
    for (auto arm : arms) {
        std::memset(out,0xff,rows*sizeof(float));
        run(arm);
        verify();
    }
    if (!timing) return;
    // Odd-size Williams design. Every arm appears twice in every position,
    // and every ordered pair of distinct neighbors occurs twice.
    constexpr int order[] = {0,1,6,2,5,3,4};
    for (int r=0; r<14; ++r) for (int s=0; s<7; ++s) {
        const Arm &arm=arms[(order[r<7 ? s : 6-s]+r)%7];
        std::memset(out,0xff,rows*sizeof(float));
        const Clock start=now();
        run(arm);
        const Clock end=now();
        verify();
        require(end>start,"clock interval");
        std::printf("%d\t%d\t%d\t%d\t%d\t%d\t%s\t%llu\n",
                    k,strip,strips,passes,r,s,arm.name,end-start);
    }
}
} // namespace

int main(int argc,char **argv) {
    const bool timing = argc==2 && !std::strcmp(argv[1],"--time");
    require(timing || (argc==2 && !std::strcmp(argv[1],"--check")),"use --check or --time");
    require(__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq") &&
            __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl") &&
            __builtin_cpu_supports("avx512vnni") && __builtin_cpu_supports("avx2") &&
            __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c"),"AVX-512 VNNI required");
    cpu_set_t cpus;
    require(!sched_getaffinity(0,sizeof cpus,&cpus) && CPU_COUNT(&cpus)==1,"pin to a single CPU");
    for (int k : {1536,2560,8960,9728}) sweep(k,128,false,timing);
    sweep(2560,3072,false,timing);
    sweep(9728,852,false,timing);
    sweep(2560,128,true,timing);
    if (!timing) std::puts("PASS");
}
