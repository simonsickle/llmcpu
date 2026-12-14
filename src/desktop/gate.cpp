#include "gate.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <system_error>
#include <thread>

extern "C" {
bool llmcpu_use_f32();
void llmcpu_gate8(int, float *, const float *, const uint32_t *, uint8_t *);
}

namespace {
// Below 2^-12 and at or above 10, retain the scalar path, including
// signed zeros, subnormals, infinities and NaNs. No inference sample is
// used to construct this index. The domain is the complete FP32 interval.
constexpr uint32_t first=0x39800000, end=0x41200000, batch=1024;
constexpr int workers=8;
static_assert((end-first)%batch==0);
using Filter=std::array<uint32_t,4096>;

struct alignas(64) Part {
    Filter bits{};
    uint32_t differences=0;
};

struct Index {
    alignas(64) Filter bits{};
    bool ready=false;

    Index() {
        using Clock=std::chrono::steady_clock;
        const auto start=Clock::now();
        std::atomic<uint32_t> next{first};
        std::atomic<bool> failed{false};
        std::array<Part,workers> result{};
        auto check = [&](int id) {
            auto & part=result[id];
            alignas(64) float x[batch], y[batch];
            uint8_t masks[batch/8];
            while (!failed.load(std::memory_order_relaxed)) {
                const auto pos=next.fetch_add(batch,std::memory_order_relaxed);
                if (pos>=end) break;
                for (uint32_t j=0; j<batch; ++j) {
                    const auto word=pos+j;
                    std::memcpy(x+j,&word,4);
                }
                // bits remains empty until every worker has joined.
                llmcpu_gate8(batch/8,y,x,bits.data(),masks);
                for (uint32_t j=0; j<batch; ++j) {
                    // The candidate kernel evaluates the magnitude and
                    // restores the sign with XOR. Compare both signs
                    // independently to the exact library used by ggml.
                    if (y[j]==tanhf(x[j]) && -y[j]==tanhf(-x[j])) continue;
                    // The fast branch through 1.0 skips the filter. If
                    // this library uses another formula, keep tanhf.
                    if (pos+j<=0x3f800000) {
                        failed.store(true,std::memory_order_relaxed);
                        return;
                    }
                    const uint32_t key=((pos+j)*0x9e3779b1u)>>15;
                    part.bits[key>>5] |= 1u<<(key&31);
                    ++part.differences;
                }
            }
        };
        std::array<std::thread,workers-1> threads;
        try {
            for (int i=1; i<workers; ++i) threads[i-1]=std::thread(check,i);
        } catch (const std::system_error &) {
            // Any workers already created and this caller can finish.
        }
        check(0);
        for (auto & t : threads) if (t.joinable()) t.join();
        uint32_t count=0;
        for (const auto & part : result) {
            count+=part.differences;
            for (size_t i=0; i<bits.size(); ++i) bits[i]|=part.bits[i];
        }
        // A different library may fill this small index. Prefer scalar
        // math when collisions would cause frequent fallbacks.
        ready=!failed.load() && count<=32768;
        if (std::getenv("LLMCPU_TRACE")) {
            const auto ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
            std::fprintf(stderr,"llmcpu gate index %s %u exceptions %.3f ms\n",
                         ready ? "ready" : "disabled",count,ms);
        }
    }
};

const Index & index() {
    static const Index lookup;
    return lookup;
}

bool nearest() {
    return (_mm_getcsr() & _MM_ROUND_MASK)==_MM_ROUND_NEAREST;
}

unsigned first_bit(uint32_t value) {
#ifdef _MSC_VER
    unsigned long bit;
    _BitScanForward(&bit,value);
    return unsigned(bit);
#else
    return unsigned(__builtin_ctz(value));
#endif
}
} // namespace

bool llmcpu_gate_ready() {
    return llmcpu_use_f32() && nearest() && index().ready;
}

void llmcpu_gate_values(int n, float * output, const float * input) {
    if (n<8 || n>128 || n%8 || !llmcpu_gate_ready()) {
        for (int i=0; i<n; ++i) output[i]=tanhf(input[i]);
        return;
    }
    uint32_t flags[4]{};
    llmcpu_gate8(n/8,output,input,index().bits.data(),reinterpret_cast<uint8_t *>(flags));
    // A collision only causes an extra exact evaluation. All reference
    // calls use the untouched original input, never a candidate output.
    for (int i=0; i<n; i+=32) {
        for (auto mask=flags[i/32]; mask; mask&=mask-1) {
            const int j=i+int(first_bit(mask));
            output[j]=tanhf(input[j]);
        }
    }
}
