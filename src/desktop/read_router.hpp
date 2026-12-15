#pragma once

#include "cpu.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <vector>

#ifndef LLMCPU_TEST_AVX2_ONLY
extern "C" int llmcpu_read_quant512(int, int8_t *, const float *);
extern "C" void llmcpu_read_dots512(int, int32_t *, const uint8_t *, const int8_t *, int);
#endif

namespace llmcpu {

// Guesses control optional I/O only. Never substitute these scores for
// the model's gate or share mutable activation scratch between callers.
class ReadRouter {
    static constexpr size_t max_width = 8192, max_experts = 1024;
    std::vector<uint8_t> codes;
    std::vector<float> scales;
    size_t columns = 0;

    static float peak(const float * p, size_t n) {
        float a = 0;
        for (size_t i=0; i<n; ++i) {
            if (!std::isfinite(p[i])) return -1;
            a = std::max(a,std::abs(p[i]));
        }
        return a;
    }
    // Every 64 bytes hold four weights for each of sixteen experts.
    // A broadcast of four activation bytes advances all sixteen dots.
    size_t offset(size_t expert, size_t col) const {
        return (expert/16)*16*columns + (col/4)*64 + (expert%16)*4 + col%4;
    }

public:
    size_t width() const { return scales.empty() || codes.empty() ? 0 : columns; }

    bool prepare(const float * w, size_t width, size_t experts) {
        columns = 0;
        if (!w || !width || width > max_width || width%64 || !experts || experts > max_experts)
            return false;
        try {
            scales.resize(experts);
            codes.resize(((experts+15)/16)*16*width);
        } catch (const std::bad_alloc &) {
            return false;
        }
        columns = width;
        for (size_t e=0; e<experts; ++e, w+=width) {
            scales[e] = peak(w,width);
            if (scales[e] < 0) {
                columns = 0;
                return false;
            }
            const double scale = scales[e] ? 127.0/scales[e] : 0;
            for (size_t i=0; i<width; ++i)
                codes[offset(e,i)] = uint8_t(128 + int(std::round(scale*w[i])));
        }
        return true;
    }

    int guess(const float * x, const uint8_t * seen=nullptr, size_t limit=1) const {
        if (!width() || !x) return -1;
        alignas(64) int8_t input[max_width];
        alignas(64) int32_t dot[max_experts];
        int sum;
#ifndef LLMCPU_TEST_AVX2_ONLY
        if (llmcpu_avx512()) {
            sum = llmcpu_read_quant512(int(columns),input,x);
            if (sum == INT32_MIN) return -1;
            llmcpu_read_dots512(int(columns),dot,codes.data(),input,int((scales.size()+15)/16));
        } else
#endif
        {
            const float a = peak(x,columns);
            if (a < std::numeric_limits<float>::min()) return -1;
            sum = 0;
            for (size_t i=0; i<columns; ++i) {
                const float q = 127.f*(x[i]/a);
                input[i] = int8_t(q+std::copysign(.5f,q));
                sum += input[i];
            }
            const auto * w = codes.data();
            for (size_t e=0; e<scales.size(); e+=16) {
                std::fill_n(dot+e,16,0);
                for (size_t i=0; i<columns; i+=4, w+=64)
                    for (int r=0; r<16; ++r)
                        for (int j=0; j<4; ++j)
                            dot[e+r] += w[4*r+j]*input[i+j];
            }
        }
        // 8192 * 255 * 127 fits in int32. The activation scale is
        // positive and common to every row, so omit it when ranking.
        double best = -std::numeric_limits<double>::infinity();
        int id = -1;
        for (size_t e=0; e<scales.size(); ++e) {
            if (seen && seen[e]) continue;
            const double score = double(dot[e]-128*sum)*scales[e];
            if (score > best) { best = score; id = int(e); }
        }
        // A visited expert is likely resident. Try the best new one
        // only if it ranks among this token's expected active experts.
        if (seen && id>=0) {
            if (!limit) return -1;
            size_t rank=1;
            for (size_t e=0; e<scales.size(); ++e) if (seen[e]) {
                const double score=double(dot[e]-128*sum)*scales[e];
                if ((score>best || (score==best && int(e)<id)) && ++rank>limit) return -1;
            }
        }
        return id;
    }
};

} // namespace llmcpu
