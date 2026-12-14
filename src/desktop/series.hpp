#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

extern "C" int llmcpu_period(int length, const int32_t * start);

namespace llmcpu {

// Only the vocabulary is shared across requests. A row number may occupy
// one ID, several digits, or a mix of both. Record the model's own encoding.
class DecimalTokens {
    struct Field {
        int32_t value;
        int digits; // 0 for an ordinary token, > 6 for an oversized integer
    };
    static constexpr int powers[] = {1, 10, 100, 1000, 10000, 100000, 1000000};
    std::vector<Field> decode;
    std::array<std::array<int32_t, 1000>, 3> encode;

    bool append(std::vector<int32_t> & out, int value, int width, size_t limit) const {
        if (value < 0 || value >= powers[6]) return false;
        while (value >= powers[width]) ++width;
        while (width && out.size() < limit) {
            int part = std::min(width, 3);
            int32_t token;
            for (;;) {
                token = encode[part-1][value / powers[width-part]];
                if (token >= 0) break;
                if (!--part) return false;
            }
            out.push_back(token);
            width -= part;
            value %= powers[width];
        }
        return out.size() < limit;
    }

    // Test four aligned copies, grouping an entire decimal field into
    // a single value even across a change in token or digit count. The
    // newest row may end at any offset inside a logical record.
    static constexpr size_t window = 768, max_period = 128;
    std::vector<int32_t> continue_sequence(const Field * seq, size_t size, size_t limit) const {
        int32_t encoded[window];
        size_t first = 0;
        for (size_t i=0; i<size; ++i) {
            if (seq[i].digits>6) first=i+1;
            encoded[i]=seq[i].digits ? seq[i].value : ~seq[i].value;
        }
        const size_t last=std::min(max_period,(size-first)/4);
        for (size_t p=2; p<=last; ++p) {
            const int degree=llmcpu_period(int(p),encoded+size-4*p);
            if (!degree) continue;
            static const bool trace = std::getenv("LLMCPU_TRACE")!=nullptr;
            if (trace) std::fprintf(stderr,"llmcpu finite differences AVX2 %d %zu\n",degree,p);
            std::vector<int32_t> out;
            out.reserve(std::min<size_t>(limit,255));
            // Bound speculative work even for callers outside the launcher.
            for (int64_t j=1; j<=128 && out.size()<limit; ++j) {
                for (size_t i=size-p; i<size && out.size()<limit; ++i) {
                    const auto & a=seq[i];
                    if (!a.digits) {
                        out.push_back(a.value);
                        continue;
                    }
                    const int d=a.value-seq[i-p].value;
                    const int second=degree==2 ? d-(seq[i-p].value-seq[i-2*p].value) : 0;
                    const int64_t next=a.value+j*d+(j*(j+1)/2)*second;
                    if (next<0 || next>=powers[6]) return out;
                    const int width=a.value<powers[a.digits-1] ? a.digits : 1;
                    if (!append(out,int(next),width,limit)) return out;
                }
            }
            return out;
        }
        return {};
    }

public:
    explicit DecimalTokens(size_t vocab = 0) : decode(vocab) {
        for (auto & row : encode) row.fill(-1);
    }

    void add(int32_t token, int number, int width) {
        if (size_t(token) >= decode.size() || width < 1 || width > 3 ||
            number < 0 || number >= powers[width]) return;
        decode[token] = {number, width};
        encode[width-1][number] = token;
    }

    // Look for three aligned repetitions, including the sampled token.
    // Every ordinary token must agree. A numerical field must stay fixed or
    // move by a constant delta. Never carry forward any unverified history.
    std::vector<int32_t> propose(const int32_t * ids, size_t n, int32_t last,
                                 size_t minimum, size_t limit, bool extrapolate=false) const {
        const size_t first = std::max<size_t>(8, minimum);
        if (decode.empty() || !limit || first > max_period || n+1 < (extrapolate ? 8 : 3*first)) return {};
        Field seq[window];
        size_t size = 0;
        unsigned numbers = 0;
        for (size_t i = n+1-std::min(window, n+1); i <= n; ++i) {
            const int32_t token = i == n ? last : ids[i];
            if (size_t(token) >= decode.size()) return {};
            const Field f = decode[token];
            if (!f.digits) {
                seq[size++] = {token, 0};
            } else if (size && seq[size-1].digits) {
                auto & prev = seq[size-1];
                prev.digits += f.digits;
                if (prev.digits <= 6) prev.value = prev.value*powers[f.digits] + f.value;
            } else {
                seq[size++] = f;
                ++numbers;
            }
        }
        if (numbers < 3) return {};
        if (extrapolate && numbers >= 4) {
            auto longer = continue_sequence(seq,size,limit);
            if (!longer.empty()) return longer;
        }
        // A complete period can end at the sample itself or in the
        // source, just before an instruction/answer boundary. In the
        // latter case require a new, advancing field in the last four
        // items. Never use the instruction alone as a continuation.
        auto fits = [&](size_t end, size_t p, bool gap) {
            int shift = 0;
            bool changed = false;
            for (size_t i = end; i-- > end-p;) {
                const auto & a = seq[i], & b = seq[i-p], & c = seq[i-2*p];
                int delta = 0;
                if (!a.digits) {
                    if (b.digits || c.digits || a.value != b.value || a.value != c.value) return -1;
                } else {
                    if (!b.digits || !c.digits || std::max({a.digits, b.digits, c.digits}) > 6 ||
                        a.value-b.value != b.value-c.value) return -1;
                    delta = a.value-b.value;
                    changed |= delta != 0;
                }
                if (gap && i+4 >= end) {
                    const auto & z = seq[size-end+i];
                    if (!!z.digits != !!a.digits || z.digits > 6) return -1;
                    if (!delta) {
                        if (z.value != a.value || z.digits != a.digits) return -1;
                    } else {
                        int advance = (z.value-a.value)/delta;
                        if (advance < 1 || advance > 3 || (shift && shift != advance) ||
                            z.value != a.value + advance*delta) return -1;
                        shift = advance;
                    }
                    if (i+4 == end && !shift) return -1;
                }
            }
            return changed ? shift : -1;
        };
        auto extend = [&](size_t end, size_t p, int shift) {
            std::vector<int32_t> out;
            out.reserve(std::min(limit, 2*p));
            for (int step = shift+1; step <= shift+2; ++step) {
                for (size_t i = end-p; i < end && out.size() < limit; ++i) {
                    const auto & a = seq[i];
                    if (!a.digits) {
                        out.push_back(a.value);
                    } else {
                        int next = a.value + step*(a.value - seq[i-p].value);
                        int width = a.value < powers[a.digits-1] ? a.digits : 1;
                        if (!append(out, next, width, limit)) return out;
                    }
                }
            }
            return out;
        };
        for (size_t p = first; p <= std::min(max_period, size/3); ++p)
            if (fits(size, p, false) == 0) return extend(size, p, 0);
        if (size < 3*first+4) return {};
        bool have_number = false;
        for (size_t i = size-4; i < size; ++i) have_number |= seq[i].digits != 0;
        if (!have_number) return {};
        // Bound the extra search even for degenerate, repetitive input.
        size_t budget = 4096;
        for (size_t end = size-4; end >= 3*first; --end) {
            const auto & a = seq[end-1], & z = seq[size-1];
            if (!!z.digits != !!a.digits || (!a.digits && a.value != z.value)) continue;
            for (size_t p = first; p <= std::min(max_period, end/3); ++p) {
                if (!budget--) return {};
                int shift = fits(end, p, true);
                if (shift > 0) return extend(end, p, shift);
            }
        }
        return {};
    }
};
} // namespace llmcpu
