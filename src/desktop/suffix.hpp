#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

extern "C" size_t llmcpu_previous(const int32_t * ids, size_t n, int32_t last);

namespace llmcpu {
struct Match {
    size_t start = 0, count = 0;
};

// The sampled token is separate from ggml's committed prompt. Find a prior
// occurrence of the longest matching suffix and borrow only existing IDs.
// Very short matches spend less time verifying potentially wrong guesses.
// This never selects an output token or reads another user's history.
inline Match continuation(const int32_t * ids, size_t n, int32_t last,
                          size_t minimum, size_t limit) {
    if (!minimum || n < minimum || !limit) return {};
    // One more matching ID licenses two more proposed IDs. A fixed
    // 32-token search silently capped long drafts at 53 with minimum=6.
    // Compare only as far as the proposal can grow, up to the largest
    // single-page verification group supported by the launcher.
    const size_t reach = limit > 31 ? std::min<size_t>(limit,255)/2 : 0;
    const size_t cap = std::max<size_t>(minimum + reach, 32);
    size_t best = minimum - 1;
    Match result;
    // Leave at least one following token. Search newest first, including
    // matches starting at index zero. Stop when nobody can beat the best.
    size_t end = n - 1;
    while (end > best) {
        const size_t next = llmcpu_previous(ids, end, last);
        if (next <= best) break;
        size_t length = 1;
        while (length < next && length < cap && ids[next-1-length] == ids[n-length])
            ++length;
        if (length > best) {
            best = length;
            const size_t budget = 1 + 2 * (length - minimum);
            result = {next, std::min({limit, budget, n - next})};
            if (length == cap) break;
        }
        end = next - 1;
    }
    return result;
}

// A changed identifier can invalidate an exact suffix. Find the longer
// match immediately before a small edit. For unequal lengths require two
// additional matching tokens after it to determine the new alignment.
inline Match resume_after_edit(const int32_t * ids, size_t n, int32_t last, Match exact,
                               size_t minimum, size_t limit) {
    if (exact.count >= 3 || !minimum || !limit || n <= minimum) return exact;
    auto token = [&](size_t i) { return i == n ? last : ids[i]; };
    constexpr size_t max_gap = 4;
    const size_t search = std::min({n-minimum, minimum+max_gap, size_t(12)});
    for (size_t gap = 1; gap <= search; ++gap) {
        const size_t anchor = n-gap;
        const auto prior = continuation(ids, anchor, ids[anchor], minimum, limit);
        if (!prior.count || ids[prior.start] == token(anchor+1)) continue;
        for (size_t received = 1; received <= std::min(gap, max_gap); ++received) {
            const size_t tail = gap-received;
            for (size_t replaced = 1; replaced <= max_gap; ++replaced) {
                if (tail < 2 && (received != 1 || replaced != 1)) continue;
                const size_t start = prior.start+replaced+tail;
                if (start >= n || n-start < 16) continue;
                size_t m = 0;
                while (m < tail && ids[start-1-m] == token(n-m)) ++m;
                if (m == tail) return {start, std::min({limit, n-start, 2*minimum})};
            }
        }
    }
    return exact;
}

// Align at most 512 source tokens against committed output. A phrase
// replacement can change token count even for a one-word rename. At a
// mismatch, find the shortest pair of gaps that rejoins matching text.
// Require at least two supported edits and no unchanged or conflicting
// example of that phrase. Store offsets into this request only.
inline std::vector<int32_t> edit_proposals(const int32_t * ids, size_t n, Match match, size_t limit) {
    if (match.start >= n || !match.count || !limit) return {};
    const size_t end = match.start;
    const size_t distance = n-end+1; // the newest sample is separate
    auto original = [&] {
        return std::vector<int32_t>(ids+end, ids+end+std::min({limit, n-end, match.count}));
    };
    if (end < 16 || distance < 16) return original();
    struct Replacement {
        size_t from, len, to, count, uses;
    };
    Replacement candidates[8];
    size_t size = 0;
    const size_t floor = end-std::min<size_t>({512, end, distance});
    constexpr size_t span = 5, anchor = 3;
    auto equal = [&](size_t a, size_t b, size_t len) {
        return std::equal(ids+a, ids+a+len, ids+b);
    };
    size_t x = end-1, y = n, tail = 1;
    while (x > floor && y > end) {
        if (ids[x-1] == ids[y-1]) {
            --x;
            --y;
            ++tail;
            continue;
        }
        size_t best = 2*span+1, src = 0, dst = 0;
        for (size_t a = 0; a <= span && a+anchor <= x-floor && a < best; ++a) {
            for (size_t b = 0; b <= span && b+anchor <= y-end && a+b < best; ++b) {
                if (a+b && equal(x-a-anchor, y-b-anchor, anchor)) {
                    best = a+b;
                    src = a;
                    dst = b;
                    break;
                }
            }
        }
        if (best > 2*span) break;
        x -= src;
        y -= dst;
        if (src && tail >= (src == 1 && dst == 1 ? 2u : anchor)) {
            size_t j = 0;
            while (j < size && (candidates[j].len != src || !equal(x, candidates[j].from, src))) ++j;
            if (j == size && j < 8) candidates[size++] = {x, src, y, dst, 0};
            if (j < size && candidates[j].count == dst && equal(y, candidates[j].to, dst))
                ++candidates[j].uses;
        }
        tail = 0;
    }
    size_t verified = 0;
    for (size_t j = 0; j < size; ++j) {
        auto & r = candidates[j];
        if (r.uses < 2) continue;
        size_t seen = 0;
        for (size_t i = x; i+r.len <= end; ++i) seen += equal(i, r.from, r.len);
        if (seen == r.uses) candidates[verified++] = r;
    }
    if (!verified) return original();
    std::vector<int32_t> out;
    out.reserve(limit);
    const size_t stop = end+std::min(n-end, 2*limit);
    for (size_t i = end; i < stop && out.size() < limit;) {
        size_t j = 0;
        for (; j < verified; ++j) {
            const auto & r = candidates[j];
            if (r.len > n-i || !equal(i, r.from, r.len)) continue;
            i += r.len;
            const size_t count = std::min(r.count, limit-out.size());
            out.insert(out.end(), ids+r.to, ids+r.to+count);
            break;
        }
        if (j == verified) out.push_back(ids[i++]);
    }
    return out;
}
} // namespace llmcpu
