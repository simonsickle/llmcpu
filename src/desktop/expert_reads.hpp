#pragma once
#include "read_router.hpp"
// Optional read-ahead for immutable, file-backed CPU_REPACK tensors.
// A new routing replaces the pending work. Inference always reads from
// the original mapping. Predictions never stall the compute barrier.
#include <algorithm>
#include <array>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace llmcpu {
struct ReadSpan {
    size_t offset, bytes;
};

// Stable for the lifetime of one mapping. The worker uses offsets only,
// never ggml objects or a pointer into a temporary routing tensor.
struct ReadLayer {
    std::vector<ReadSpan> projections;
    std::vector<uint8_t> streak;
    std::vector<uint8_t> visited;
    std::vector<unsigned> selected;
    ReadLayer * next = nullptr;
    bool repeated = false;
    ReadRouter gate;
    ReadLayer * following = nullptr; // adjacent numbered layer, in this pack only

    bool add(size_t pack, size_t offset, size_t stride, size_t experts) {
        if (!stride || offset >= pack || experts < 2 || experts > 1024 ||
            experts > (pack-offset)/stride || projections.size() >= 8 ||
            (!streak.empty() && streak.size()!=experts)) return false;
        streak.resize(experts);
        visited.resize(experts);
        selected.reserve(experts);
        projections.push_back({offset,stride});
        return true;
    }
};

struct ReadStats {
    uint64_t routes=0, replaced=0, predicted=0, matched=0;
    uint64_t selected_bytes=0, predicted_bytes=0, skipped_bytes=0;
    uint64_t router_forecasts=0, router_matches=0;
};

// The router can deliver several projections of the same selection.
// Generate work once for the first projection. Drain its selected experts
// first, then the rest of the layer. Speculation has a separate byte limit.
// A change of layer invalidates every unsent hint, including predictions.
class ExpertReads {
    static constexpr size_t chunk = 256u << 10;
    ReadLayer * current = nullptr;
    ReadLayer * predicted = nullptr;
    ReadLayer * deferred = nullptr;
    unsigned guess = 0, seen = 0;
    size_t first=0, plane=0, slot=0, progress=0, allowance=0;
    const int mode;
    static constexpr size_t budget=2*chunk;
public:
    ReadStats stats{};
    explicit ExpertReads(int lookahead): mode(lookahead) {}

    bool select(ReadLayer & layer, size_t projection, const int64_t * counts, size_t n, bool single=true) {
        if (n!=layer.streak.size() || !counts || projection>=layer.projections.size()) return false;
        const unsigned bit = 1u << projection;
        if (&layer==current && !(seen & bit)) {
            seen |= bit;
            return false;
        }
        if (current && (plane<current->projections.size() || allowance)) ++stats.replaced;
        if (predicted==&layer && counts[guess]>0) {
            ++stats.matched;
            if (mode>=2) ++stats.router_matches;
        }
        if (current) {
            current->repeated = current->next==&layer;
            current->next = &layer;
        }
        current=&layer;
        seen=bit;
        first=projection;
        plane=slot=progress=allowance=0;
        predicted=deferred=nullptr;
        ++stats.routes;
        layer.selected.clear();
        for (size_t i=0; i<n; ++i) if (counts[i]>0) {
            layer.selected.push_back(unsigned(i));
            layer.visited[i]=1;
            single = single && counts[i]==1;
        }
        // Learn a successor only after observing the same transition
        // twice. A prompt union is poor evidence for single-token routes.
        single = single && !layer.selected.empty() && layer.selected.size()<=32;
        for (size_t i=0; i<n; ++i)
            layer.streak[i] = single && counts[i]>0 ? uint8_t(std::min(255,layer.streak[i]+1)) : 0;
        if (mode>=2 && single) deferred=layer.following;
        if (mode==1 && single && layer.repeated && layer.next && layer.next!=current) {
            const auto & hits=layer.next->streak;
            const auto best=std::max_element(hits.begin(),hits.end());
            if (best!=hits.end() && *best>=2) {
                predicted=layer.next;
                guess=unsigned(best-hits.begin());
                allowance=budget;
                ++stats.predicted;
            }
        }
        return true;
    }

    // Called under the queue lock. Copying the input lets the graph
    // recycle src1 immediately. Only the I/O thread evaluates the gate.
    bool waiting() const { return deferred!=nullptr; }
    bool has_demand() const { return current && !current->selected.empty() && plane<current->projections.size(); }
    bool has_prediction() const { return waiting() || allowance; }
    size_t width() const { return deferred ? deferred->gate.width() : 0; }
    void cancel() { deferred=nullptr; }
    const ReadRouter & router() const { return deferred->gate; }
    size_t snapshot_visits(std::array<uint8_t,1024> & visits) const {
        if (mode!=3 || !deferred) return 0;
        std::copy(deferred->visited.begin(),deferred->visited.end(),visits.begin());
        return current->selected.size();
    }
    void predict(int id, uint64_t route) {
        if (route!=stats.routes || !deferred) return; // a new route won the race
        if (id>=0 && size_t(id)<deferred->streak.size()) {
            guess=unsigned(id);
            predicted=deferred;
            allowance=budget;
            ++stats.predicted;
            ++stats.router_forecasts;
        }
        deferred=nullptr;
    }

    bool take(ReadSpan & span, bool & speculative) {
        if (!current || current->selected.empty()) return false;
        speculative=plane>=current->projections.size();
        if (speculative && !allowance) return false;
        const auto & parts=speculative ? predicted->projections : current->projections;
        const size_t i=speculative ? plane-current->projections.size() : (first+plane)%parts.size();
        const unsigned expert=speculative ? guess : current->selected[slot];
        const auto & p=parts[i];
        const size_t bytes=std::min(p.bytes-progress, speculative ? std::min(allowance,chunk) : chunk);
        span={p.offset+expert*p.bytes+progress,bytes};
        if (speculative) allowance-=bytes;
        progress+=bytes;
        if (progress==p.bytes) {
            progress=0;
            if (speculative || ++slot==current->selected.size()) {
                slot=0;
                ++plane;
                if (speculative && i+1==parts.size()) allowance=0;
            }
        }
        return true;
    }
};

// One reader thread. Foreground demand requests may overlap a hint
// already submitted. No I/O, allocation or join inside the queue lock.
// The owner must stop the reader before releasing its mapping.
template<class Hint>
class ExpertReader {
    ExpertReads plan;
    Hint hint;
    std::mutex mutex;
    std::condition_variable changed;
    bool stopping=false, paused=false;
    uint64_t cold=0;
    std::array<float,8192> input;
    std::thread worker;

    void run() {
        std::array<float,8192> snapshot;
        std::array<uint8_t,1024> visits;
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            ReadSpan span{};
            bool speculative=false;
            changed.wait(lock,[&] { return stopping || (!paused && (plan.take(span,speculative) || plan.waiting())); });
            if (stopping) return;
            const auto route=plan.stats.routes;
            if (!span.bytes) {
                // Avoid loading a router on every warm layer. A recent
                // actual read hint is evidence that more pages may be cold.
                if (!cold || route-cold>2) {
                    plan.cancel();
                    continue;
                }
                const auto & gate=plan.router();
                std::copy_n(input.begin(),plan.width(),snapshot.begin());
                const auto limit=plan.snapshot_visits(visits);
                lock.unlock();
                const int guess=gate.guess(snapshot.data(),limit ? visits.data() : nullptr,limit);
                lock.lock();
                plan.predict(guess,route);
                continue;
            }
            lock.unlock();
            const bool submitted=hint(span);
            lock.lock();
            if (!submitted) plan.stats.skipped_bytes+=span.bytes;
            else if (speculative) plan.stats.predicted_bytes+=span.bytes;
            else {
                cold=std::max(cold,route);
                plan.stats.selected_bytes+=span.bytes;
            }
        }
    }
public:
    ExpertReader(int mode, Hint fn): plan(mode), hint(std::move(fn)), worker([this] { run(); }) {}
    ExpertReader(const ExpertReader &)=delete;
    ExpertReader & operator=(const ExpertReader &)=delete;
    ~ExpertReader() { stop(); }

    void select(ReadLayer & layer, size_t projection, const int64_t * counts, size_t n,
                const float * x=nullptr, size_t width=0, bool foreground=false, bool single=true) {
        std::unique_lock<std::mutex> lock(mutex);
        if (stopping || !plan.select(layer,projection,counts,n,single)) return;
        if (x && width && plan.width()==width && width<=input.size()) std::copy_n(x,width,input.begin());
        else plan.cancel();
        // File-backed loads can outrun a sleeping worker. On those
        // systems submit selected pieces before the compute barrier.
        paused=foreground;
        const auto route=plan.stats.routes;
        if (foreground) {
            while (plan.has_demand()) {
                ReadSpan span{};
                bool prediction=false;
                if (!plan.take(span,prediction)) break;
                lock.unlock();
                const bool submitted=hint(span);
                lock.lock();
                if (submitted) {
                    plan.stats.selected_bytes+=span.bytes;
                    cold=std::max(cold,route);
                } else plan.stats.skipped_bytes+=span.bytes;
                if (route!=plan.stats.routes || stopping) return;
            }
            paused=false;
            if (!plan.has_prediction()) return;
        }
        changed.notify_one();
    }
    ReadStats stop() {
        if (worker.joinable()) {
            {
                std::lock_guard<std::mutex> lock(mutex);
                stopping=true;
            }
            changed.notify_one();
            worker.join();
        }
        return plan.stats;
    }
};
} // namespace llmcpu
