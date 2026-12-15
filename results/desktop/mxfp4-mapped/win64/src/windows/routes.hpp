#pragma once
#include <cstddef>
#include <cstdint>

struct ggml_tensor;
using llmcpu_hint_fn = void (*)(const ggml_tensor *, const int64_t *, int, const ggml_tensor *);
extern "C" void llmcpu_set_hint(llmcpu_hint_fn);
extern "C" void llmcpu_hint(const ggml_tensor *, const int64_t *, int, const ggml_tensor *);

// The two destination rows can be arbitrarily far apart. Keep the scratch
// private to the caller, with no heap allocation in the expert loop.
struct llmcpu_pair {
    float * out[2];
    float sums[32];
};
static_assert(offsetof(llmcpu_pair, sums) == 16, "assembly scratch offset");
struct alignas(32) llmcpu_header {
    unsigned char expanded[448];
};
static_assert(sizeof(llmcpu_header) == 448);

struct alignas(32) llmcpu_four {
    const void * input[4];
    float * out[4];
    int32_t integer[64];
    float sums[64];
    const llmcpu_header * first;
    const llmcpu_header * end;
};
static_assert(offsetof(llmcpu_four, out) == 32 && offsetof(llmcpu_four, integer) == 64 &&
              offsetof(llmcpu_four, sums) == 320 && offsetof(llmcpu_four, first) == 576 &&
              offsetof(llmcpu_four, end) == 584);

extern "C" bool llmcpu_use_routed();
extern "C" int llmcpu_route_size(int64_t tokens);
extern "C" bool llmcpu_stable(int64_t tokens, int kind);
extern "C" int llmcpu_route_slab();
extern "C" bool llmcpu_balance_experts();

// Keep the long runs off the tail of the shared queue. Each worker can
// derive the same stable order from the published router counts. This
// avoids changing ggml scratch sizes or adding a synchronization point.
inline int llmcpu_expert_order(int * order, const int64_t * counts, int n) {
    int buckets[8]{};
    auto bucket = [](int64_t count) {
        return count >= 64 ? 0 : count >= 32 ? 1 : count >= 16 ? 2 :
               count >= 8 ? 3 : count >= 4 ? 4 : count >= 2 ? 5 : count == 1 ? 6 : 7;
    };
    for (int i=0; i<n; ++i) ++buckets[bucket(counts[i])];
    int offset = 0;
    for (auto &entry : buckets) {
        const int size = entry;
        entry = offset;
        offset += size;
    }
    const int active = buckets[7];
    for (int i=0; i<n; ++i) order[buckets[bucket(counts[i])]++] = i;
    return active;
}
extern "C" bool llmcpu_use_route3();
extern "C" bool llmcpu_use_route4();
extern "C" bool llmcpu_use_min4();
extern "C" void llmcpu_q4k_min4(int, llmcpu_four *, const void *);
extern "C" void llmcpu_q4k_min4_prepared(int, llmcpu_four *, const void *);
extern "C" void llmcpu_q4k_route3(int, llmcpu_four *, const void *);
extern "C" void llmcpu_q4k_route4(int, llmcpu_four *, const void *);
extern "C" void llmcpu_q4k_route4_prepared(int, llmcpu_four *, const void *);
extern "C" void llmcpu_q4k_headers(int, llmcpu_header *, const void *);
const llmcpu_header * llmcpu_prepare_headers(const void *, int, int, size_t, int, bool);
extern "C" void llmcpu_q4k_routed(int, llmcpu_pair *, const void *, const void *, int, const void *);

using llmcpu_route_fn = void(int, llmcpu_four *, const void *);
// A null function selects the original multi-tile, two-input kernel.
llmcpu_route_fn * llmcpu_route_kernel(int count, bool prepared, bool fold);

// 'rows' is the original ggml router's list of (expert slot, token) pairs.
// This is called only for a Q4_Kx8 tensor. Return the first leftover row
// so ggml can send an odd tail through the single-vector path.
template<class Row>
int llmcpu_routed(const Row * rows, int64_t count, int64_t width, int64_t first, int64_t end,
                  const char * weights, size_t weight_stride, const char * input, int64_t inputs,
                  size_t input_slot, size_t input_token, void * dst, size_t out_slot, size_t out_token) {
    if (!llmcpu_use_routed() || width <= 0 || width > INT32_MAX || width % 256 ||
        first % 8 || end % 8 || end <= first || end > INT32_MAX || count > INT32_MAX) return 0;
    const int grouped = count >= 4 && llmcpu_use_route4() ? int(count) & ~3 : 0;
    const bool fold = grouped && llmcpu_use_min4();
    // Three routed tokens can share a weight load too. Never replicate the
    // last input or give the kernel a fourth destination to overwrite.
    const bool triple = count-grouped == 3 && llmcpu_use_route3();
    const int handled = triple ? int(count) : int(count) & ~1;
    // The work queue partitions experts across cores. Inside a job we
    // can revisit an L1-sized strip for several distinct input pairs.
    const int strip = handled > 2 ? llmcpu_route_slab() : 0;
    const int64_t step = strip ? strip : end-first;
    for (int64_t start = first; start < end; start += step) {
        const int tiles = int((end-start < step ? end-start : step)/8);
        const int blocks = int(width/256);
        const auto headers = grouped < 8 ? nullptr : llmcpu_prepare_headers(
                weights + start*weight_stride, blocks, tiles, weight_stride, grouped, true);
        for (int i = 0; i < handled;) {
            llmcpu_four group;
            const int n = i < grouped ? 4 : triple ? 3 : 2;
            for (int j = 0; j < n; ++j) {
                const auto & r = rows[i+j];
                group.input[j] = input + (r.i1 % inputs)*input_slot + r.i2*input_token;
                auto out = static_cast<char *>(dst) + r.i1*out_slot + r.i2*out_token;
                group.out[j] = reinterpret_cast<float *>(out) + start;
            }
            if (auto kernel = llmcpu_route_kernel(n, headers != nullptr, fold)) {
                for (int tile = 0; tile < tiles; ++tile) {
                    if (headers && n == 4) {
                        group.first = headers+blocks*tile;
                        group.end = group.first+blocks;
                    }
                    kernel(blocks, &group, weights + (start+tile*8)*weight_stride);
                    for (int j = 0; j < n; ++j) group.out[j] += 8;
                }
            } else {
                alignas(32) llmcpu_pair pair;
                pair.out[0] = group.out[0];
                pair.out[1] = group.out[1];
                llmcpu_q4k_routed(blocks, &pair, weights + start*weight_stride,
                                  group.input[0], tiles, group.input[1]);
            }
            i += n;
        }
    }
    return handled;
}

// Row-major Q8_0 queries arrive already quantized in expert-slot order.
// MXFP4 packs eight rows and 32 weights per block. Every token still
// receives its own GEMV accumulation in exactly that order.
llmcpu_route_fn * llmcpu_mx_route_kernel(int count);

struct llmcpu_row;
bool llmcpu_mx_mapped(const ggml_tensor *, bool, bool, int);
void llmcpu_mx_mapped_product(const char *, int, const llmcpu_row *, int);

// Independent controls for activation conversion and output row tickets.
// A zero grain retains the ordinary static split across workers.
struct llmcpu_mx_schedule {
    bool quantize_tokens;
    int grain;
};
llmcpu_mx_schedule llmcpu_mx_prefill(int64_t tokens, int64_t slots, int64_t rows,
                                      int experts, int workers, bool mapped);

template<class Row>
int llmcpu_mx_routed(const Row * rows, int64_t count, int64_t width, int64_t first, int64_t end,
                     const char * weights, size_t weight_stride, const char * input, int64_t inputs,
                     size_t input_slot, size_t input_token, void * dst, size_t out_slot, size_t out_token) {
    if (count<2 || count>INT32_MAX || width<32 || width>INT32_MAX || width%32 || first<0 ||
        first%8 || end%8 || end<=first || end>INT32_MAX || inputs<=0 ||
        weight_stride!=size_t(width/32)*17) return 0;
    int done=0;
    while (count-done>=2) {
        const int left=int(count)-done;
        // Five queries split 3 + 2 to avoid a separate GEMV pass.
        const int n=left==5 || left==3 ? 3 : left==2 ? 2 : 4;
        const auto kernel=llmcpu_mx_route_kernel(n);
        if (!kernel) break;
        llmcpu_four batch;
        for (int j=0; j<n; ++j) {
            const auto & r=rows[done+j];
            batch.input[j]=input+(r.i1%inputs)*input_slot+r.i2*input_token;
            batch.out[j]=reinterpret_cast<float *>(static_cast<char *>(dst)+r.i1*out_slot+r.i2*out_token)+first;
        }
        for (auto i=first; i<end; i+=8) {
            kernel(int(width/32),&batch,weights+i*weight_stride);
            for (int j=0; j<n; ++j) batch.out[j]+=8;
        }
        done+=n;
    }
    return done;
}
