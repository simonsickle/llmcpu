#pragma once
#include "ggml.h"

#ifdef __cplusplus
extern "C" {
#endif

struct llmcpu_row {
    const char * input;
    float * output;
};

// K-major groups use a 32-byte-aligned panel per one, two or four
// activations (96, 160 or 288 bytes per block). Two adjacent panels
// share weights. Seven tokens pad only the last input of panel two.
uint32_t llmcpu_prepare_q8_transpose2(int, void *, const struct llmcpu_row *);
uint32_t llmcpu_prepare_q8_transpose4(int, void *, const struct llmcpu_row *);
uint32_t llmcpu_prepare_q8_integer4(int, void *, const struct llmcpu_row *);
uint32_t llmcpu_prepare_q8_transpose(int, void *, const struct llmcpu_row *, int count);
bool llmcpu_transpose_enabled(int count);
// Contiguous Q8_0 weights and 2-8 already validated K-major inputs.
void llmcpu_q8_prepared(int blocks, const char * weights, size_t stride, int rows,
                        const struct llmcpu_row * vectors, int count, const unsigned char * panel, int twin);

// Sliced path for a wide, contiguous product. All inputs must already
// be validated. Uses at most 32 rows of private partial results at once.
bool llmcpu_q8_slices(int blocks, const char * weights, int rows,
                      const struct llmcpu_row * vectors, int count, const unsigned char * panel);

// Pass the exclusive end of each output and a positive row count.
typedef void llmcpu_transpose_fn(int, float * const *, const void *, const void *, int);
#define LLMCPU_TRANSPOSE(n) \
    llmcpu_transpose_fn llmcpu_q8_transpose##n, llmcpu_q8_transpose##n##_ahead
LLMCPU_TRANSPOSE(2);
LLMCPU_TRANSPOSE(3);
LLMCPU_TRANSPOSE(4);
LLMCPU_TRANSPOSE(5);
LLMCPU_TRANSPOSE(6);
LLMCPU_TRANSPOSE(7);
LLMCPU_TRANSPOSE(8);
#undef LLMCPU_TRANSPOSE
// The two-row kernels require four inputs and a positive even row count.
llmcpu_transpose_fn llmcpu_q8_twin, llmcpu_q8_twin_ahead;
llmcpu_transpose_fn llmcpu_q8_integer, llmcpu_q8_integer_ahead;

struct llmcpu_transpose_pair {
    llmcpu_transpose_fn * plain;
    llmcpu_transpose_fn * ahead;
};
extern const struct llmcpu_transpose_pair llmcpu_transpose_kernels[9];

// Adjacent Q8_0 inputs share the two halves of a YMM register. Workspace
// is 32-byte aligned and takes 80 bytes per input per block. Preparation
// returns a nonzero mask when the signed-byte fallback is required.
uint32_t llmcpu_prepare_q8_dual2(int blocks, void * packed, const struct llmcpu_row * inputs);
uint32_t llmcpu_prepare_q8_dual4(int blocks, void * packed, const struct llmcpu_row * inputs);
void llmcpu_q8_dual2(int blocks, float * out, const void * weights, const void * packed, int stride);
void llmcpu_q8_dual4(int blocks, float * out, const void * weights, const void * packed, int stride);

// Mapped 18-byte Q4_0 rows. Decline before writing any output.
bool llmcpu_use_q40raw(void);
// Return the number of columns consumed from the front of the panel.
// A zero result leaves the complete output untouched.
bool llmcpu_use_q40_prompt256(void);
bool llmcpu_use_q40_large(void);
int llmcpu_q40_prompt256(int blocks, const char * weights, size_t stride, int rows,
                         const struct llmcpu_row * vectors, int count);
bool llmcpu_q40raw_strip(int64_t width, const char * weights, size_t stride,
                         const void * input, float * out, int64_t rows);

// Ordinary Q5_0 uses a 32-bit high plane in each 22-byte block.
bool llmcpu_use_q50raw(void);
bool llmcpu_use_q50_prompt256(void);
int llmcpu_q50_prompt256(int blocks, const char * weights, size_t stride, int rows,
                         const struct llmcpu_row * vectors, int count);
bool llmcpu_q50raw_strip(int64_t width, const char * weights, size_t stride,
                         const void * input, float * out, int64_t rows);

// Q4_0x8 GEMV. Preparation needs 40 bytes per 32 input values.
// A nonzero return requires ggml's signed-byte fallback.
bool llmcpu_use_q40(void);
uint32_t llmcpu_prepare_q40(int blocks, void * packed, const void * q8);
void llmcpu_q40(int blocks, float * scores, const void * w, const void * packed, int tiles);

// A graph may cross two 256-position KV pages. Count the sampled anchor.
#define LLMCPU_VERIFY_LIMIT 512
int llmcpu_masked_pages(int pages, const uint16_t * mask);
int llmcpu_batch_min(void);
// The submitting thread identifies an all-logit verification graph.
// Carry its range through the worker pool along with the current graph.
struct llmcpu_selection {
    const struct ggml_tensor * weight;
    const int32_t * ids;
    int count;
    int vocab;
    bool check;
};
struct llmcpu_records {
    const void * original;
    const void * packed;
    size_t bytes;
    bool split;
};
struct llmcpu_verify_range {
    int start;
    int tokens;
    int flags;
    int kv_splits; // zero on the original pool, otherwise the decode partition count
    const struct llmcpu_selection * selection;
    const struct llmcpu_records * records;
};
int llmcpu_verification_mode(void);
bool llmcpu_verify_pool(int tokens, int decode_threads, int prompt_threads);
bool llmcpu_private_kv(int tokens);
struct llmcpu_verify_range llmcpu_get_verify(void);
void llmcpu_set_verify(struct llmcpu_verify_range range);
bool llmcpu_stable(int64_t tokens, int kind);

// Partition the heads assigned to a logical KV chunk among its workers.
// The first (workers % splits) chunks have one extra worker.
struct llmcpu_kv_tile {
    int chunk;
    int64_t first_head, end_head;
};
static inline struct llmcpu_kv_tile llmcpu_kv_partition(int64_t heads, int splits, int workers, int worker) {
    const int chunk = worker % splits;
    const int count = 1 + (workers - chunk - 1) / splits;
    const int rank = worker / splits;
    const struct llmcpu_kv_tile tile = {chunk, heads*rank/count, heads*(rank+1)/count};
    return tile;
}

void llmcpu_hint(const struct ggml_tensor *, const int64_t *, int, const struct ggml_tensor *);
#ifdef __linux__
typedef void llmcpu_after_hint_fn(const struct ggml_tensor *,const struct ggml_tensor *,const int64_t *);
void llmcpu_set_after_hint(llmcpu_after_hint_fn *);
llmcpu_after_hint_fn * llmcpu_after_hint(void);
#endif
bool llmcpu_direct_experts(struct ggml_tensor *, int worker, int workers, bool repacked);
struct ggml_compute_params;
bool llmcpu_structured_rows(const struct ggml_compute_params *, struct ggml_tensor *);

struct llmcpu_delta_step {
    const float * k;
    const float * q;
    const float * v;
    float decay, beta, scale;
    const float * previous;
};

void llmcpu_delta128(int, float *, float *, const struct llmcpu_delta_step *);
void llmcpu_hc_row(int, float *, const float *, const float *, const float *);
bool llmcpu_hc_pre(const struct ggml_compute_params *, struct ggml_tensor *);
bool llmcpu_hc_post(const struct ggml_compute_params *, struct ggml_tensor *);
bool llmcpu_upper_decode(const struct ggml_compute_params *, const struct ggml_tensor *, const float *, float *);
// Opaque dense-layout record, including the physical permutation of the rows.
const void * llmcpu_dense_tiles(const struct ggml_tensor *);
bool llmcpu_dense_one(const struct ggml_compute_params *, const struct ggml_tensor *, const void *, float *);
bool llmcpu_joint_enabled(int count);
bool llmcpu_palette_product(const struct ggml_tensor *, int64_t, int64_t, int64_t,
                            const struct llmcpu_row *, int count);
bool llmcpu_joint_panel(int blocks, int64_t rows, int count, const uint8_t * w, int stride,
                       const void * tables, const struct llmcpu_row * vectors);
bool llmcpu_delta(const struct ggml_compute_params *, struct ggml_tensor *);
int llmcpu_panel_mode(void);
bool llmcpu_ordered_enabled(enum ggml_type, bool routed);
bool llmcpu_ordered_panel(enum ggml_type type, int64_t width, int64_t rows, int count,
                          const char * w, size_t stride, const struct llmcpu_row * vectors);
// Compute up to 64 Q8_0 input columns, returning a multiple of 16.
// A zero result declines the complete panel before its first store.
int llmcpu_q8_prompt512(int blocks, const char * weights, size_t stride, int rows,
                        const struct llmcpu_row * vectors, int count);
int llmcpu_q40_prompt512(int blocks, const char * weights, size_t stride, int rows,
                         const struct llmcpu_row * vectors, int count);
// Q5_0 also accepts 12–15 final lanes or a short group of five to eight.
bool llmcpu_use_q50_prompt(void);
int llmcpu_q50_prompt512(int blocks, const char * weights, size_t stride, int rows,
                         const struct llmcpu_row * vectors, int count);
int llmcpu_raw_strip(void);
int llmcpu_mx_strip(int64_t tokens);
// The assigned count covers the whole expert strip. A successful
// product writes exactly the sixteen input vectors supplied to it.
bool llmcpu_mx_triple(int64_t width, size_t stride, int64_t rows, int64_t assigned);
bool llmcpu_mx_triple16(int64_t width, const char * weights, size_t stride, int64_t rows,
                        const struct llmcpu_row * vectors, int64_t assigned);
// Width in output rows. A final group of fewer than sixteen rows joins
// its predecessor so every worker can use the four-row MXFP4 kernel.
struct llmcpu_mx_strips { int width, count; };
static inline struct llmcpu_mx_strips llmcpu_mx_partition(int64_t rows, int requested, int active, int workers) {
    struct llmcpu_mx_strips plan = {0, 0};
    if (rows < 16 || rows > INT32_MAX || rows%4 || requested < 16 || requested%4 ||
        active < 1 || workers < 1) return plan;
    // Try to give each worker an initial ticket, even on a small batch.
    const int per_expert = 1 + (workers-1)/active;
    const int cap = (int)(rows/per_expert/16)*16;
    plan.width = cap < 16 ? 16 : cap < requested ? cap : requested;
    plan.count = (int)(rows/plan.width) + (rows%plan.width >= 16);
    return plan;
}
bool llmcpu_use_fold4(void);
bool llmcpu_tiled4(const struct ggml_compute_params *, struct ggml_tensor *, void *, size_t);
bool llmcpu_fold4_product(const struct ggml_compute_params *, const struct ggml_tensor *, void *, size_t,
                          int row_tile, int token_tile, int tail_tasks);
bool llmcpu_fold4_routed(int blocks, const char * weights, size_t stride, int64_t rows,
                          const struct llmcpu_row * vectors, int count, void * workspace, size_t capacity);
bool llmcpu_use_fold5(void);
bool llmcpu_tiled5(const struct ggml_compute_params *, struct ggml_tensor *, void *, size_t);
bool llmcpu_fold5_product(const struct ggml_compute_params *, const struct ggml_tensor *, void *, size_t,
                          int row_tile, int token_tile, int tail_tasks);
bool llmcpu_fold5_routed(int blocks, const char * weights, size_t stride, int64_t rows,
                          const struct llmcpu_row * vectors, int count, void * workspace, size_t capacity);
bool llmcpu_fold6_routed(int blocks, const char * weights, size_t stride, int64_t rows,
                          const struct llmcpu_row * vectors, int count, void * workspace, size_t capacity);
bool llmcpu_use_fold6(void);
bool llmcpu_tiled6(const struct ggml_compute_params *, struct ggml_tensor *, void *, size_t);
bool llmcpu_fold6_product(const struct ggml_compute_params *, const struct ggml_tensor *, void *, size_t,
                          int row_tile, int token_tile, int tail_tasks);
void llmcpu_route_trace(enum ggml_type type);
bool llmcpu_prompt_routes(enum ggml_type type, int64_t width, int64_t rows, int count,
                         const char * w, size_t stride, const struct llmcpu_row * vectors);
bool llmcpu_prompt_panel(int blocks, int rows, int tokens, const char * w, size_t stride,
                         const char * x, size_t pitch, float * y, int ldc);
bool llmcpu_dense_packed(const struct ggml_compute_params *, int64_t, int64_t, int64_t,
                  const void *, int64_t, const void *, int64_t, void *, int64_t, int, int, int, const void *);
// Retain the llamafile_sgemm signature for unprepared weights.
static inline bool llmcpu_dense(const struct ggml_compute_params * p, int64_t m, int64_t n, int64_t k,
                                const void * w, int64_t lda, const void * x, int64_t ldb, void * y,
                                int64_t ldc, int atype, int btype, int ctype) {
    return llmcpu_dense_packed(p, m, n, k, w, lda, x, ldb, y, ldc, atype, btype, ctype, NULL);
}
// Only native signed vector dots can disagree with SGEMM on -128.
bool llmcpu_signed_q8_exception(int blocks, const void * input, size_t stride, int64_t count);
// A complete dense pair only. Declines before preparing the panel or writing scores.
bool llmcpu_q4_two(int64_t width, const char * weights, size_t stride, int64_t rows,
                   const struct llmcpu_row * vectors, int count);
// Check the four-input selector once per dense matrix. The strip
// entry also checks raw row eligibility and all source and score spans.
bool llmcpu_q4_four_enabled(void);
bool llmcpu_q4_four(int64_t width, const char * weights, size_t stride, int64_t rows,
                    const struct llmcpu_row * vectors, int count);
bool llmcpu_use_pairs(enum ggml_type type, int64_t width, size_t stride, int64_t rows, int64_t count);
// Consume the entire group of raw Q4_K rows or decline before writing any scores.
bool llmcpu_q4_batch(int64_t width, const char * weights, size_t stride, int64_t rows,
                     const struct llmcpu_row * vectors, int count);
void llmcpu_pairs(enum ggml_type type, int64_t width, const char * weights, size_t stride,
                  int64_t rows, const struct llmcpu_row * vectors, int count);

#ifdef __cplusplus
}
// A single remaining column can also be the tail of a long prompt.
void llmcpu_matrix_rows(ggml_type type, int64_t width, const char * weights, size_t stride,
                        int64_t rows, const llmcpu_row * vectors, int count, bool dense_one);
#endif
