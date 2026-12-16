#include "ggml-cpu-impl.h"
#include "ggml-cpu.h"
#include "rows.h"
#include "cpu.hpp"
#include "tiles.hpp"
#include "dense_layout.hpp"
#if defined(GGML_USE_LLAMAFILE) && GGML_USE_LLAMAFILE
#include "llamafile/sgemm.h"
#endif
#include <algorithm>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <memory>

#if defined(__AVX2__) && ((defined(__FMA__) && defined(__F16C__)) || defined(_MSC_VER))
#define LLMCPU_HAVE_Q8_AVX2
#include "q8_avx2.hpp"
#endif

extern "C" {
void llmcpu_prompt_w8(int, void *, const void *, size_t);
void llmcpu_prompt_w5(int, void *, const void *, size_t);
void llmcpu_prompt_joint(int, void *, const void *, size_t, int, const void *);
uint32_t llmcpu_prepare2_mantissa(int, void *, const llmcpu_row *, int);
uint32_t llmcpu_prepare3(int, void *, const llmcpu_row *, int);
uint32_t llmcpu_prepare4_mantissa(int, void *, const llmcpu_row *, int);
uint32_t llmcpu_prepare8_mantissa(int, void *, const llmcpu_row *, int);
void llmcpu_joint_pair(int, float *, const void *, const void *, int, const void *);
void llmcpu_joint_triple(int, float *, const void *, const void *, int, const void *);
void llmcpu_joint_quad(int, float *, const void *, const void *, int, const void *);
void llmcpu_joint_eight(int, float *, const void *, const void *, int, const void *);
uint32_t llmcpu_prepare32(int, void *, const void *, int);
uint32_t llmcpu_prepare32_mantissa(int, void *, const void *, int);
void llmcpu_q8_packed_tokens(int, float *, const void *, const void *, int, int);
void llmcpu_q8d_tokens(int, float *, const void *, const void *, int, int);
void llmcpu_prompt_ordered(int, float *, const void *, const void *);
void llmcpu_diagonal_w8(int, void *, const void *, size_t);
void llmcpu_diagonal_w5(int, void *, const void *, size_t);
void llmcpu_prompt_diagonal(int, float *, const void *, const void *);
void llmcpu_prompt_carry(int, float *, const void *, const void *, void *, size_t);
uint32_t llmcpu_prompt_gather(int, void *, const llmcpu_row *, size_t, int);
void llmcpu_prompt_scatter(int, const llmcpu_row *, const void *, const void *, int, int);
uint32_t llmcpu_prompt_x4(int, void *, const void *, size_t, int);
void llmcpu_prompt_q8(int, float *, const void *, const void *, int, int);
}

// A private panel lives for just one output strip. Pack each input once,
// then amortize each eight-row transpose over the entire group. Only
// allocate scratch on threads using the panel kernels.
namespace {
constexpr int max_panel_blocks = 256;
struct alignas(32) Panel {
    unsigned char weights[max_panel_blocks*288];
    unsigned char inputs[max_panel_blocks*96*64];
    float partial[64][64];
};

static Panel & prompt_scratch() {
    static thread_local std::unique_ptr<Panel> panel;
    if (!panel) panel.reset(new Panel);
    return *panel;
}
} // namespace

extern "C" int llmcpu_panel_mode() {
    static const int mode = [] {
        const auto * value = std::getenv("LLMCPU_BLOCK_SUM");
        return value ? std::atoi(value) : 0;
    }();
    return mode;
}

extern "C" int llmcpu_raw_strip() {
    static const int strip = [] {
        const auto * value = std::getenv("LLMCPU_RAW_ROWS");
        const int rows = value ? std::atoi(value) : 0;
        if (rows < 8 || rows > 256 || rows%8) return 0;
        if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr, "llmcpu raw expert rows %d\n", rows);
        return rows;
    }();
    return strip;
}

extern "C" int llmcpu_mx_strip(int64_t tokens) {
    static const int strip = [] {
        const char * value = std::getenv("LLMCPU_MX_STRIP");
        if (!value) return -1;
        char * end;
        const long rows = std::strtol(value, &end, 10);
        if (*end || rows < 16 || rows > INT32_MAX || rows%4) return 0;
        if (std::getenv("LLMCPU_TRACE"))
            std::fprintf(stderr,"llmcpu requested MXFP4 strip %ld rows\n",rows);
        return int(rows);
    }();
    // Share the full routed panel across 128-row strips for long
    // prompts. Small batches keep ggml's original dynamic grain.
    return strip<0 ? (tokens>=32 ? 128 : 0) : strip;
}

extern "C" bool llmcpu_ordered_enabled(ggml_type type, bool routed) {
    static const int mask = [] {
        const auto * value = std::getenv("LLMCPU_ORDERED");
        return value ? std::atoi(value) : 0;
    }();
    if (type == GGML_TYPE_Q8_0) return (mask & (routed ? 2 : 1)) != 0;
    return type == GGML_TYPE_Q5_0 && (mask & (routed ? 4 : 8)) != 0;
}

static bool split_wide(int blocks, int count) {
    if (blocks < 160 || count < 4) return false;
    static const bool enabled=[] {
        const char * value = std::getenv("LLMCPU_K_CHUNK");
        return value && std::atoi(value)==1;
    }();
    if (!enabled) return false;
    static const bool traced=[] {
        if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr, "llmcpu carried K panel AVX-VNNI\n");
        return true;
    }();
    (void)traced;
    return true;
}

// All packers use an unsigned zero point of 128. Preserve the eight FP32
// chains of the original single-token calculation through the last FMA.
template<bool Diagonal = false, typename Pack>
static bool ordered_product(int blocks, int64_t rows, int count, const llmcpu_row * vectors,
                            Pack pack, bool prepared=false) {
    auto & panel = prompt_scratch();
    if (!prepared) {
        for (int t=0; t<count; ++t)
            if (llmcpu_prepare32_mantissa(blocks, panel.inputs+t*96*blocks, vectors[t].input, 128)) return false;
    }
    const bool carry = Diagonal && split_wide(blocks,count);
    for (int64_t i=0; i<rows; i+=8) {
        pack(panel.weights, i);
        if (carry) {
            // 96 blocks occupy 27 KiB of weight rows plus 9 KiB for a
            // single input. The next token can reuse the same stripes.
            for (int first=0; first<blocks; first+=96) {
                const int len=std::min(96,blocks-first);
                const size_t flags=(first!=0) | ((first+len==blocks)<<1);
                for (int t=0; t<count; ++t)
                    llmcpu_prompt_carry(len, vectors[t].output+i, panel.weights+288*first,
                                        panel.inputs+96*(t*blocks+first), panel.partial[t], flags);
            }
            continue;
        }
        constexpr auto dot = Diagonal ? llmcpu_prompt_diagonal : llmcpu_prompt_ordered;
        for (int t=0; t<count; ++t)
            dot(blocks, vectors[t].output+i, panel.weights, panel.inputs+t*96*blocks);
    }
    static const bool traced = [] {
        if (std::getenv("LLMCPU_TRACE")) {
            std::fprintf(stderr, "llmcpu ordered prompt panel\n");
            if (Diagonal) std::fprintf(stderr, "llmcpu diagonal prompt AVX-VNNI\n");
        }
        return true;
    }();
    (void) traced;
    return true;
}

static bool ordered_panel(ggml_type type, int64_t width, int64_t rows, int count,
                          const char * w, size_t stride, const llmcpu_row * vectors, int64_t tokens,
                          bool prepared=false) {
    if ((type != GGML_TYPE_Q5_0 && type != GGML_TYPE_Q8_0) || width < 32 ||
        width > max_panel_blocks*32 || width%32 || rows < 8 || rows%8 || rows > INT32_MAX ||
        count < 1 || count > 64 || stride < size_t(width/32)*ggml_type_size(type)) return false;
    static const int split=[] {
        const auto * s=std::getenv("LLMCPU_Q8_CORES");
        return s && !std::strcmp(s,"1") ? 1 : s && !std::strcmp(s,"2") ? 2 : 0;
    }();
    auto layout=llmcpu::PanelLayout::original;
    if (split && type==GGML_TYPE_Q8_0) {
        const int blocks=int(width/32);
        layout=llmcpu::panel_layout(llmcpu::worker_core(),split,int(width),int(rows),count,
                                    stride==size_t(blocks)*34);
        if (layout==llmcpu::PanelLayout::inputs) {
            auto * inputs=prompt_scratch().inputs;
            // Two four-column panels use 576 bytes per block. Validate
            // the last group as well before the first user-visible store.
            if (!prepared) {
                for (int first=0; first<count; first+=8)
                    if (llmcpu_prepare_q8_transpose(blocks,inputs+first*72*blocks,vectors+first,8)) return false;
            }
            for (int first=0; first<count; first+=8)
                llmcpu_q8_prepared(blocks,w,stride,int(rows),vectors+first,8,inputs+first*72*blocks,0);
        }
        if (layout!=llmcpu::PanelLayout::original) {
            static const bool traced=[] {
                if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr,"llmcpu Q8 per-core panels mode %d\n",split);
                return true;
            }();
            (void)traced;
            if (layout==llmcpu::PanelLayout::inputs) return true;
        }
    }
    static const int diagonal = [] {
        const char * value = std::getenv("LLMCPU_DIAGONAL");
        return value ? std::atoi(value) : 0;
    }();
    // A packed panel holds at most 64 inputs. The whole graph width
    // determines the amortization across prompt splits, including tails.
    if (layout==llmcpu::PanelLayout::diagonal ||
            (width >= 1024 && (diagonal & (type == GGML_TYPE_Q5_0 ? 2 : 1)) &&
             (!(diagonal & 4) || tokens >= 256))) {
        const auto pack = type == GGML_TYPE_Q5_0 ? llmcpu_diagonal_w5 : llmcpu_diagonal_w8;
        return ordered_product<true>(int(width/32),rows,count,vectors,[&](void * out, int64_t i) {
            pack(int(width/32),out,w+i*stride,stride);
        },prepared);
    }
    const auto pack = type == GGML_TYPE_Q5_0 ? llmcpu_prompt_w5 : llmcpu_prompt_w8;
    return ordered_product(int(width/32),rows,count,vectors,[&](void * out, int64_t i) {
        pack(int(width/32),out,w+i*stride,stride);
    },prepared);
}

extern "C" bool llmcpu_ordered_panel(ggml_type type, int64_t width, int64_t rows, int count,
                                      const char * w, size_t stride, const llmcpu_row * vectors) {
    return ordered_panel(type,width,rows,count,w,stride,vectors,count);
}

extern "C" bool llmcpu_joint_panel(int blocks, int64_t rows, int count, const uint8_t * w, int stride,
                                   const void * tables, const llmcpu_row * vectors) {
    if (blocks < 1 || blocks > max_panel_blocks || rows < 4 || rows%4 ||
        count < 2 || count > 32 || stride != blocks*18) return false;
    if (count > 8) {
        if (rows%8) return false;
        if (!ordered_product(blocks,rows,count,vectors,[&](void * out, int64_t i) {
                llmcpu_prompt_joint(blocks,out,w+i*stride,stride,0,tables);
            })) return false;
        static const bool traced = [] {
            if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr,"llmcpu joint ordered prompt\n");
            return true;
        }();
        (void) traced;
        return true;
    }
    // When a route is short, decode once in registers. Padding only
    // duplicates an input pointer. No padded output is ever written.
    llmcpu_row padded[8];
    if (count > 4 && count < 8) {
        std::copy_n(vectors, count, padded);
        std::fill(padded+count,padded+8,vectors[0]);
        vectors = padded;
    }
    const auto prepare = count == 2 ? llmcpu_prepare2_mantissa : count == 3 ? llmcpu_prepare3 :
                         count == 4 ? llmcpu_prepare4_mantissa : llmcpu_prepare8_mantissa;
    const auto dot = count == 2 ? llmcpu_joint_pair : count == 3 ? llmcpu_joint_triple :
                     count == 4 ? llmcpu_joint_quad : llmcpu_joint_eight;
    const int step = count <= 3 ? 4 : count == 4 ? 2 : 1;
    auto * inputs = prompt_scratch().inputs;
    if (prepare(blocks,inputs,vectors,128)) return false;
    for (int64_t i=0; i<rows; i+=step) {
        float out[12];
        dot(blocks,out,w+i*stride,inputs,stride,tables);
        for (int j=0; j<count; ++j) {
            auto * dst = vectors[j].output+i;
            if (step == 4) std::memcpy(dst,out+4*j,4*sizeof(float));
            else {
                dst[0] = out[j];
                if (step == 2) dst[1] = out[4+j];
            }
        }
    }
    static const bool traced = [] {
        if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr,"llmcpu joint routed batch\n");
        return true;
    }();
    (void) traced;
    return true;
}

extern "C" bool llmcpu_prompt_panel(int blocks, int rows, int tokens, const char * w, size_t stride,
                                     const char * x, size_t pitch, float * y, int ldc) {
    if (blocks < 1 || blocks > max_panel_blocks || rows < 8 || rows%8 || tokens < 4 ||
        tokens > 32 || tokens%4 || ldc < rows || ldc > INT32_MAX/4 ||
        stride < size_t(34*blocks) || pitch < size_t(34*blocks)) return false;
    auto * panel = &prompt_scratch();
    if (llmcpu_prompt_x4(blocks, panel->inputs, x, pitch, tokens/4)) return false;
    for (int i=0; i<rows; i+=8) {
        llmcpu_prompt_w8(blocks, panel->weights, w+i*stride, stride);
        llmcpu_prompt_q8(blocks, y+i, panel->weights, panel->inputs, ldc*4, tokens/4);
    }
    return true;
}

// The matrix is shared by up to 32 tokens routed to this expert,
// even if their original positions and output slots are unrelated.
extern "C" bool llmcpu_prompt_routes(ggml_type type, int64_t width, int64_t rows, int count,
                                      const char * w, size_t stride, const llmcpu_row * vectors) {
    if ((type != GGML_TYPE_Q5_0 && type != GGML_TYPE_Q8_0) || width < 32 ||
        width > max_panel_blocks*32 || width%32 || rows < 8 || rows%8 || rows > INT32_MAX/4 ||
        count < 4 || count%4 || count > 32 || stride < size_t(width/32)*ggml_type_size(type)) return false;
    auto & panel = prompt_scratch();
    const int blocks = int(width/32);
    for (int t=0; t<count; t+=4)
        if (llmcpu_prompt_gather(blocks, panel.inputs+(t/4)*blocks*160, vectors+t, 0, 1)) return false;
    const auto pack = type == GGML_TYPE_Q5_0 ? llmcpu_prompt_w5 : llmcpu_prompt_w8;
    for (int i=0; i<rows; i+=8) {
        pack(blocks, panel.weights, w+i*stride, stride);
        llmcpu_prompt_scatter(blocks, vectors, panel.weights, panel.inputs, i*4, count/4);
    }
    return true;
}

extern "C" void llmcpu_route_trace(ggml_type type) {
    if (type == GGML_TYPE_Q5_0) {
        static const bool traced = [] {
            if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr, "llmcpu Q5_0 routed block sums\n");
            return true;
        }();
        (void) traced;
    } else {
        static const bool traced = [] {
            if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr, "llmcpu Q8_0 routed block sums\n");
            return true;
        }();
        (void) traced;
    }
}

extern "C" {
void llmcpu_f32_short(int, float *, const float *, const float *, int);
void llmcpu_f32_wide(int, float *, const float *, const float *, int, int);
void llmcpu_verify_f32_pair(int, float *, const float *, const float *, int, size_t);
void llmcpu_verify_f32_triple(int, float *, const float *, const float *, int, size_t);
bool llmcpu_use_f32();
}

static bool f32_product(const ggml_compute_params * params, int64_t m, int64_t k, const void * a,
                        int64_t lda, const void * b, void * c) {
    if (k < 32 || k%32 || k > INT32_MAX/4 || lda < k || lda > INT32_MAX/4 ||
        m < 2*params->nth || m > INT32_MAX || m%2 || !llmcpu_use_f32()) return false;
    const auto first = m/2*params->ith/params->nth;
    const auto end = m/2*(params->ith+1)/params->nth;
    auto w = static_cast<const float *>(a)+2*first*lda;
    auto x = static_cast<const float *>(b);
    auto dst = static_cast<float *>(c)+2*first;
    if (k == 64) llmcpu_f32_short(int(end-first), dst, w, x, int(4*lda));
    else llmcpu_f32_wide(int(4*k), dst, w, x, int(4*lda), int(end-first));
    return true;
}

extern "C" {
void llmcpu_expand_bf16(int, float *, const void *, size_t, int);
void llmcpu_bf16_one(int, float *, const void *, const float *, int);
void llmcpu_bf16_strip(int, float *, const void *, size_t);
void llmcpu_bf16_panel(int, float *, const float *, const float *, int, size_t);
void llmcpu_bf16_pair(int, float *, const void *, const float *, int, size_t);
void llmcpu_bf16_triple(int, float *, const void *, const float *, int, size_t);
void llmcpu_verify_bf12_pair(int, float *, const void *, const float *, const void *, size_t);
void llmcpu_verify_bf12_triple(int, float *, const void *, const float *, const void *, size_t);
void llmcpu_verify_bf16_pair(int, float *, const void *, const float *, int, size_t);
void llmcpu_verify_bf16_triple(int, float *, const void *, const float *, int, size_t);
bool llmcpu_use_bf16();
}

// ggml already rounded the input to the correct type and initialized the
// shared job counter. Expand it in an L2-sized buffer only for these rows.
static bool bf16_product(const ggml_compute_params * params, int64_t m, int64_t n, int64_t k,
                         const void * a, int64_t lda, const void * b, int64_t ldb, void * c, int64_t ldc,
                         const llmcpu::DenseData * view) {
    constexpr int max_k = 8192;
    if (k < 32 || k > max_k || k%32 || m <= 0 || m > INT32_MAX || m%4 || n < 1 || n > 65536 ||
        lda < k || lda > INT32_MAX/2 || ldb < k || ldc < m || !llmcpu_use_bf16()) return false;
    alignas(32) static thread_local float input[3*max_k];
    const bool ordered = llmcpu_stable(n, 4);
    static const int groups=[] {
        const char * mode=std::getenv("LLMCPU_BF12_GROUP");
        return mode && *mode>='1' && *mode<='3' && !mode[1] ? *mode-'0' : 0;
    }();
    const bool packed=groups && ordered && view && k%64==0 && lda==k &&
                      view->tables && view->packed && view->original==a;
    static const int policy = [] {
        const char * s = std::getenv("LLMCPU_BF_PANEL");
        const int n = s ? std::atoi(s) : 0;
        return n > 0 && n <= 3 ? n : 0;
    }();
    auto tile = [&](int64_t row, int64_t end, int64_t col, int64_t stop) {
        // The reference handles a four-token tail with two pairs. Leave
        // that tail intact, including its distinct floating-point order.
        const int count = int(stop-col);
        const int triples = count/3 - (count%3 == 1);
        if (policy && !ordered && triples >= 5 && end > row) {
            auto & panel = prompt_scratch();
            auto * buf = reinterpret_cast<float *>(panel.inputs);
            const int mode = policy == 3 ? (k <= 512 ? 2 : 1) : policy;
            static const bool traced = [] {
                if (std::getenv("LLMCPU_TRACE"))
                    std::fprintf(stderr, "llmcpu staged BF16 prompt %d\n", policy);
                return true;
            }();
            (void) traced;
            auto expand_w = [&](float * dst, int64_t i) {
                llmcpu_bf16_strip(int(k/8),dst,static_cast<const char *>(a)+2*i*lda,2*lda);
            };
            auto expand_x = [&](float * dst, int64_t t) {
                llmcpu_expand_bf16(int(k/8),dst,static_cast<const char *>(b)+2*t*ldb,2*ldb,3);
            };
            auto mul = [&](int64_t i, int64_t t, const float * w, const float * x, int runs) {
                llmcpu_bf16_panel(int(k/16),static_cast<float *>(c)+t*ldc+i,w,x,runs,4*ldc);
            };
            // Reuse the ordered Q8 panel's scratch. One worker owns
            // the whole product, so neither panel is live in the other.
            const int64_t room = sizeof(panel.inputs)/sizeof(float)/k;
            if (mode == 1 && end-row <= room) {
                for (int64_t i=row; i<end; i+=4) expand_w(buf+(i-row)*k,i);
                for (int j=0; j<triples; ++j, col+=3) {
                    expand_x(input,col);
                    for (int64_t i=row; i<end; i+=4)
                        mul(i,col,buf+(i-row)*k,input,1);
                }
            } else {
                for (int left=triples; left>0;) {
                    const int runs = std::min(left,int((room-4)/3));
                    for (int j=0; j<runs; ++j) expand_x(buf+3*j*k,col+3*j);
                    auto * strip = buf+3*runs*k;
                    for (int64_t i=row; i<end; i+=4) {
                        expand_w(strip,i);
                        mul(i,col,strip,buf,runs);
                    }
                    col += 3*runs;
                    left -= runs;
                }
            }
        }
        for (int64_t t = col; t < stop;) {
            const int left = int(stop-t);
            const int count = left == 4 ? 2 : std::min(left, 3);
            llmcpu_expand_bf16(int(k/8), input, static_cast<const char *>(b)+2*t*ldb, size_t(2*ldb), count);
            auto dst = static_cast<float *>(c) + t*ldc;
            if (count == 1) {
                for (int64_t i = row; i < end; i += 2) {
                    llmcpu_bf16_one(int(k/32), dst+i, static_cast<const char *>(a)+2*i*lda, input, int(2*lda));
                }
            } else if (packed && (groups & (count-1))) {
                // Each pair of neurons interleaves its 98-byte records.
                // The first and second rows use the same table directory.
                const auto fn = count==3 ? llmcpu_verify_bf12_triple : llmcpu_verify_bf12_pair;
                for (int64_t i=row; i<end; i+=2) {
                    const auto * block=view->packed+i*(k/64)*98;
                    fn(int(k/64), dst+i,   block,    input,view->tables,4*ldc);
                    fn(int(k/64), dst+i+1, block+98, input,view->tables,4*ldc);
                }
                if (count==3) {
                    static const bool trace=[] {
                        if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr,"llmcpu BF16 lookup triple AVX2\n");
                        return true;
                    }();
                    (void)trace;
                } else {
                    static const bool trace=[] {
                        if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr,"llmcpu BF16 lookup pair AVX2\n");
                        return true;
                    }();
                    (void)trace;
                }
            } else if (ordered) {
                auto fn = count == 3 ? llmcpu_verify_bf16_triple : llmcpu_verify_bf16_pair;
                for (int64_t i = row; i < end; ++i)
                    fn(int(k/32), dst+i, static_cast<const char *>(a)+2*i*lda, input, 0, size_t(4*ldc));
            } else {
                auto fn = count == 3 ? llmcpu_bf16_triple : llmcpu_bf16_pair;
                for (int64_t i = row; i < end; i += 4) {
                    fn(int(k/8), dst+i, static_cast<const char *>(a)+2*i*lda, input, int(2*lda), size_t(4*ldc));
                }
            }
            t += count;
        }
    };
    const int64_t grain = k >= 4096 ? 16 : 64;
    const int64_t partitions = std::max<int64_t>(1, n/32);
    const int64_t jobs = (m+grain-1)/grain * partitions;
    if (params->threadpool && n > 1 && jobs >= params->nth && jobs < INT32_MAX-params->nth) {
        for (int job=params->ith; job < jobs; job=ggml_threadpool_chunk_add(params->threadpool, 1)) {
            const int64_t row = (job/partitions)*grain;
            const int64_t part = job%partitions;
            tile(row, std::min(row+grain, m), n*part/partitions, n*(part+1)/partitions);
        }
    } else {
        const int64_t begin = (m/4*params->ith/params->nth)*4;
        const int64_t end = (m/4*(params->ith+1)/params->nth)*4;
        const int64_t slab = n == 1 ? m : grain;
        for (int64_t row = begin; row < end; row += slab)
            tile(row, std::min(row+slab, end), 0, n);
    }
    return true;
}

// Limit the split schedule to the measured 8960-to-1536 projection.
// K counts 32-value Q4_0 blocks. N counts tokens in this matrix call.
static constexpr bool q40_split_shape(int64_t m, int64_t n, int64_t k) {
    return m==1536 && k==8960/32 && n>=16;
}
static_assert(q40_split_shape(1536,16,280) && q40_split_shape(1536,509,280));
static_assert(!q40_split_shape(1536,15,280) && !q40_split_shape(1532,16,280) &&
              !q40_split_shape(1540,16,280) && !q40_split_shape(1536,16,279) && !q40_split_shape(1536,16,281));

// Called only for a single dense matrix after ggml sets the shared job
// counter to nth. Return false to use ggml's unmodified dispatch.
extern "C" bool llmcpu_dense_packed(const ggml_compute_params * params, int64_t m, int64_t n, int64_t k,
                                const void * a, int64_t lda, const void * b, int64_t ldb, void * c,
                                int64_t ldc, int atype, int btype, int ctype, const void * packed) {
    const auto type = static_cast<ggml_type>(atype);
    if (type == GGML_TYPE_F32 && btype == GGML_TYPE_F32 && ctype == GGML_TYPE_F32 &&
        (n == 1 || llmcpu_stable(n, 2))) {
        if (ldb < k || ldc < m || ldb > INT32_MAX/4) return false;
        if (n > 1 && k >= 256 && k%32 == 0 && lda >= k && lda <= INT32_MAX/4 &&
            m >= 2*params->nth && m <= INT32_MAX && m%2 == 0 && llmcpu_use_f32()) {
            const int64_t first = m*params->ith/params->nth;
            const int64_t end = m*(params->ith+1)/params->nth;
            for (int64_t j = 0; j < n;) {
                const int count = n-j == 4 || n-j == 2 ? 2 : 3;
                auto fn = count == 3 ? llmcpu_verify_f32_triple : llmcpu_verify_f32_pair;
                for (int64_t i = first; i < end; ++i)
                    fn(int(k/32), static_cast<float *>(c)+j*ldc+i, static_cast<const float *>(a)+i*lda,
                       static_cast<const float *>(b)+j*ldb, int(4*ldb), size_t(4*ldc));
                j += count;
            }
            return true;
        }
        for (int64_t j=0; j<n; ++j)
            if (!f32_product(params, m, k, a, lda, static_cast<const float *>(b)+j*ldb,
                             static_cast<float *>(c)+j*ldc)) return false;
        return true;
    }
    if (type == GGML_TYPE_BF16 && btype == GGML_TYPE_BF16 && ctype == GGML_TYPE_F32)
        return bf16_product(params, m, n, k, a, lda, b, ldb, c, ldc,
                            static_cast<const llmcpu::DenseData *>(packed));
    const bool k_quant = type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K;
    const int block = k_quant ? 256 : 32;
    const auto input_type = k_quant ? GGML_TYPE_Q8_K : GGML_TYPE_Q8_0;
    static const bool disabled = std::getenv("LLMCPU_NO_SGEMM") != nullptr;
#ifdef LLMCPU_HAVE_Q8_AVX2
    // Only ordinary dense projections reach these kernels. Keep the
    // palette, expert and packed-tile eligibility checks unchanged.
    if (!packed && type==GGML_TYPE_Q8_0 && n==1 &&
        (params->use_ref || params->nth<1 || params->ith<0 || params->ith>=params->nth ||
         m<4LL*params->nth || k<1 || k>INT32_MAX/32 || lda<k || lda>INT32_MAX/34 ||
         ldb<k || ldb>INT32_MAX/34 || ldc<m || ldc>INT32_MAX/4)) return false;
    if (!disabled && !packed && type==GGML_TYPE_Q8_0 && btype==GGML_TYPE_Q8_0 &&
        ctype==GGML_TYPE_F32 && (!llmcpu_vnni() || (n==1 && !llmcpu_avx512())) &&
        llmcpu::q8_avx2::product(params,m,n,k,a,lda,b,ldb,c,ldc)) return true;
#endif
    const bool q40 = type == GGML_TYPE_Q4_0;
    const bool large_q40=q40 && q40_split_shape(m,n,k) && llmcpu_use_q40_large();
    const bool prompt_q50=type==GGML_TYPE_Q5_0 && n>=8 && llmcpu_use_q50_prompt256();
    if ((q40 || prompt_q50) && (!params || params->use_ref || params->nth<1 || params->ith<0 || params->ith>=params->nth ||
                !a || !b || !c || m<(q40 ? 16LL : 4LL)*params->nth || m>INT32_MAX)) return false;
    // Preserve the existing Q5_0 VNNI rows when the strip is too short.
    const bool narrow_q50=prompt_q50 && m>=16LL*params->nth;
    const bool narrow=narrow_q50 || (q40 && !llmcpu_avx512());
    if (disabled || (!k_quant && !q40 && type != GGML_TYPE_Q8_0 && type != GGML_TYPE_Q5_0 && type != GGML_TYPE_MXFP4) ||
        btype != input_type || ctype != GGML_TYPE_F32 || k < 1 || k > INT32_MAX/block ||
        m < params->nth*4 || m%4) return false;
    if (q40 || prompt_q50) {
        // Only dense, unmodified GGUF weights after the stock Q8_0 conversion.
        // Do not enable expert panels, Q4_0x8 repacking or singleton decoding.
#ifndef __FMA__
        return false;
#else
        if (q40) {
            static const bool use = llmcpu_use_q40raw() && (llmcpu_avx512() || llmcpu_use_q40_prompt256()) &&
                                    !std::getenv("LLMCPU_NO_OFFSETS") && !std::getenv("LLMCPU_NO_GROUPS");
            if (!use) return false;
        }
        if (packed || n<2 || n>65536 || k>512 || (narrow && (k<8 || n<8)) ||
            lda<k || lda>INT32_MAX/(q40 ? 18 : 22) || ldb<k || ldb>INT32_MAX/34 || ldc<m || ldc>INT32_MAX/4)
            return false;
#endif
    }
    if (!q40 && !narrow_q50 && !llmcpu_use_pairs(type, k*block, lda*ggml_type_size(type), m, n)) {
        return false;
    }

    const size_t stride = lda*ggml_type_size(type);
    const size_t step = ldb*ggml_type_size(input_type);
#if defined(GGML_USE_LLAMAFILE) && GGML_USE_LLAMAFILE
    // In b13171 SGEMM always uses PSIGNB, even if the vector dot was
    // compiled with AVX-VNNI-INT8. All workers inspect the same immutable
    // matrix before claiming jobs. The regular build never scans inputs.
    if (n>1 && (q40 || type==GGML_TYPE_Q5_0 || type==GGML_TYPE_Q8_0) &&
            llmcpu_signed_q8_exception(int(k),b,step,n))
        return llamafile_sgemm(params,m,n,k,a,lda,b,ldb,c,ldc,atype,btype,ctype);
#endif
    const bool q8_one = n==1 && type==GGML_TYPE_Q8_0 && !packed && k>=16 && k<=256 && lda==k;
    // Only the entire dense projection can qualify. A final column of
    // a larger prompt and the separate expert path both stay on x1.
    const bool q45_one = n==1 && (type==GGML_TYPE_Q4_K || type==GGML_TYPE_Q5_K) &&
                         !packed && !params->use_ref && lda==k;
    // Only complete, contiguous dense projections. A pair or quartet
    // left over from a wider prompt stays on the ordinary row path.
    const bool q4_split = (n==2 || n==4) && type==GGML_TYPE_Q4_K && !packed && !params->use_ref &&
                          a && b && c && lda==k && ldb==k && ldc==m && m<=INT32_MAX &&
                          params->nth>0 && params->ith>=0 && params->ith<params->nth &&
                          (n==2 || llmcpu_q4_four_enabled());
    const bool q50 = type==GGML_TYPE_Q5_0 && n>=5 && !packed &&
                     !llmcpu_ordered_enabled(type,false) && llmcpu_use_q50_prompt();
    const bool use_tiles = packed && type == GGML_TYPE_Q8_0 && n > 1 && n <= 65536 &&
        m%8 == 0 && k <= max_panel_blocks && k%2 == 0 && lda == k && ldb == k &&
        ldc >= m && ldc <= INT32_MAX/4 && !(llmcpu_panel_mode() & 1);
    const auto * schedule = params->threadpool && type == GGML_TYPE_Q8_0 && !use_tiles &&
            !(llmcpu_panel_mode() & 1) && k <= max_panel_blocks && m <= INT32_MAX && n <= 8192 &&
            llmcpu_ordered_enabled(type,false) ? llmcpu::q8_schedule(int(k)*32,int(m),int(n)) : nullptr;
    // The input cache is local to this matrix call and this worker.
    // Only the column queue can opt in. Its panels always have the same
    // length for a given start and all its strips are at least 16 rows.
    int reuse_mode=0;
    int64_t previous=-1;
    auto tile = [&](int64_t row, int64_t rows, int64_t start, int64_t end) {
        if (narrow) {
            const auto prompt=q40 ? llmcpu_q40_prompt256 : llmcpu_q50_prompt256;
            const char * w=static_cast<const char *>(a)+row*stride;
            for (int64_t first=start; first<end; first+=64) {
                llmcpu_row vectors[64];
                const int count=int(std::min<int64_t>(64,end-first));
                for (int j=0; j<count; ++j) {
                    vectors[j].input=static_cast<const char *>(b)+(first+j)*step;
                    vectors[j].output=static_cast<float *>(c)+(first+j)*ldc+row;
                }
                for (int j=0; j<count;) {
                    int done=prompt(int(k),w,stride,int(rows),vectors+j,count-j);
                    if (!done) {
                        // Short tail or a -128 activation. The signed-dot
                        // preflight above already handled native exceptions.
                        done=std::min(8,count-j);
                        // The general Q5_0 row path requires VNNI. Use the
                        // original dot convention even on AVX2-only CPUs.
                        const auto dot=ggml_get_type_traits_cpu(type)->vec_dot;
                        for (int t=j; t<j+done; ++t) for (int64_t r=0; r<rows; ++r)
                            dot(int(k*block),vectors[t].output+r,0,w+r*stride,0,vectors[t].input,0,1);
                    }
                    j+=done;
                }
            }
            return;
        }
        // Reuse a prepared eight-row group across consecutive inputs.
        // Reject a complete panel before the first store if ggml's
        // special -128 sign semantics are required anywhere in it.
        if (use_tiles) {
            auto & panel = prompt_scratch();
            const auto & view = *static_cast<const llmcpu::DenseData *>(packed);
            const auto * w = view.packed + row*stride;
            const auto prepare = view.diagonal ? llmcpu_prepare32_mantissa : llmcpu_prepare32;
            const auto dot = view.diagonal ? llmcpu_q8d_tokens : llmcpu_q8_packed_tokens;
            while (start < end) {
                const int count = int(std::min<int64_t>(end-start, 32));
                const auto * x = static_cast<const char *>(b) + start*step;
                if (prepare(int(k)*count, panel.inputs, x, 128)) break;
                auto * y = static_cast<float *>(c) + start*ldc + row;
                for (int64_t i=0; i<rows; i+=8) {
                    dot(int(k/2), y+i, w+i*stride, panel.inputs, count, int(4*ldc));
                }
                if (view.diagonal) {
                    static const bool traced = [] {
                        if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr,"llmcpu paired Q8_0 prompt AVX-VNNI\n");
                        return true;
                    }();
                    (void) traced;
                } else {
                    static const bool traced = [] {
                        if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr,"llmcpu tiled Q8_0 prompt AVX-VNNI\n");
                        return true;
                    }();
                    (void) traced;
                }
                start += count;
            }
            if (start == end) return;
        }
        // Experimental regrouping for prefill. Keep the direct decode
        // and ordered proposal checks on their original reductions.
        static const bool regroup = (llmcpu_panel_mode() & 1) != 0;
        if (regroup && type == GGML_TYPE_Q8_0 && n >= 16 && rows%8 == 0 && rows <= INT32_MAX &&
            ldc <= INT32_MAX/4 && !llmcpu_stable(n, 1)) {
            while (end-start >= 16) {
                const int cols = int(std::min<int64_t>(end-start, 32)) & ~3;
                if (!llmcpu_prompt_panel(int(k), int(rows), cols,
                        static_cast<const char *>(a)+row*stride, stride,
                        static_cast<const char *>(b)+start*step, step,
                        static_cast<float *>(c)+start*ldc+row, int(ldc))) break;
                static const bool traced = [] {
                    if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr, "llmcpu Q8_0 prompt block sums\n");
                    return true;
                }();
                (void) traced;
                start += cols;
            }
        }
        const int minimum = type == GGML_TYPE_Q5_0 ? 16 : 8;
        // Only an eight-position graph can opt out of preparing the
        // weight panel here. Preserve the ordinary long-prompt schedule.
        const bool transposed = n==8 && type==GGML_TYPE_Q8_0 && rows>=16 && k<=256 &&
                                llmcpu_transpose_enabled(8);
        if (!transposed && end-start >= minimum && rows%8 == 0 && llmcpu_ordered_enabled(type, false)) {
            while (end-start >= minimum) {
                llmcpu_row vectors[64];
                const int count = int(std::min<int64_t>(end-start, schedule ? 64 : 32));
                for (int j=0; j<count; ++j) {
                    vectors[j].input = static_cast<const char *>(b) + (start+j)*step;
                    vectors[j].output = static_cast<float *>(c) + (start+j)*ldc + row;
                }
                const bool hit=reuse_mode && previous==start;
                previous=-1;
                if (!ordered_panel(type, k*block, rows, count,
                        static_cast<const char *>(a)+row*stride, stride, vectors,n,hit)) break;
                if (reuse_mode) previous=start;
                if (hit) {
                    static const bool traced=[&] {
                        if (std::getenv("LLMCPU_TRACE"))
                            std::fprintf(stderr,"llmcpu Q8 reused input panel mode %d\n",reuse_mode);
                        return true;
                    }();
                    (void)traced;
                }
                start += count;
            }
        }
        // Let the existing packed and opt-in layouts run first. A
        // declined group or trailing columns use the ordinary rows path.
        const int prompt_min=q50 ? 5 : 16;
        if (end-start>=prompt_min && rows>=16 && rows<=128 && k<=((large_q40 || q50) ? 512 : 128) &&
            (q40 || q50 || (type==GGML_TYPE_Q8_0 && !packed && !regroup &&
                     !llmcpu_ordered_enabled(type,false) && llmcpu_avx512()))) {
            const auto prompt = q40 ? llmcpu_q40_prompt512 : q50 ? llmcpu_q50_prompt512 : llmcpu_q8_prompt512;
            while (end-start>=prompt_min) {
                llmcpu_row vectors[64];
                const int count = int(std::min<int64_t>(q50 && k>128 ? 8 : 64,end-start));
                for (int j=0; j<count; ++j) {
                    vectors[j].input = static_cast<const char *>(b)+(start+j)*step;
                    vectors[j].output = static_cast<float *>(c)+(start+j)*ldc+row;
                }
                const int done = prompt(int(k),static_cast<const char *>(a)+row*stride,
                                        stride,int(rows),vectors,count);
                if (!done) break;
                start += done;
            }
        }
        for (int64_t first = start; first < end; first += 8) {
            llmcpu_row vectors[8];
            const int count = int(std::min<int64_t>(8, end-first));
            for (int j=0; j<count; ++j) {
                vectors[j].input = static_cast<const char *>(b) + (first+j)*step;
                vectors[j].output = static_cast<float *>(c) + (first+j)*ldc + row;
            }
            if (q4_split && first==0 && count==n) {
                const char * w=static_cast<const char *>(a)+row*stride;
                if (count==2 ? llmcpu_q4_two(k*block,w,stride,rows,vectors,count) :
                               llmcpu_q4_four(k*block,w,stride,rows,vectors,count)) continue;
            }
            llmcpu_matrix_rows(type, k*block, static_cast<const char *>(a) + row*stride,
                               stride, rows, vectors, count, q8_one || q45_one);
        }
    };
#ifdef LLMCPU_HAVE_Q8_AVX2
    if (q8_one && llmcpu_avx512() && llmcpu::q8_avx2::default_rows()) {
        // The wide kernel still prepares and evaluates each eight-row
        // stream through the ordinary llmcpu_pairs path.
        llmcpu::q8_rows(params,int(m),8,[&](int first,int rows) { tile(first,rows,0,1); });
        return true;
    }
#endif
    static const int grain = [] {
        const auto s = std::getenv("LLMCPU_MATRIX_ROWS");
        const int nr = s ? std::atoi(s) : 0;
        return nr >= 16 && nr <= 256 && nr%16 == 0 ? nr : 0;
    }();
    if (schedule) {
        const llmcpu::MatrixPlan plan(int(m),int(n),8,schedule->rows,schedule->tokens,
                                     params->nth,schedule->tail);
        for (int job=params->ith; job<plan.jobs; job=ggml_threadpool_chunk_add(params->threadpool,1)) {
            const auto rect = plan[job];
            tile(rect.row,rect.rows,rect.col,rect.col+rect.cols);
        }
        return true;
    }
    const bool queued = n >= llmcpu_batch_min() || (llmcpu_stable(n, 1) && llmcpu_get_verify().kv_splits);
    if (grain && params->threadpool && queued && m <= INT32_MAX && n <= 65536) {
        const int64_t cols = (n+31)/32;
        // The shared pool starts at nth. Every worker must agree on
        // the ticket size, but faster cores may claim several together.
        static const int mode=[] {
            const auto * s=std::getenv("LLMCPU_Q8_REUSE");
            return s && s[0]>='1' && s[0]<='3' && !s[1] ? s[0]-'0' : 0;
        }();
        if (mode && type==GGML_TYPE_Q8_0 && grain==64 && m>=128 && m%64==0 &&
                n>=192 && !use_tiles && !(llmcpu_panel_mode()&1) && k<=max_panel_blocks &&
                llmcpu_ordered_enabled(type,false)) {
            const int unit=mode==1 ? 64 : mode==2 ? 16 : 32;
            if (m/unit*cols < INT32_MAX-4LL*(params->nth+1)) {
                const llmcpu::InputPlan plan(int(m),int(n),unit);
                const int batch=mode==1 || llmcpu::worker_core()==llmcpu::WorkerCore::efficiency ? 1 : 64/unit;
                reuse_mode=mode;
                plan.visit(params->ith,1,tile);
                for (;;) {
                    const int j=ggml_threadpool_chunk_add(params->threadpool,batch);
                    if (j>=plan.jobs) break;
                    plan.visit(j,batch,tile);
                }
                return true;
            }
        }
        const int64_t jobs = (m+grain-1)/grain * cols;
        if (jobs < INT32_MAX-params->nth) {
            for (int job=params->ith; job < jobs; job=ggml_threadpool_chunk_add(params->threadpool, 1)) {
                const int64_t row = (job/cols)*grain;
                const int64_t col = (job%cols)*32;
                tile(row, std::min<int64_t>(grain, m-row), col, std::min(n, col+32));
            }
            return true;
        }
    }
    // Leave room for both prepared vectors and the current slab in L2.
    const int unit = use_tiles ? 8 : 4;
    const auto begin = (m/unit*params->ith/params->nth)*unit;
    const auto end = (m/unit*(params->ith+1)/params->nth)*unit;
    if (large_q40) {
        // Sixty rows have no duplicated weight triple and can share
        // two groups of sixteen inputs. Absorb a short final tail so
        // the last piece always meets the sixteen-row minimum.
        for (auto row=begin; row<end;) {
            const auto rows=(end-row<76) ? end-row : 60;
            tile(row,rows,0,n);
            row+=rows;
        }
        return true;
    }
    const int64_t slab = n == 1 ? end-begin : stride > 4096 ? 64 : 128;
    for (int64_t row = begin; row < end; row += slab) {
        tile(row, std::min(slab, end-row), 0, n);
    }
    return true;
}
