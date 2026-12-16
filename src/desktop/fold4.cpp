// Check __FMA__ before ggml-cpu-impl.h can define it on MSVC.
// The tiled reference makes this choice in tiled-kernel.cpp.
#include "rows.h"
#if defined(__FMA__)
static constexpr bool tiled_fma = true;
#else
static constexpr bool tiled_fma = false;
#endif
#include "cpu.hpp"
#include "fold_routes.hpp"
#include "ggml-cpu-impl.h"
#include "tiles.hpp"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <immintrin.h>

extern "C" {
#ifndef LLMCPU_TEST_AVX2_ONLY
void llmcpu_fold6_x16(int, void *, const char * const *, size_t);
void llmcpu_fold6_store16(int, float *, const float *, size_t);
void llmcpu_fold4_sums16(int, void *, const char * const *, size_t);
void llmcpu_fold4_w8(int, void *, const void *);
int llmcpu_f4x8(int, void *, const char * const *, size_t);
void llmcpu_f4w16(int, void *, const void *);
void llmcpu_f4w_tile_512(int, float *, const void *, const void *, int);
void llmcpu_f4w_fma_512(int, float *, const void *, const void *, int);
void llmcpu_fold5_w8(int, void *, const void *);
void llmcpu_fold4_tile_512(int, float *, const void *, const void *, int, const void *);
void llmcpu_fold4_fma_512(int, float *, const void *, const void *, int, const void *);
void llmcpu_fold4_tile_vnni(int, float *, const void *, const void *, int, const void *);
void llmcpu_fold4_fma_vnni(int, float *, const void *, const void *, int, const void *);
#endif
void llmcpu_fold4_x16_avx2(int, void *, const char * const *, size_t, void *);
void llmcpu_fold4_store16_avx2(int, float *, const float *, size_t);
void llmcpu_fold4_scatter16_avx2(int, const llmcpu_row *, const float *, size_t, int);
void llmcpu_fold4_w8_avx2(int, void *, const void *);
void llmcpu_fold5_w8_avx2(int, void *, const void *);
void llmcpu_fold5_tile_avx2(int, float *, const void *, const void *, int, const void *);
void llmcpu_fold5_fma_avx2(int, float *, const void *, const void *, int, const void *);
void llmcpu_fold4_tile_avx2(int, float *, const void *, const void *, int, const void *);
void llmcpu_fold4_fma_avx2(int, float *, const void *, const void *, int, const void *);
}

namespace {
constexpr int max_rows = 256;
constexpr int max_tokens = 256;
constexpr int weight_bytes = 144;
constexpr int q5_bytes = 176;
constexpr int input_bytes = 292;

struct alignas(64) Inputs {
    uint8_t codes[64][16][4];
    float delta[16];
};
struct alignas(64) Sums {
    int16_t pairs[8][16][2];
};
// The 512-bit pack has separate code, factor and delta arrays.
// The 256-bit pack uses the same storage as eight 384-byte records.
struct alignas(64) Weights {
    uint8_t codes[8][256];
    int32_t factors[8][16];
    struct alignas(64) Row { float delta; int32_t correction; float dmin; } row[8];
};
struct Workspace {
    Inputs x[max_tokens/16];
    Sums b[max_tokens/16];
    Weights w;
    float acc[max_rows*max_tokens];
};
static_assert(sizeof(Inputs)==4160 && offsetof(Inputs,delta)==4096 && sizeof(Sums)==512);
static_assert(sizeof(Weights)==3072 && offsetof(Weights,factors)==2048 && offsetof(Weights,row)==2560);
static_assert(alignof(Workspace)==64 && sizeof(Workspace)<=512*1024);

#ifndef LLMCPU_TEST_AVX2_ONLY
// Transpose the 16 output rows of a dense Q4_K tile. With one row per
// lane, VNNI consumes signed Q8_K inputs directly. The ordinary tile
// uses a bias and a compensating sum for the opposite operand order.
struct alignas(64) WidePanel {
    uint8_t x[max_tokens/8][2368];
    uint8_t w[5248];
    float acc[max_rows*max_tokens];
};
static_assert(sizeof(WidePanel)<=512*1024 && offsetof(WidePanel,acc)%64==0);

bool wide_enabled() {
    static const bool use=[] {
        const auto * s=std::getenv("LLMCPU_FOLD4_W16");
        return s && !std::strcmp(s,"1") && llmcpu_avx512() && llmcpu_use_fold4();
    }();
    return use;
}

bool wide_shape(int blocks, int rows, int tokens) {
    // With wide K, switch only for a short tile where groups of
    // eight need less padding than the ordinary groups of sixteen.
    return rows%16==0 && (blocks<=10 || (blocks<=38 && tokens<=40 && (tokens-1)%16<8));
}

bool product16(WidePanel & panel, int blocks, int rows, int tokens, const char * weights,
               const char * input, float * dst, size_t pitch) {
    const auto dot=tiled_fma ? llmcpu_f4w_fma_512 : llmcpu_f4w_tile_512;
    const int groups=(tokens+7)/8;
    const int row_bytes=blocks*weight_bytes;
    const size_t token_bytes=size_t(blocks)*input_bytes;
    const char * src[max_tokens];
    for (int j=0; j<groups*8; ++j) src[j]=input+std::min(j,tokens-1)*token_bytes;
    std::fill_n(panel.acc,rows*8*groups,0.f);
    for (int k=0; k<blocks; ++k) {
        // A prequantized input may carry arbitrary signed sums. A pair
        // that would overflow int16 declines the entire private tile.
        if (llmcpu_f4x8(groups,panel.x,src,size_t(k)*input_bytes)) return false;
        for (int i=0; i<rows; i+=16) {
            const char * w=weights+size_t(i)*row_bytes+size_t(k)*weight_bytes;
            if (row_bytes>=4096 && i+16<rows) {
                for (int r=16; r<32; ++r)
                    for (int off=0; off<weight_bytes; off+=64)
                        _mm_prefetch(w+size_t(r)*row_bytes+off,_MM_HINT_T0);
            }
            llmcpu_f4w16(row_bytes,panel.w,w);
            dot(groups,panel.acc+i,panel.w,panel.x,rows*4);
        }
    }
    for (int j=0; j<tokens; ++j)
        std::memcpy(dst+j*pitch,panel.acc+j*rows,size_t(rows)*sizeof(float));
    return true;
}
#endif

struct Kernels {
    decltype(llmcpu_fold4_x16_avx2) * input;
    decltype(llmcpu_fold4_w8_avx2) * weight;
    decltype(llmcpu_fold4_tile_avx2) * tile;
    decltype(llmcpu_fold4_store16_avx2) * store;
    const char * isa;
};

// Q4_K and Q5_K share the 32-code subgroup and minimum layout.
// VNNI can reuse the same signed dword accumulators. Only plain
// AVX2 needs a shorter accumulation interval for 5-bit codes.
template<bool Five=false>
const Kernels & kernels() {
    static const Kernels selected = [] {
        const auto narrow_pack=Five ? llmcpu_fold5_w8_avx2 : llmcpu_fold4_w8_avx2;
#ifndef LLMCPU_TEST_AVX2_ONLY
        if (llmcpu_avx512()) {
            auto pack = [](int groups, void * codes, const char * const * src, size_t offset, void * sums) {
                llmcpu_fold6_x16(groups,codes,src,offset);
                llmcpu_fold4_sums16(groups,sums,src,offset);
            };
            return Kernels{pack, Five ? llmcpu_fold5_w8 : llmcpu_fold4_w8,
                           tiled_fma ? llmcpu_fold4_fma_512 : llmcpu_fold4_tile_512,
                           llmcpu_fold6_store16, "AVX-512 VNNI"};
        }
        if (llmcpu_vnni()) {
            return Kernels{llmcpu_fold4_x16_avx2, narrow_pack,
                           tiled_fma ? llmcpu_fold4_fma_vnni : llmcpu_fold4_tile_vnni,
                           llmcpu_fold4_store16_avx2, "AVX-VNNI"};
        }
#endif
        const auto tile=Five ? (tiled_fma ? llmcpu_fold5_fma_avx2 : llmcpu_fold5_tile_avx2) :
                               (tiled_fma ? llmcpu_fold4_fma_avx2 : llmcpu_fold4_tile_avx2);
        return Kernels{llmcpu_fold4_x16_avx2, narrow_pack, tile, llmcpu_fold4_store16_avx2, "AVX2"};
    }();
    return selected;
}

template<int Bytes>
const float * accumulate(Workspace & panel, int blocks, int rows, int groups,
                         const char * weights, const char * const * src) {
    const int row_bytes = blocks*Bytes;
    const auto & ops = kernels<Bytes==q5_bytes>();
    std::fill_n(panel.acc,rows*16*groups,0.f);
    for (int k=0; k<blocks; ++k) {
        const size_t offset = size_t(k)*input_bytes;
        ops.input(groups,panel.x,src,offset,panel.b);
        for (int i=0; i<rows; i+=8) {
            const char * w = weights+size_t(i)*row_bytes+size_t(k)*Bytes;
            if (row_bytes>=4096 && i+8<rows) {
                for (int r=8; r<16; ++r) {
                    const char * next = w+size_t(r)*row_bytes;
                    for (int off=0; off<Bytes; off+=64) _mm_prefetch(next+off,_MM_HINT_T0);
                }
            }
            ops.weight(row_bytes,&panel.w,w);
            ops.tile(groups,panel.acc+i*16,&panel.w,panel.x,rows*64,panel.b);
        }
    }
    return panel.acc;
}

void product(Workspace & panel, int blocks, int rows, int tokens,
             const char * weights, const char * input, float * dst, size_t pitch, bool five) {
    const int groups = (tokens+15)/16;
    const size_t token_bytes = size_t(blocks)*input_bytes;
    const char * src[max_tokens];
    src[0] = input;
    for (int j=1; j<groups*16; ++j) src[j] = input+std::min(j,tokens-1)*token_bytes;
    const auto apply=five ? accumulate<q5_bytes> : accumulate<weight_bytes>;
    apply(panel,blocks,rows,groups,weights,src);
    const auto store = kernels().store;
    for (int j=0; j<tokens; j+=16) {
        const float * tile = panel.acc+j*rows;
        const int count = std::min(16,tokens-j);
        const int full = count==16 ? rows/16*16 : 0;
        if (full) store(full,dst+j*pitch,tile,pitch*4);
        for (int t=0; t<count; ++t)
            for (int i=full; i<rows; ++i) dst[(j+t)*pitch+i] = tile[i*16+t];
    }
}

int setting(const char * name, int fallback, int low, int high, int unit) {
    const auto * s = std::getenv(name);
    if (!s || !*s) return fallback;
    char * end = nullptr;
    const long v = std::strtol(s,&end,10);
    return !*end && v>=low && v<=high && v%unit==0 ? int(v) : fallback;
}
} // namespace

// Run only after GGML has converted all activations and published its
// queue at the original barrier. Decline before taking the first ticket.
static bool folded_product(ggml_type type, const ggml_compute_params * p, const ggml_tensor * dst,
                            void * workspace, size_t capacity, int row_tile,
                            int token_tile, int tail_tasks) {
    const auto * w = dst->src[0];
    const auto * x = dst->src[1];
    if (!workspace || capacity < sizeof(Workspace) || uintptr_t(workspace)%64 ||
        row_tile < 32 || row_tile > max_rows || row_tile%32 ||
        token_tile < 16 || token_tile > max_tokens || token_tile%16 || tail_tasks < 0 || tail_tasks > 16 ||
        p->nth < 1 || p->nth > 1024 || p->ith < 0 || p->ith >= p->nth ||
        !w || !x || !w->data || !x->data || !dst->data || w->extra ||
        w->type != type || dst->type != GGML_TYPE_F32 ||
        (x->type != GGML_TYPE_F32 && x->type != GGML_TYPE_Q8_K) ||
        !ggml_is_matrix(w) || !ggml_is_matrix(x) || !ggml_is_matrix(dst) ||
        !ggml_is_contiguous(w) || dst->nb[0] != 4 || dst->nb[1]%4 ||
        w->ne[0] < 256 || w->ne[0]%256 || w->ne[0] > 1048576 ||
        w->ne[1] < 8 || w->ne[1]%8 || w->ne[1] > 1048576 ||
        x->ne[1] < 8 || x->ne[1] > 65536 || x->ne[0] != w->ne[0] ||
        dst->ne[0] != w->ne[1] || dst->ne[1] != x->ne[1] ||
        dst->nb[1] < size_t(w->ne[1])*4 || dst->nb[1] > SIZE_MAX/size_t(x->ne[1])) return false;
    const bool five=type==GGML_TYPE_Q5_K;
    const int bytes=five ? q5_bytes : weight_bytes;
    const int blocks = int(w->ne[0]/256);
    const int m = int(w->ne[1]), n = int(x->ne[1]);
    const bool direct = x->type == GGML_TYPE_Q8_K;
    if (direct ? !ggml_is_contiguous(x) : !p->wdata || p->wsize < size_t(blocks)*input_bytes*n)
        return false;
    const auto * input = static_cast<const char *>(direct ? x->data : p->wdata);
    const auto * weights = static_cast<const char *>(w->data);
    const size_t pitch = dst->nb[1]/4;
    const llmcpu::MatrixPlan schedule(m,n,32,row_tile,token_tile,p->nth,tail_tasks);
#ifndef LLMCPU_TEST_AVX2_ONLY
    const bool wide=!five && !p->use_ref && capacity>=sizeof(WidePanel) && wide_enabled();
#endif
    for (int job=p->ith; job<schedule.jobs;
            job=p->threadpool ? ggml_threadpool_chunk_add(p->threadpool,1) : job+p->nth) {
        const auto r = schedule[job];
        const auto * a=weights+size_t(r.row)*blocks*bytes;
        const auto * b=input+size_t(r.col)*blocks*input_bytes;
        auto * c=static_cast<float *>(dst->data)+r.col*pitch+r.row;
#ifndef LLMCPU_TEST_AVX2_ONLY
        if (wide && wide_shape(blocks,r.rows,r.cols)) {
            auto * transposed=::new (workspace) WidePanel;
            if (product16(*transposed,blocks,r.rows,r.cols,a,b,c,pitch)) {
                static const bool traced=std::getenv("LLMCPU_TRACE") &&
                    std::fprintf(stderr,"llmcpu Q4_K dense 16x8 AVX-512 VNNI\n");
                (void)traced;
                continue;
            }
        }
#endif
        auto * panel=::new (workspace) Workspace;
        product(*panel,blocks,r.rows,r.cols,a,b,c,pitch,five);
    }
    return true;
}

extern "C" bool llmcpu_fold4_product(const ggml_compute_params * p, const ggml_tensor * dst,
                                      void * workspace, size_t capacity, int row_tile,
                                      int token_tile, int tail_tasks) {
    return folded_product(GGML_TYPE_Q4_K,p,dst,workspace,capacity,row_tile,token_tile,tail_tasks);
}

extern "C" bool llmcpu_fold5_product(const ggml_compute_params * p, const ggml_tensor * dst,
                                      void * workspace, size_t capacity, int row_tile,
                                      int token_tile, int tail_tasks) {
    return llmcpu_use_fold5() &&
        folded_product(GGML_TYPE_Q5_K,p,dst,workspace,capacity,row_tile,token_tile,tail_tasks);
}

extern "C" bool llmcpu_tiled4(const ggml_compute_params * p, ggml_tensor * dst, void * ws, size_t capacity) {
    if (!llmcpu_use_fold4()) return false;
    static const int rows = setting("LLMCPU_FOLD4_ROWS",128,32,max_rows,32);
    static const int tokens = setting("LLMCPU_FOLD4_TOKENS",256,16,max_tokens,16);
    static const int tail = setting("LLMCPU_FOLD4_TAIL",2,0,16,1);
    if (!llmcpu_fold4_product(p,dst,ws,capacity,rows,tokens,tail)) return false;
    static const bool traced = std::getenv("LLMCPU_TRACE") &&
        std::fprintf(stderr,"llmcpu Q4_K tiled %s %dx%d %s tail %d\n",
                     kernels().isa,rows,tokens,tiled_fma ? "fma" : "separate",tail);
    (void)traced;
    return true;
}

extern "C" bool llmcpu_fold4_routed(int blocks, const char * weights, size_t stride, int64_t rows,
                                    const llmcpu_row * vectors, int count, void * workspace, size_t capacity) {
    if (!llmcpu::folded_routes<weight_bytes>(blocks,weights,stride,rows,vectors,count,workspace,capacity,
                                             accumulate<weight_bytes>,llmcpu_fold4_scatter16_avx2))
        return false;
    static const bool trace = std::getenv("LLMCPU_TRACE") &&
        std::fprintf(stderr,"llmcpu Q4_K routed tiled %s\n",kernels().isa);
    (void)trace;
    return true;
}

extern "C" bool llmcpu_tiled5(const ggml_compute_params * p, ggml_tensor * dst, void * ws, size_t capacity) {
    if (!llmcpu_fold5_product(p,dst,ws,capacity,128,256,2)) return false;
    static const bool traced = std::getenv("LLMCPU_TRACE") &&
        std::fprintf(stderr,"llmcpu Q5_K tiled %s 128x256 %s tail 2\n",
                     kernels<true>().isa,tiled_fma ? "fma" : "separate");
    (void)traced;
    return true;
}

extern "C" bool llmcpu_fold5_routed(int blocks, const char * weights, size_t stride, int64_t rows,
                                    const llmcpu_row * vectors, int count, void * workspace, size_t capacity) {
    if (!llmcpu_use_fold5() ||
        !llmcpu::folded_routes<q5_bytes>(blocks,weights,stride,rows,vectors,count,workspace,capacity,
                                         accumulate<q5_bytes>,llmcpu_fold4_scatter16_avx2))
        return false;
    static const bool trace = std::getenv("LLMCPU_TRACE") &&
        std::fprintf(stderr,"llmcpu Q5_K routed tiled %s\n",kernels<true>().isa);
    (void)trace;
    return true;
}
