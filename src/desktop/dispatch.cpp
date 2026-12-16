// Interpose only on the exact ggml layouts used by kquants.S.
// Unchanged AVX2 implementations remain linked for A/B tests and fallback.
#include "cpu.hpp"
#include "repack.h"
#include "ggml-cpu.h"
#include "rows.h"
#include "rows_512.hpp"
#include "q8tile_512.hpp"
#include "q4rows_512.hpp"
#include "mxrows_512.hpp"
#ifndef LLMCPU_TEST_AVX2_ONLY
#include "mxtriple_512.hpp"
#endif
#include "routes.hpp"
#include "tiles.hpp"
#include "palette.hpp"
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <immintrin.h>

static_assert(sizeof(block_q4_0x8) == 144 && offsetof(block_q4_0x8, qs) == 16);
static_assert(QK_K == 256 && sizeof(block_q4_Kx8) == 1152 && offsetof(block_q4_Kx8, qs) == 128);
static_assert(sizeof(block_q4_K) == 144 && offsetof(block_q4_K, scales) == 4 && offsetof(block_q4_K, qs) == 16);
static_assert(sizeof(block_q6_K) == 210 && offsetof(block_q6_K, scales) == 192);
static_assert(sizeof(block_q8_K) == 292 && offsetof(block_q8_K, bsums) == 260);
static_assert(sizeof(block_q8_Kx4) == 1168 && offsetof(block_q8_Kx4, bsums) == 1040);
static_assert(QK5_0 == 32 && sizeof(block_q5_0) == 22 && offsetof(block_q5_0, qs) == 6);
static_assert(QK8_0 == 32 && sizeof(block_q8_0) == 34 && offsetof(block_q8_0, qs) == 2);
static_assert(sizeof(llmcpu_row) == 16 && offsetof(llmcpu_row, input) == 0);
static_assert(QK_MXFP4==32 && sizeof(block_mxfp4)==17 && offsetof(block_mxfp4,qs)==1);
static_assert(sizeof(block_mxfp4x8)==136 && offsetof(block_mxfp4x8,qs)==8);

extern "C" {
void llmcpu_pack_mxfp4(int, void *, const void *, size_t, int);
void stock_mxfp4(int, float *, size_t, const void *, const void *, int, int);
void llmcpu_mxfp4_512(int, float *, const void *, const void *, int);
llmcpu_route_fn llmcpu_mxfp4_route2_512, llmcpu_mxfp4_route3_512, llmcpu_mxfp4_route4_512;
void llmcpu_q4k(int, float *, const void *, const void *, int);
void llmcpu_q4k_avx2(int, float *, const void *, const void *, int);
void llmcpu_q4k_quad_avx2(int, float *, const void *, const void *, int, void *);
void llmcpu_q4k_quad_avx2_prepared(int, float *, const void *, const void *, int, void *);
void llmcpu_q4k_512(int, float *, const void *, const void *, int);
void llmcpu_q4k_packed8_512(int, float *, const void *, const void *, int);
void llmcpu_q4k_packed16_512(int, float *, const void *, const void *, int);
void llmcpu_q4k_quad_512(int, float *, const void *, const void *, int, void *);
void llmcpu_q4k_quad_512_prepared(int, float *, const void *, const void *, int, void *);
llmcpu_route_fn llmcpu_q4k_route2_512, llmcpu_q4k_route3_512;
llmcpu_route_fn llmcpu_q4k_route2_avx2, llmcpu_q4k_route3_avx2;
llmcpu_route_fn llmcpu_q4k_route4_avx2, llmcpu_q4k_route4_avx2_prepared;
llmcpu_route_fn llmcpu_q4k_route4_512, llmcpu_q4k_route4_512_prepared;
void llmcpu_q4k_records(int, float *, const void *, const void *, int);
void llmcpu_q4k_split(int, float *, const void *, const void *, int);
void llmcpu_q4k_quad(int, float *, const void *, const void *, int, void *);
void llmcpu_q4k_quad_prepared(int, float *, const void *, const void *, int, void *);
void llmcpu_q6k_five(int, float *, const void *, const void *, int);
void llmcpu_q6k_eight(int, float *, const void *, const void *, int);
void llmcpu_q6k_quad(int, float *, const void *, const llmcpu_row *);
void llmcpu_q6k(int, float *, const void *, const void *);
void llmcpu_q6k_512(int, float *, const void *, const void *);
void llmcpu_q6k_pair(int, float *, const void *, const void *, float *, const void *);
void llmcpu_q5(int, float *, const void *, const void *);
void llmcpu_q8(int, float *, const void *, const void *);
void llmcpu_q5x4_pair(int, float *, const void *, const void *, int, const void *);
void llmcpu_q8x4_pair(int, float *, const void *, const void *, int, const void *);
uint32_t llmcpu_prepare32(int, void *, const void *, int);
void llmcpu_stream8(int, float *, const void *, const void *, int);
void llmcpu_stream5(int, float *, const void *, const void *, int);
void llmcpu_stream8_ahead(int, float *, const void *, const void *, int);
void llmcpu_stream5_ahead(int, float *, const void *, const void *, int);
uint32_t llmcpu_prepare32_mantissa(int, void *, const void *, int);
void llmcpu_palette_four(int, float *, const void *, const void *, int, const void *);
void llmcpu_joint_four(int, float *, const void *, const void *, int, const void *);
uint32_t llmcpu_prepare4_mantissa(int, void *, const llmcpu_row *, int);
uint32_t llmcpu_prepare3(int, void *, const llmcpu_row *, int);
void llmcpu_q5_three(int, float *, const void *, const void *, int);
void llmcpu_q8_three(int, float *, const void *, const void *, int);
void llmcpu_q5_four(int, float *, const void *, const void *, int);
void llmcpu_q8_four(int, float *, const void *, const void *, int);
uint32_t llmcpu_prepare8_mantissa(int, void *, const llmcpu_row *, int);
void llmcpu_q5_eight(int, float *, const void *, const void *);
void llmcpu_q8_eight(int, float *, const void *, const void *);
void llmcpu_q5x4_offset(int, float *, const void *, const void *, int, const void *);
void llmcpu_q8x4_offset(int, float *, const void *, const void *, int, const void *);
void llmcpu_q5x4_offset_pair(int, float *, const void *, const void *, int, const void *);
void llmcpu_q8x4_offset_pair(int, float *, const void *, const void *, int, const void *);
void stock_q40(int, float *, size_t, const void *, const void *, int, int);
void stock_q4k(int, float *, size_t, const void *, const void *, int, int);
void stock_q4k_batch(int, float *, size_t, const void *, const void *, int, int);
void stock_q4raw(int, float *, size_t, const void *, size_t, const void *, size_t, int);
void llmcpu_q4raw_prep_avx2(int, void *, const void *);
using q4raw_dot_fn = void(int, float *, const void *, const void *);
using q4raw_strip_fn = void(int, float *, const void *, const void *, int, size_t);
q4raw_dot_fn llmcpu_q4raw_avx2;
q4raw_strip_fn llmcpu_q4raw_strip_avx2;
void llmcpu_q4m_prepare(int, void *, const void *, void *, int);
using q4m_fn = void(int, const llmcpu_row *, const void *, const void *, int, size_t);
q4m_fn llmcpu_q4m_avx2_2, llmcpu_q4m_avx2_3, llmcpu_q4m_avx2_4;
#ifndef LLMCPU_TEST_AVX2_ONLY
q4raw_dot_fn llmcpu_q4raw_vnni;
q4raw_strip_fn llmcpu_q4raw_strip_vnni;
q4m_fn llmcpu_q4m_vnni_2, llmcpu_q4m_vnni_3, llmcpu_q4m_vnni_4;
#endif
void stock_q6k(int, float *, size_t, const void *, size_t, const void *, size_t, int);
void stock_q5(int, float *, size_t, const void *, size_t, const void *, size_t, int);
void stock_q8(int, float *, size_t, const void *, size_t, const void *, size_t, int);
}

// Eight 17-byte MXFP4 blocks become eight exponents followed by
// the low and high 8-byte halves of all eight rows. Only read the
// exact 16-byte payload, even in the last block of the last expert.
extern "C" void llmcpu_pack_mxfp4(int blocks, void * dst, const void * src, size_t stride, int tiles) {
    auto out = static_cast<unsigned char *>(dst);
    auto in = static_cast<const unsigned char *>(src);
    for (int t = 0; t < tiles; ++t, in += 8*stride) {
        for (int i = 0; i < blocks; ++i, out += sizeof(block_mxfp4x8)) {
            const auto p = in + i*sizeof(block_mxfp4);
            uint64_t exponents = 0;
            for (int r = 0; r < 8; ++r) exponents |= uint64_t(p[r*stride]) << (r*8);
            std::memcpy(out, &exponents, sizeof exponents);
            auto load = [&](int r) {
                return _mm_loadu_si128(reinterpret_cast<const __m128i *>(p+1+r*stride));
            };
            for (int r = 0; r < 8; r += 4) {
                auto even = _mm256_set_m128i(load(r+2),load(r));
                auto odd  = _mm256_set_m128i(load(r+3),load(r+1));
                _mm256_storeu_si256(reinterpret_cast<__m256i *>(out+8+r*8),_mm256_unpacklo_epi64(even,odd));
                _mm256_storeu_si256(reinterpret_cast<__m256i *>(out+72+r*8),_mm256_unpackhi_epi64(even,odd));
            }
        }
    }
}

// These controls are read once, before any ggml workers start. A setting
// can restrict the detected ISA, never enable a missing CPU or OS feature.
namespace {
#ifdef LLMCPU_TEST_AVX2_ONLY
constexpr llmcpu::Features cpu{};
#else
const auto cpu = llmcpu::detect();
#endif
const bool allow_vnni = [] {
    const char * mode = std::getenv("LLMCPU_VNNI");
    return !mode || std::strcmp(mode, "0") != 0;
}();
const int vector_width = [] {
    const char * mode = std::getenv("LLMCPU_AVX512");
    if (!allow_vnni || !cpu.evex() || (mode && !std::strcmp(mode, "0"))) return 0;
    return mode && !std::strcmp(mode, "256") ? 256 : 512;
}();
}

// Tested by the assembly entry points. Prefer VEX for existing 256-bit
// kernels when both instruction encodings are available.
extern "C" const bool llmcpu_use_vl = vector_width && !cpu.vex();

extern "C" bool llmcpu_vnni() {
    return (allow_vnni && cpu.vex()) || llmcpu_use_vl;
}

extern "C" bool llmcpu_avx512() {
    return vector_width == 512;
}

// Core type is only a tuning hint. CPUID.1A reports the current logical
// processor, so query it on the worker after the pool sets its affinity.
// Migration can change the preferred layout but never the reduction order.
llmcpu::WorkerCore llmcpu::worker_core() {
    static thread_local const WorkerCore core=[] {
        unsigned leaf;
#ifdef _WIN32
        int regs[4];
        __cpuidex(regs,0,0);
        if (regs[0]<0x1a) return WorkerCore::unknown;
        __cpuidex(regs,7,0);
        if (!(regs[3] & (1<<15))) return WorkerCore::unknown;
        __cpuidex(regs,0x1a,0);
        leaf=static_cast<unsigned>(regs[0]);
#else
        unsigned b,c,d;
        if (!__get_cpuid_count(7,0,&leaf,&b,&c,&d) || !(d & (1u<<15)) ||
                !__get_cpuid_count(0x1a,0,&leaf,&b,&c,&d)) return WorkerCore::unknown;
#endif
        switch (leaf>>24) {
            case 0x40: return WorkerCore::performance;
            case 0x20: return WorkerCore::efficiency;
            default: return WorkerCore::unknown;
        }
    }();
    return core;
}

static bool enabled(const char * kernel, bool needs_vnni = true) {
    const auto stock = std::getenv("LLMCPU_STOCK");
    const bool use = !(stock && std::strcmp(stock, "1") == 0) && (!needs_vnni || llmcpu_vnni());
    if (std::getenv("LLMCPU_TRACE")) {
        // Existing report parsers key on the operator group "AVX-VNNI".
        // Report its actual instruction encoding separately.
        if (use && needs_vnni && llmcpu_use_vl) {
            static const int logged = std::fprintf(stderr, "llmcpu VNNI encoding AVX-512VL\n");
            (void) logged;
        }
        std::fprintf(stderr, "llmcpu %s %s\n", kernel, use ? (needs_vnni ? "AVX-VNNI" : "AVX2-FMA") : "stock");
        std::fflush(stderr);
    }
    return use;
}

#include "q8k_quant.inc"

extern "C" bool llmcpu_use_fold6() {
    static const bool use = [] {
        const auto * env = std::getenv("LLMCPU_FOLD6");
        return (!env || std::atoi(env) == 1) && enabled("Q6_K_folded",llmcpu_vnni());
    }();
    return use;
}

static int tile_parameter(const char * key, int fallback, int minimum, int maximum, int multiple) {
    const char * s = std::getenv(key);
    const int x = s ? std::atoi(s) : -1;
    return x >= minimum && x <= maximum && x%multiple == 0 ? x : fallback;
}

const llmcpu::Schedule * llmcpu::q4_schedule(int width, int rows, int tokens) {
    static const int mode = [] {
        const char * s = std::getenv("LLMCPU_Q4_TILES");
        return s && std::atoi(s) && enabled("Q4_K_tiles") ? std::atoi(s)&3 : 0;
    }();
    if (!(mode & (tokens < 4 ? 2 : 1)) || width < 256 || width%256 || rows < 8 || tokens < 1)
        return nullptr;
    static const Schedule plan = [] {
        Schedule q = {tile_parameter("LLMCPU_Q4_TILE_ROWS",64,8,1024,8),
                        tile_parameter("LLMCPU_Q4_TILE_TOKENS",96,4,2048,4),
                        tile_parameter("LLMCPU_Q4_TILE_TAIL",2,0,16,1)};
        if (std::getenv("LLMCPU_TRACE"))
            std::fprintf(stderr,"llmcpu 2D Q4_K AVX-VNNI %dx%d tail %d\n",q.rows,q.tokens,q.tail);
        return q;
    }();
    return &plan;
}

const llmcpu::Schedule * llmcpu::q8_schedule(int width, int rows, int tokens) {
    static const int mode = [] {
        const char * value = std::getenv("LLMCPU_Q8_TILES");
        const int plan = value ? std::atoi(value) : 0;
        return (plan == 1 || plan == 2) && enabled("Q8_0_tiles") ? plan : 0;
    }();
    if (!mode || width < 32 || width > 8192 || width%32 ||
        rows < 8 || rows > 524288 || rows%4 || tokens < 8 || tokens > 8192) return nullptr;
    if (mode == 2) {
        const Schedule * plan = q8_by_shape(width, rows, tokens);
        if (plan) {
            static const bool traced = [] {
                if (std::getenv("LLMCPU_TRACE"))
                    std::fprintf(stderr,"llmcpu 2D Q8_0 AVX-VNNI shape\n");
                return true;
            }();
            (void)traced;
        }
        return plan;
    }
    static const Schedule plan = [] {
        Schedule q = {tile_parameter("LLMCPU_Q8_TILE_ROWS",64,8,1024,8),
                      tile_parameter("LLMCPU_Q8_TILE_TOKENS",32,8,64,4),
                      tile_parameter("LLMCPU_Q8_TILE_TAIL",2,0,16,1)};
        if (std::getenv("LLMCPU_TRACE"))
            std::fprintf(stderr,"llmcpu 2D Q8_0 AVX-VNNI %dx%d tail %d\n",q.rows,q.tokens,q.tail);
        return q;
    }();
    return &plan;
}

extern "C" bool llmcpu_parallel_unary(int64_t count) {
    static const int mode = [] {
        const char * stock = std::getenv("LLMCPU_STOCK");
        if (!stock || std::strcmp(stock, "0")) return 0;
        const char * option = std::getenv("LLMCPU_UNARY");
        return option ? std::atoi(option) : 2;
    }();
    if (mode != 1 && (mode != 2 || count < 131072)) return false;
    static const bool traced = [] {
        if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr, "llmcpu parallel unary\n");
        return true;
    }();
    (void)traced;
    return true;
}

extern "C" bool llmcpu_use_f32() {
    static const bool use = !std::getenv("LLMCPU_NO_F32") && enabled("F32", false);
    return use;
}

extern "C" bool llmcpu_use_bf16() {
    static const bool use = !std::getenv("LLMCPU_NO_BF16") && enabled("BF16", false);
    return use;
}

// The trap build keeps the upstream dispatch as a separate control.
static bool q4_enabled(const char * name) {
#ifdef LLMCPU_TEST_AVX2_ONLY
    return enabled(name);
#else
    return enabled(name, llmcpu_vnni());
#endif
}

extern "C" bool llmcpu_use_routed() {
    static const bool use = !std::getenv("LLMCPU_NO_PAIRS") && q4_enabled("Q4_K_expert_pair");
    return use;
}

// ggml also builds without the model loader (e.g. the kernel tests).
// The loader installs its read-ahead hook only for mapped expert weights.
#ifdef __linux__
static std::atomic<llmcpu_after_hint_fn *> after_hint{nullptr};
extern "C" void llmcpu_set_after_hint(llmcpu_after_hint_fn * fn) {
    after_hint.store(fn,std::memory_order_release);
}
extern "C" llmcpu_after_hint_fn * llmcpu_after_hint() {
    return after_hint.load(std::memory_order_acquire);
}
#endif
static std::atomic<llmcpu_hint_fn> hint_fn{nullptr};
extern "C" void llmcpu_set_hint(llmcpu_hint_fn fn) {
    hint_fn.store(fn, std::memory_order_release);
}
extern "C" void llmcpu_hint(const ggml_tensor * t, const int64_t * counts, int experts, const ggml_tensor * x) {
    if (auto fn = hint_fn.load(std::memory_order_acquire)) fn(t, counts, experts, x);
}

extern "C" int llmcpu_batch_min() {
    static const int threshold = [] {
        const char * env = std::getenv("LLMCPU_BATCH_MIN");
        const int n = env ? std::atoi(env) : 2;
        return n >= 2 && n <= 65536 ? n : 2;
    }();
    return threshold;
}

static thread_local llmcpu_verify_range verifying;

extern "C" llmcpu_verify_range llmcpu_get_verify() { return verifying; }
extern "C" void llmcpu_set_verify(llmcpu_verify_range range) { verifying = range; }

extern "C" int llmcpu_verification_mode() {
    static const int selected = [] {
        const auto * env = std::getenv("LLMCPU_STABLE");
        const auto * stock = std::getenv("LLMCPU_STOCK");
        const int mask = env && stock && !std::strcmp(stock, "0") ? std::atoi(env) : 0;
        if (mask && std::getenv("LLMCPU_TRACE"))
            std::fprintf(stderr, "llmcpu verification order %d\n", mask);
        return mask;
    }();
    return selected;
}

extern "C" bool llmcpu_stable(int64_t tokens, int kind) {
    return (kind & verifying.flags) && tokens == verifying.tokens && tokens >= 2 && tokens <= LLMCPU_VERIFY_LIMIT;
}

extern "C" bool llmcpu_verify_pool(int tokens, int decode_threads, int prompt_threads) {
    static const int minimum = [] {
        const char * env = std::getenv("LLMCPU_VERIFY_BATCH");
        const int n = env ? std::atoi(env) : 0;
        return n >= 2 && n <= LLMCPU_VERIFY_LIMIT ? n : LLMCPU_VERIFY_LIMIT+1;
    }();
    if (tokens < minimum || tokens > LLMCPU_VERIFY_LIMIT || decode_threads < 1 || prompt_threads <= decode_threads)
        return false;
    static const bool logged = [=] {
        if (std::getenv("LLMCPU_TRACE"))
            std::fprintf(stderr, "llmcpu verification pool %d workers, %d KV splits from %d tokens\n",
                         prompt_threads, decode_threads, minimum);
        return true;
    }();
    (void) logged;
    return true;
}

extern "C" bool llmcpu_private_kv(int tokens) {
    static const int threshold = [] {
        const auto * value = std::getenv("LLMCPU_PRIVATE_KV");
        const int n = value ? std::atoi(value) : 0;
        return n >= 2 && n <= LLMCPU_VERIFY_LIMIT ? n : LLMCPU_VERIFY_LIMIT+1;
    }();
    if (tokens < threshold) return false;
    static const bool logged = [] {
        if (std::getenv("LLMCPU_TRACE"))
            std::fprintf(stderr, "llmcpu private KV reduction from %d tokens\n",threshold);
        return true;
    }();
    (void) logged;
    return true;
}

extern "C" int llmcpu_route_size(int64_t tokens) {
    static const int grain = [] {
        const char * env = std::getenv("LLMCPU_ROUTE_ROWS");
        const int rows = env ? std::atoi(env) : 0;
        return rows >= 8 && rows <= 1024 && rows % 8 == 0 && enabled("expert_tasks") ? rows : 0;
    }();
    static const bool split_decode = std::getenv("LLMCPU_SPLIT_DECODE") != nullptr;
    return tokens >= llmcpu_batch_min() || split_decode || (verifying.kv_splits && llmcpu_stable(tokens,1)) ? grain : 0;
}

extern "C" bool llmcpu_balance_experts() {
    static const bool active = std::getenv("LLMCPU_ROUTE_BALANCE") && enabled("expert_buckets");
    return active;
}

extern "C" int llmcpu_route_slab() {
    static const int slab = [] {
        const char * env = std::getenv("LLMCPU_ROUTE_SLAB");
        const int rows = env ? std::atoi(env) : 0;
        return rows >= 8 && rows <= 256 && rows % 8 == 0 ? rows : 0;
    }();
    return slab;
}

extern "C" bool llmcpu_use_route3() {
    static const bool active = !std::getenv("LLMCPU_NO_ROUTE3") && q4_enabled("Q4_K_expert_triple");
    return active;
}

extern "C" bool llmcpu_use_route4() {
    static const bool active = !std::getenv("LLMCPU_NO_ROUTE4") && q4_enabled("Q4_K_expert_quad");
    return active;
}

extern "C" bool llmcpu_use_min4() {
    static const bool active = std::getenv("LLMCPU_MIN4") && enabled("Q4_K_folded_min");
    return active;
}

llmcpu_route_fn * llmcpu_route_kernel(int count, bool prepared, bool fold) {
#ifndef LLMCPU_TEST_AVX2_ONLY
    if (!llmcpu_vnni()) {
        static const bool trace = std::getenv("LLMCPU_TRACE") &&
            std::fprintf(stderr,"llmcpu Q4_K routed AVX2-FMA\n");
        (void)trace;
        if (count == 2) return llmcpu_q4k_route2_avx2;
        if (count == 3) return llmcpu_q4k_route3_avx2;
        return prepared ? llmcpu_q4k_route4_avx2_prepared : llmcpu_q4k_route4_avx2;
    }
    if (llmcpu_avx512() && !(fold && count == 4)) {
        static const bool trace = std::getenv("LLMCPU_TRACE") &&
            std::fprintf(stderr,"llmcpu Q4_K routed AVX-512 VNNI\n");
        (void)trace;
        if (count == 2) return llmcpu_q4k_route2_512;
        if (count == 3) return llmcpu_q4k_route3_512;
        return prepared ? llmcpu_q4k_route4_512_prepared : llmcpu_q4k_route4_512;
    }
#endif
    if (count == 2) return nullptr;
    if (count == 3) return llmcpu_q4k_route3;
    if (fold) return prepared ? llmcpu_q4k_min4_prepared : llmcpu_q4k_min4;
    return prepared ? llmcpu_q4k_route4_prepared : llmcpu_q4k_route4;
}

static bool use_mxfp4() {
    static const bool use = llmcpu_avx512() && !std::getenv("LLMCPU_NO_MXFP4") && enabled("MXFP4");
    return use;
}

llmcpu_mx_schedule llmcpu_mx_prefill(int64_t tokens, int64_t slots, int64_t rows,
                                      int experts, int workers) {
    static const int minimum = tile_parameter("LLMCPU_MX_PREFILL_MIN",32,2,65536,1);
    if (tokens<minimum || tokens>INT32_MAX || slots<1 || rows<8 || rows>INT32_MAX ||
        rows%8 || experts<1 || workers<2) return {};
    static const bool split = [] {
        const char * value = std::getenv("LLMCPU_MX_QUANT");
        return value && !std::strcmp(value,"1");
    }();
    static const int requested = [] {
        const char * value = std::getenv("LLMCPU_MX_ROUTE_ROWS");
        if (!value || std::getenv("LLMCPU_NO_PAIRS")) return 0;
        char * end;
        const long n = std::strtol(value,&end,10);
        return !*end && n>=8 && n<=1024 && n%8==0 ? int(n) : 0;
    }();
    const bool quantize = split && slots==1;
    // Reserve room for every worker to fetch one ticket past the last job.
    const int grain = requested && (rows+requested-1)/requested*experts <= INT32_MAX-workers
                      ? requested : 0;
    if ((!quantize && !grain) || !use_mxfp4()) return {};
    if (quantize) {
        static const bool trace = std::getenv("LLMCPU_TRACE") &&
            std::fprintf(stderr,"llmcpu MXFP4 packed quantization workers=%d tokens=%lld\n",
                         workers,(long long)tokens);
        (void)trace;
    }
    if (grain) {
        static const bool trace = std::getenv("LLMCPU_TRACE") &&
            std::fprintf(stderr,"llmcpu MXFP4 packed queue rows=%d workers=%d tokens=%lld\n",
                         grain,workers,(long long)tokens);
        (void)trace;
    }
    return {quantize,grain};
}

// Reuse the worker's dense/row-major activation panel. The packed
// expert and row-major paths are mutually exclusive.
alignas(64) static thread_local unsigned char row_panel[256*576];

llmcpu_route_fn * llmcpu_mx_route_kernel(int count) {
#ifndef LLMCPU_TEST_AVX2_ONLY
    static const bool use=use_mxfp4() && !std::getenv("LLMCPU_NO_PAIRS");
    if (use && count>=2 && count<=4) {
        static const bool trace=std::getenv("LLMCPU_TRACE") &&
            std::fprintf(stderr,"llmcpu MXFP4 routed AVX-512 VNNI\n");
        (void)trace;
        return count==2 ? llmcpu_mxfp4_route2_512 :
               count==3 ? llmcpu_mxfp4_route3_512 : llmcpu_mxfp4_route4_512;
    }
#else
    (void)count;
#endif
    return nullptr;
}

// Ordinary GGUF Q4_K has different integer lanes and FP32 reductions
// from CPU-repacked Q4_Kx8. Never substitute one layout for the other.
static bool raw_q4_requested() {
    const char * flag=std::getenv("LLMCPU_RAW_Q4");
    return !flag || !std::strcmp(flag,"1");
}

static bool use_q4raw() {
    static const bool use=raw_q4_requested() && enabled("Q4_K_raw",llmcpu_vnni());
    return use;
}

extern "C" bool llmcpu_use_fold4() {
    static const bool use=[] {
        const char * flag=std::getenv("LLMCPU_FOLD4");
        if (flag && std::strcmp(flag,"1")) return false;
        return use_q4raw();
    }();
    return use;
}

#include "q5raw.inc"

extern "C" bool llmcpu_use_fold5() {
    static const bool use=[] {
        const char * flag=std::getenv("LLMCPU_FOLD5");
        return (!flag || !std::strcmp(flag,"1")) && enabled("Q5_K_tiled",llmcpu_vnni());
    }();
    return use;
}

extern "C" bool llmcpu_use_pairs(ggml_type type, int64_t width, size_t stride, int64_t rows, int64_t count) {
    if (type==GGML_TYPE_Q4_K) {
        static const bool use=use_q4raw() && !std::getenv("LLMCPU_NO_PAIRS");
        return use && count>0 && rows>=8 && width>0 && width<=INT32_MAX && !(width%QK_K) &&
               stride>=size_t(width/QK_K)*sizeof(block_q4_K) && size_t(rows)<=SIZE_MAX/stride;
    }
    if (type==GGML_TYPE_Q5_K) {
        static const bool use=raw_q5().dot && !std::getenv("LLMCPU_NO_PAIRS");
        return use && count>0 && rows>=8 && width>0 && width<=INT32_MAX && !(width%QK_K) &&
               stride>=size_t(width/QK_K)*sizeof(block_q5_K) && size_t(rows)<=SIZE_MAX/stride;
    }
    if (type==GGML_TYPE_MXFP4) {
        static const bool use=use_mxfp4() && !std::getenv("LLMCPU_NO_PAIRS");
        return use && width>=64 && width<=8192 && !(width%64) && count>0 &&
               rows>=16 && !(rows%4) && stride>=size_t(width/32)*sizeof(block_mxfp4);
    }
    if (type == GGML_TYPE_Q6_K && count > 1 && width > 0 && width <= INT32_MAX &&
        width % QK_K == 0 && rows > 0) {
        static const bool use = !std::getenv("LLMCPU_NO_PAIRS") && !std::getenv("LLMCPU_NO_Q6_PAIR")
                                && enabled("Q6_K_pair");
        return use;
    }
    if ((type != GGML_TYPE_Q8_0 && type != GGML_TYPE_Q5_0) || count < 1 || rows < 4 ||
        rows % 4 || width <= 0 || width % 32 || width > INT32_MAX || stride > INT32_MAX) return false;
    static const bool use = !std::getenv("LLMCPU_NO_PAIRS") && enabled("32_value_rows");
    return use;
}

// llmcpu_use_pairs checks the block width and bounds rows*stride.
// Validate every range before packing any input or writing any score.
template<int Capacity>
static bool q4_buffers(int blocks, const char * weights, size_t stride, int64_t rows,
                       const llmcpu_row * vectors, int count) {
    if (count<2 || count>Capacity) return false;
    static_assert(offsetof(llmcpu_row,output)==8);
    struct Range {
        const void * p;
        size_t bytes;
        uintptr_t start() const { return reinterpret_cast<uintptr_t>(p); }
        bool valid() const { return p && start()<=UINTPTR_MAX-bytes; }
        bool overlaps(Range b) const {
            return start()<b.start()+b.bytes && b.start()<start()+bytes;
        }
    };
    const Range w{weights,size_t(rows-1)*stride+size_t(blocks)*sizeof(block_q4_K)};
    const Range descriptors{vectors,size_t(count)*sizeof(*vectors)};
    if (!w.valid() || !descriptors.valid() || descriptors.start()%alignof(llmcpu_row)) return false;
    const size_t read=size_t(blocks)*sizeof(block_q8_K), written=size_t(rows)*sizeof(float);
    Range x[Capacity], y[Capacity];
    for (int j=0; j<count; ++j) {
        x[j]={vectors[j].input,read};
        y[j]={vectors[j].output,written};
        if (!x[j].valid() || !y[j].valid() || y[j].overlaps(w) || y[j].overlaps(descriptors))
            return false;
        // An input can be shared. Protect all later groups from
        // modifications even when outputs are in a different order.
        if (y[j].overlaps(x[j])) return false;
        for (int i=0; i<j; ++i)
            if (y[j].overlaps(y[i]) || y[j].overlaps(x[i]) || y[i].overlaps(x[j])) return false;
    }
    return true;
}

extern "C" bool llmcpu_q4_batch(int64_t width, const char * weights, size_t stride, int64_t rows,
                                 const llmcpu_row * vectors, int count) {
    static const bool batch=[] {
        const char * mode=std::getenv("LLMCPU_Q4_RAW_BATCH");
        return mode && !std::strcmp(mode,"1") && !std::getenv("LLMCPU_NO_SGEMM") && !llmcpu_avx512();
    }();
    if (!batch || count<2 || count>8 || rows>INT32_MAX ||
        !llmcpu_use_pairs(GGML_TYPE_Q4_K,width,stride,rows,count)) return false;
    // llmcpu_use_pairs bounds rows*stride and requires complete Q4_K
    // blocks. Every prepared Q8_K block takes 256+16+16 bytes.
    const int blocks=int(width/QK_K);
    if (size_t(blocks)>sizeof(row_panel)/(2*288)) return false;
    if (!q4_buffers<8>(blocks,weights,stride,rows,vectors,count)) return false;

    static q4m_fn * const avx2[]={llmcpu_q4m_avx2_2,llmcpu_q4m_avx2_3,llmcpu_q4m_avx2_4};
    auto kernels=avx2;
    auto strip=llmcpu_q4raw_strip_avx2;
#ifndef LLMCPU_TEST_AVX2_ONLY
    static q4m_fn * const vnni[]={llmcpu_q4m_vnni_2,llmcpu_q4m_vnni_3,llmcpu_q4m_vnni_4};
    if (llmcpu_vnni()) {
        kernels=vnni;
        strip=llmcpu_q4raw_strip_vnni;
    }
#endif
    // Balance the groups, e.g. five inputs become 3+2. A singleton
    // can remain only when two inputs fill the worker's panel.
    const int limit=std::min(4,int(sizeof(row_panel)/(288*blocks)));
    int first=0;
    for (int groups=(count+limit-1)/limit; first+1<count; --groups) {
        const int n=(count-first+groups-1)/groups;
        for (int j=0; j<n; ++j)
            llmcpu_q4m_prepare(blocks,row_panel+256*j,vectors[first+j].input,row_panel+256*n+16*j,n);
        kernels[n-2](blocks,vectors+first,weights,row_panel,int(rows),stride);
        first+=n;
    }
    if (first<count) {
        llmcpu_q4raw_prep_avx2(blocks,row_panel,vectors[first].input);
        strip(blocks,vectors[first].output,weights,row_panel,int(rows),stride);
    }
    static const bool trace=[] {
        const char * flag=std::getenv("LLMCPU_TRACE");
        return flag && !std::strcmp(flag,"1") &&
               std::fprintf(stderr,"llmcpu Q4_K raw rows %s\n",llmcpu_vnni() ? "AVX-VNNI" : "AVX2")>0;
    }();
    (void)trace;
    return true;
}

// Gate the three prompt paths independently when tuning a particular CPU.
extern "C" bool llmcpu_joint_enabled(int count) {
    static const int mode = [] {
        const char * env = std::getenv("LLMCPU_JOINT_BATCH");
        return env ? std::atoi(env) : 0;
    }();
    return (mode & (count == 1 ? 1 : count <= 8 ? 2 : 4)) != 0;
}

// The caller checks CPU feature bits and groups only tokens routed to
// the same expert. Reject an unencodable matrix or exceptional activation
// before modifying the destination so the original kernel can run.
extern "C" bool llmcpu_palette_product(const ggml_tensor * w, int64_t expert, int64_t first,
                                        int64_t rows, const llmcpu_row * vector, int count) {
    if (!w->extra || count < 1 || count > 32 ||
        (w->type != GGML_TYPE_Q8_0 && w->type != GGML_TYPE_Q5_0) ||
        expert < 0 || expert >= w->ne[2] ||
        first < 0 || rows <= 0 || rows%4 || first > w->ne[1]-rows ||
        w->ne[0] < 32 || w->ne[0]%32 || w->ne[0] > 8192) return false;
    const auto & data = *static_cast<const llmcpu::PaletteData *>(w->extra);
    if (data.owner != w || data.original != w->data) return false;
    const int blocks = int(w->ne[0]/32);
    const void * tables = data.joint ? static_cast<const void *>(data.joint+expert) : data.tables;
    const int stride = blocks*(data.joint ? sizeof(llmcpu::JointBlock) : sizeof(llmcpu::PaletteBlock));
    const auto * weights = data.records + (expert*w->ne[1]+first)*stride;
    if (count > 1)
        return data.joint && llmcpu_joint_panel(blocks,rows,count,weights,stride,tables,vector);
    alignas(32) static thread_local unsigned char activation[256*96];
    if (llmcpu_prepare32(blocks,activation,vector->input,128)) return false;
    const auto fn = data.joint ? llmcpu_joint_four : llmcpu_palette_four;
    for (int64_t r=0; r<rows; r+=4)
        fn(blocks,vector->output+r,weights+stride*r,activation,stride,tables);
    if (data.joint) {
        static std::atomic<unsigned> seen{0};
        const unsigned bit = w->type == GGML_TYPE_Q5_0 ? 1 : 2;
        if (!(seen.load(std::memory_order_relaxed)&bit) && !(seen.fetch_or(bit)&bit) && std::getenv("LLMCPU_TRACE"))
            std::fprintf(stderr,"llmcpu joint %s palette decode\n",bit==1 ? "Q5_0" : "Q8_0");
    }
    if (w->type == GGML_TYPE_Q5_0) {
        static const bool trace = [] {
            if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr,"llmcpu exact Q5_0 palette decode\n");
            return true;
        }();
        (void) trace;
    } else {
        static const bool trace = [] {
            if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr,"llmcpu exact Q8_0 palette decode\n");
            return true;
        }();
        (void) trace;
    }
    return true;
}

// Bits 0 and 1 retain the original two- and four-column settings.
// Bit 2 adds triples. Bits 3 through 6 select five to eight columns.
extern "C" bool llmcpu_transpose_enabled(int count) {
    static const int mode=[] {
        const char * s=std::getenv("LLMCPU_Q8_TRANSPOSE");
        if (!s || !*s || s[0]<'0' || s[0]>'9') return 0;
        char * end=nullptr;
        const long m=std::strtol(s,&end,10);
        return *end || m>127 ? 0 : int(m);
    }();
    constexpr int masks[]={0,0,1,4,2,8,16,32,64};
    return count>=2 && count<=8 && (mode&masks[count]);
}

extern "C" const llmcpu_transpose_pair llmcpu_transpose_kernels[9]={
    {}, {},
    {llmcpu_q8_transpose2,llmcpu_q8_transpose2_ahead},
    {llmcpu_q8_transpose3,llmcpu_q8_transpose3_ahead},
    {llmcpu_q8_transpose4,llmcpu_q8_transpose4_ahead},
    {llmcpu_q8_transpose5,llmcpu_q8_transpose5_ahead},
    {llmcpu_q8_transpose6,llmcpu_q8_transpose6_ahead},
    {llmcpu_q8_transpose7,llmcpu_q8_transpose7_ahead},
    {llmcpu_q8_transpose8,llmcpu_q8_transpose8_ahead},
};

extern "C" uint32_t llmcpu_prepare_q8_transpose(int blocks, void * packed, const llmcpu_row * x, int count) {
    if (count<2 || count>8 || blocks<1 || blocks>256) return 1;
    const int first=count<4 ? 2 : 4;
    const auto prep=first==2 ? llmcpu_prepare_q8_transpose2 : llmcpu_prepare_q8_transpose4;
    const uint32_t invalid=prep(blocks,packed,x);
    if (invalid || first==count) return invalid;
    auto * next=static_cast<unsigned char *>(packed)+(64*first+32)*blocks;
    x+=first;
    switch (count-first) {
        case 1: return llmcpu_prepare32_mantissa(blocks,next,x->input,128);
        case 2: return llmcpu_prepare_q8_transpose2(blocks,next,x);
        case 3: {
            const llmcpu_row tail[]={x[0],x[1],x[2],x[2]};
            return llmcpu_prepare_q8_transpose4(blocks,next,tail);
        }
        default: return llmcpu_prepare_q8_transpose4(blocks,next,x);
    }
}

// The assembler uses offsets relative to the array of output pointers.
// Each pass starts from the same partials and walks consecutive blocks
// in their original order. There is no horizontal reduction between passes.
struct Q8Slice {
    float * ends[8];
    const unsigned char * tail;
    size_t skip;
    float * sums_end;
    int phase;                  // 0 initialize, 1 accumulate, 2 reduce
};
static_assert(offsetof(Q8Slice,ends)==0 && offsetof(Q8Slice,tail)==64 &&
              offsetof(Q8Slice,skip)==72 && offsetof(Q8Slice,sums_end)==80 &&
              offsetof(Q8Slice,phase)==88);
extern "C" {
typedef void q8_slice_fn(int, const Q8Slice *, const void *, const void *, int);
q8_slice_fn llmcpu_q8_slice3, llmcpu_q8_slice4, llmcpu_q8_slice5;
q8_slice_fn llmcpu_q8_slice6, llmcpu_q8_slice7, llmcpu_q8_slice8;
}

extern "C" bool llmcpu_q8_slices(int blocks, const char * weights, int rows,
                                 const llmcpu_row * vectors, int count, const unsigned char * panel) {
    // Two input panels use at most 27 KiB per pass. A further 8 KiB
    // holds 32 rows of unreduced sums, leaving space for weight loads.
    constexpr int width[]={0,0,0,108,96,72,60,48,48};
    constexpr int tail_pitch[]={0,0,0,96,0,96,160,288,288};
    constexpr q8_slice_fn * kernels[]={nullptr,nullptr,nullptr,
        llmcpu_q8_slice3,llmcpu_q8_slice4,llmcpu_q8_slice5,llmcpu_q8_slice6,
        llmcpu_q8_slice7,llmcpu_q8_slice8};
    if (count<3 || count>8 || blocks<=width[count] || blocks>256 || rows<1) return false;
    const int pitch=count==3 ? 160 : 288;
    const size_t stride=size_t(blocks)*34;
    alignas(32) float sums[32*64];
    Q8Slice plan{};
    for (int base=0; base<rows;) {
        const int n=std::min(32,rows-base);
        for (int j=0; j<count; ++j) plan.ends[j]=vectors[j].output+base+n;
        plan.sums_end=sums+n*64;
        for (int k=0; k<blocks; k+=width[count]) {
            const int length=std::min(width[count],blocks-k);
            plan.tail=panel+blocks*pitch+k*tail_pitch[count];
            plan.skip=(blocks-length)*34;
            plan.phase=k==0 ? 0 : k+length<blocks ? 1 : 2;
            kernels[count](length,&plan,weights+base*stride+k*34,panel+k*pitch,n);
        }
        base+=n;
    }
    return true;
}

static bool slice_inputs(int blocks, int count) {
    constexpr int bytes[]={0,0,160,256,288,384,448,576,576};
    if (count<3 || count>8 || blocks*bytes[count]<48*1024) return false;
    static const bool active=[] {
        const auto * s=std::getenv("LLMCPU_Q8_SLICE");
        return s && !std::strcmp(s,"1");
    }();
    return active && llmcpu::worker_core()==llmcpu::WorkerCore::performance;
}

extern "C" void llmcpu_q8_prepared(int blocks, const char * weights, size_t stride, int rows,
                                    const llmcpu_row * vectors, int count, const unsigned char * panel, int twin) {
    static const llmcpu_transpose_pair twin_kernels[]={
        {llmcpu_q8_twin,llmcpu_q8_twin_ahead}, {llmcpu_q8_integer,llmcpu_q8_integer_ahead}};
    if (!twin && slice_inputs(blocks,count) && stride==size_t(blocks)*34 &&
            llmcpu_q8_slices(blocks,weights,rows,vectors,count,panel)) {
        static const bool traced=enabled("Q8_0_slice");
        (void)traced;
    } else {
        const auto & kernel=twin ? twin_kernels[twin-1] : llmcpu_transpose_kernels[count];
        int front=std::max(0,rows-int((1600+stride-1)/stride));
        if (twin) front &= ~1;
        float * ends[8];
        if (front) {
            for (int i=0; i<count; ++i) ends[i]=vectors[i].output+front;
            kernel.ahead(blocks,ends,weights,panel,front);
        }
        for (int i=0; i<count; ++i) ends[i]=vectors[i].output+rows;
        kernel.plain(blocks,ends,weights+size_t(front)*stride,panel,rows-front);
    }
    static std::atomic<unsigned> seen{0};
    const unsigned bit=1u<<count;
    if (!(seen.load(std::memory_order_relaxed)&bit) && !(seen.fetch_or(bit,std::memory_order_relaxed)&bit)
            && std::getenv("LLMCPU_TRACE"))
        std::fprintf(stderr,"llmcpu Q8_0_transpose%d AVX-VNNI\n",count);
}

// b13171's x86 Q4_0, Q5_0 and Q8_0 dots share mul_sum_i8_pairs_float.
// Native AVX-VNNI-INT8 builds use a signed dot. In other builds PSIGNB
// negates the activation first, so -16 * -128 gives -2048 instead of
// +2048. Probe the linked C function once, after GGML's CPU initialization.
static bool signed_dot32() {
    static const bool direct=[] {
        block_q5_0 w{};
        block_q8_0 x{};
        w.d=x.d=0x3c00;
        x.qs[0]=-128;
        float y=0;
        stock_q5(32,&y,0,&w,0,&x,0,1);
        return y==2048.f;
    }();
    return direct;
}

extern "C" bool llmcpu_signed_q8_exception(int blocks, const void * input, size_t stride, int64_t count) {
    if (!signed_dot32()) return false;
    const auto min=_mm256_set1_epi8(-128);
    for (int64_t t=0; t<count; ++t) {
        const char * p=static_cast<const char *>(input)+t*stride;
        for (int i=0; i<blocks; ++i) {
            const auto q=_mm256_loadu_si256(reinterpret_cast<const __m256i *>(p+sizeof(block_q8_0)*i+2));
            if (_mm256_movemask_epi8(_mm256_cmpeq_epi8(q,min))) return true;
        }
    }
    return false;
}

extern "C" bool llmcpu_use_q40_large() {
    static const bool use=[] {
        const char * flag=std::getenv("LLMCPU_Q40_LARGE");
        return (!flag || !std::strcmp(flag,"1")) && llmcpu_avx512() && llmcpu_use_q40raw() &&
               !std::getenv("LLMCPU_NO_OFFSETS") && !std::getenv("LLMCPU_NO_GROUPS");
    }();
    return use;
}

extern "C" bool llmcpu_use_q50_prompt() {
    static const bool use=[] {
        const char * flag=std::getenv("LLMCPU_Q50_PROMPT");
        const char * stock=std::getenv("LLMCPU_STOCK");
        return (!flag || !std::strcmp(flag,"1")) && llmcpu_avx512() &&
            (!stock || std::strcmp(stock,"1")) && !std::getenv("LLMCPU_NO_PAIRS") &&
            !std::getenv("LLMCPU_NO_GROUPS") && !std::getenv("LLMCPU_NO_OFFSETS") &&
            !std::getenv("LLMCPU_NO_SGEMM");
    }();
    return use;
}

#ifdef LLMCPU_TEST_AVX2_ONLY
extern "C" int llmcpu_q50_prompt512(int, const char *, size_t, int, const llmcpu_row *, int) {
    return 0;
}
extern "C" int llmcpu_q40_prompt512(int, const char *, size_t, int, const llmcpu_row *, int) {
    return 0;
}
extern "C" int llmcpu_q8_prompt512(int, const char *, size_t, int, const llmcpu_row *, int) {
    return 0;
}
#else
extern "C" int llmcpu_q50_prompt512(int blocks, const char * weights, size_t stride, int rows,
                                    const llmcpu_row * vectors, int count) {
    if (!llmcpu_use_q50_prompt() || count<5) return 0;
    const int groups = std::min((std::min(count,64)+4)/16,llmcpu_q8t_cap<sizeof(row_panel)>(blocks,rows));
    if (!groups) {
        const int n=std::min(count,8);
        if (blocks>512 || !llmcpu_rows512(GGML_TYPE_Q5_0,blocks,weights,stride,rows,vectors,n,row_panel,true))
            return 0;
        return n;
    }
    const int done=std::min(count,16*groups);
    if (!llmcpu_q8t<5>(blocks,weights,stride,rows,vectors,groups,row_panel,done)) return 0;
    static const bool trace = std::getenv("LLMCPU_TRACE") &&
        std::fprintf(stderr,"llmcpu Q5_0 16-token prompt AVX-512 VNNI\n");
    (void)trace;
    return done;
}
extern "C" int llmcpu_q40_prompt512(int blocks, const char * weights, size_t stride, int rows,
                                    const llmcpu_row * vectors, int count) {
    if (!llmcpu_use_q40raw() || count<16) return 0;
    if (blocks>128) {
        // Stay inside row_panel. Two groups share each decoded weight
        // triple when both sets of unreduced FP32 sums fit.
        if (blocks>512 || !llmcpu_use_q40_large() || !weights || !vectors || count>64 ||
            rows<16 || rows>128 || stride<size_t(blocks)*18 || size_t(rows)>SIZE_MAX/stride)
            return 0;
        const int groups=(rows<=96 && count>=32) ? 2 : 1;
        for (int i=0; i<groups*16; ++i)
            if (!vectors[i].input || !vectors[i].output) return 0;
        const bool ok=groups==2 ? llmcpu_q40_split<2>(blocks,weights,stride,rows,vectors,row_panel)
                                : llmcpu_q40_split<1>(blocks,weights,stride,rows,vectors,row_panel);
        if (!ok) return 0;
        if (groups==2) {
            static const bool trace=std::getenv("LLMCPU_TRACE") &&
                std::fprintf(stderr,"llmcpu Q4_0 split prompt x2 AVX-512 VNNI\n");
            (void)trace;
        } else {
            static const bool trace=std::getenv("LLMCPU_TRACE") &&
                std::fprintf(stderr,"llmcpu Q4_0 split prompt x1 AVX-512 VNNI\n");
            (void)trace;
        }
        return 16*groups;
    }
    const int groups = std::min(count/16,llmcpu_q8t_cap<sizeof(row_panel)>(blocks,rows));
    if (!llmcpu_q8t<4>(blocks,weights,stride,rows,vectors,groups,row_panel)) return 0;
    static const bool trace = std::getenv("LLMCPU_TRACE") &&
        std::fprintf(stderr,"llmcpu Q4_0 raw prompt AVX-512 VNNI\n");
    (void)trace;
    return 16*groups;
}
extern "C" int llmcpu_q8_prompt512(int blocks, const char * weights, size_t stride, int rows,
                                   const llmcpu_row * vectors, int count) {
    static const bool use = llmcpu_avx512() && !std::getenv("LLMCPU_NO_Q8_TILE16") &&
                            !std::getenv("LLMCPU_NO_OFFSETS") &&
                            !std::getenv("LLMCPU_NO_GROUPS") && !llmcpu_transpose_enabled(8);
    if (!use || count<16) return 0;
    const int groups = std::min(count/16,llmcpu_q8t_cap<sizeof(row_panel)>(blocks,rows));
    if (!llmcpu_q8t(blocks,weights,stride,rows,vectors,groups,row_panel)) return 0;
    static const bool trace = std::getenv("LLMCPU_TRACE") &&
        std::fprintf(stderr,"llmcpu Q8_0 16-token prompt AVX-512 VNNI\n");
    (void)trace;
    return 16*groups;
}
#endif

extern "C" bool llmcpu_mx_triple(int64_t width, size_t stride, int64_t rows, int64_t assigned) {
#ifdef LLMCPU_TEST_AVX2_ONLY
    (void)width; (void)stride; (void)rows; (void)assigned;
    return false;
#else
    static const bool enabled=[] {
        const char * flag=std::getenv("LLMCPU_MX_TRIPLE");
        return flag && !std::strcmp(flag,"1");
    }();
    return enabled && assigned>=32 && width==2880 && stride==1530 && (rows==64 || rows==128) &&
           llmcpu_use_pairs(GGML_TYPE_MXFP4,width,stride,rows,assigned);
#endif
}

extern "C" bool llmcpu_mx_triple16(int64_t width, const char * weights, size_t stride, int64_t rows,
                                   const llmcpu_row * vectors, int64_t assigned) {
#ifdef LLMCPU_TEST_AVX2_ONLY
    (void)width; (void)weights; (void)stride; (void)rows; (void)vectors; (void)assigned;
    return false;
#else
    static_assert(triple::bytes(90,16)<=sizeof(row_panel));
    if (!llmcpu_mx_triple(width,stride,rows,assigned) ||
        !triple::product(90,weights,stride,rows,vectors,16,row_panel,sizeof(row_panel))) return false;
    static const bool trace=[] {
        const char * flag=std::getenv("LLMCPU_TRACE");
        return flag && !std::strcmp(flag,"1") &&
               std::fprintf(stderr,"llmcpu MXFP4 triple AVX-512 VNNI\n")>0;
    }();
    (void)trace;
    return true;
#endif
}

extern "C" void llmcpu_pairs(ggml_type type, int64_t width, const char * weights, size_t stride,
                              int64_t rows, const llmcpu_row * vectors, int count) {
    llmcpu_matrix_rows(type,width,weights,stride,rows,vectors,count,false);
}

// Each stream owns rows/4 consecutive, unpadded GGUF rows. The
// packer stores 256 bytes per input and three shared cache lines per
// block, so a complete pair or quartet must fit before the first store.
template<int N>
static bool q4_split_ok(int64_t width, const char * weights, size_t stride, int64_t rows,
                        const llmcpu_row * vectors, int count) {
    static_assert(N==2 || N==4);
    if (count!=N || rows<8 || rows>INT32_MAX || rows%4 ||
        !llmcpu_use_pairs(GGML_TYPE_Q4_K,width,stride,rows,count)) return false;
    const int blocks=int(width/QK_K);
    return size_t(blocks)<=sizeof(row_panel)/(N*256+192) && stride==size_t(blocks)*sizeof(block_q4_K) &&
           q4_buffers<N>(blocks,weights,stride,rows,vectors,N);
}

extern "C" bool llmcpu_q4_two(int64_t width, const char * weights, size_t stride, int64_t rows,
                               const llmcpu_row * vectors, int count) {
#ifdef LLMCPU_TEST_AVX2_ONLY
    (void)width; (void)weights; (void)stride; (void)rows; (void)vectors; (void)count;
    return false;
#else
    static llmcpu_q4dual_fn * const kernel=[]() -> llmcpu_q4dual_fn * {
        const char * mode=std::getenv("LLMCPU_Q4_TWO");
        if (!mode || !llmcpu_avx512() || std::getenv("LLMCPU_NO_SGEMM")) return nullptr;
        if (!std::strcmp(mode,"split")) return llmcpu_q4dual_split;
        if (!std::strcmp(mode,"t0_2")) return llmcpu_q4dual_t0_2;
        return nullptr;
    }();
    if (!kernel || !q4_split_ok<2>(width,weights,stride,rows,vectors,count)) return false;
    const size_t blocks=size_t(width/QK_K);
    llmcpu_q4rows_pack2(int(blocks),row_panel,vectors);
    kernel(int(blocks),vectors[0].output,weights,row_panel,int(rows),vectors[1].output);
    static const bool trace=[] {
        const char * flag=std::getenv("LLMCPU_TRACE");
        if (!flag || std::strcmp(flag,"1")) return false;
        return std::fputs(kernel==llmcpu_q4dual_split ?
                "llmcpu Q4_K two split AVX-512 VNNI\n" :
                "llmcpu Q4_K two t0_2 AVX-512 VNNI\n",stderr)>=0;
    }();
    (void)trace;
    return true;
#endif
}

extern "C" bool llmcpu_q4_four_enabled() {
#ifdef LLMCPU_TEST_AVX2_ONLY
    return false;
#else
    static const bool use=[] {
        const char * flag=std::getenv("LLMCPU_Q4_FOUR");
        return flag && !std::strcmp(flag,"1") && !std::getenv("LLMCPU_NO_SGEMM") && llmcpu_avx512();
    }();
    return use;
#endif
}

extern "C" bool llmcpu_q4_four(int64_t width, const char * weights, size_t stride, int64_t rows,
                                const llmcpu_row * vectors, int count) {
#ifdef LLMCPU_TEST_AVX2_ONLY
    (void)width; (void)weights; (void)stride; (void)rows; (void)vectors; (void)count;
    return false;
#else
    if (!llmcpu_q4_four_enabled() || !q4_split_ok<4>(width,weights,stride,rows,vectors,count)) return false;
    const int blocks=int(width/QK_K);
    llmcpu_q4rows_pack4(blocks,row_panel,vectors);
    llmcpu_q4quad_split(blocks,vectors,weights,row_panel,int(rows));
    static const bool trace=[] {
        const char * flag=std::getenv("LLMCPU_TRACE");
        return flag && !std::strcmp(flag,"1") &&
               std::fputs("llmcpu Q4_K four split AVX-512 VNNI\n",stderr)>=0;
    }();
    (void)trace;
    return true;
#endif
}

void llmcpu_matrix_rows(ggml_type type, int64_t width, const char * weights, size_t stride,
                        int64_t rows, const llmcpu_row * vectors, int count, bool dense_one) {
    if (type==GGML_TYPE_Q4_0) {
#ifndef LLMCPU_TEST_AVX2_ONLY
        if (llmcpu_use_q40raw() && llmcpu_rows512(type,int(width/32),weights,stride,rows,vectors,count,row_panel))
            return;
#endif
        // A signed-byte activation of -128 needs GGML's wrapping negation.
        const auto dot=ggml_get_type_traits_cpu(type)->vec_dot;
        for (int j=0; j<count; ++j) for (int64_t i=0; i<rows; ++i)
            dot(int(width),vectors[j].output+i,0,weights+i*stride,0,vectors[j].input,0,1);
        return;
    }
    if (type==GGML_TYPE_Q5_K) {
        if (raw_q5_rows(width,weights,stride,rows,vectors,count,dense_one)) return;
        for (int j=0; j<count; ++j) for (int64_t i=0; i<rows; ++i)
            ggml_vec_dot_q5_K_q8_K(int(width),vectors[j].output+i,0,weights+i*stride,0,vectors[j].input,0,1);
        return;
    }
    if (type==GGML_TYPE_Q4_K) {
        const int blocks=int(width/QK_K);
#ifndef LLMCPU_TEST_AVX2_ONLY
        if (llmcpu_avx512() && use_q4raw() && rows>=8) {
            if (llmcpu_q4rows512(blocks,weights,stride,rows,vectors,count,row_panel)) return;
            // One input, or a K dimension too large for a full group.
            // Transform only the activation, once for the whole strip.
            if (blocks>0 && size_t(blocks)<=sizeof(row_panel)/288) {
                static const bool trace=std::getenv("LLMCPU_TRACE") &&
                    std::fprintf(stderr,"llmcpu Q4_K raw GEMV AVX-512 VNNI\n");
                (void)trace;
                static const bool four=[] {
                    const char * flag=std::getenv("LLMCPU_Q4_GEMV4");
                    return flag && !std::strcmp(flag,"1") && !std::getenv("LLMCPU_NO_PAIRS") &&
                           !std::getenv("LLMCPU_NO_SGEMM");
                }();
                // The new product reads four disjoint streams of ordinary
                // Q4_K rows. Use the same activation for any x1 suffix.
                const bool split=four && dense_one && count==1 && rows<=INT32_MAX &&
                                 stride==size_t(blocks)*sizeof(block_q4_K) && size_t(rows)<=SIZE_MAX/stride;
                for (int j=0; j<count; ++j) {
                    llmcpu_q4raw_prep_512(blocks,row_panel,vectors[j].input);
                    int64_t i=0;
                    if (split) {
                        i=rows/4*4;
                        llmcpu_q4raw4_512(blocks,vectors[j].output,weights,row_panel,int(i),stride);
                        static const bool wide=std::getenv("LLMCPU_TRACE") &&
                            std::fprintf(stderr,"llmcpu Q4_K dense x4 AVX-512 VNNI\n");
                        (void)wide;
                    }
                    for (; i<rows; ++i)
                        llmcpu_q4raw_prepared_512(blocks,vectors[j].output+i,weights+i*stride,row_panel);
                }
                return;
            }
        }
#endif
        if (!llmcpu_avx512() && use_q4raw() && rows>=8 && rows<=INT32_MAX &&
                blocks>0 && size_t(blocks)<=sizeof(row_panel)/288 &&
                stride>=size_t(blocks)*144 && size_t(rows)<=SIZE_MAX/stride) {
            if (count>=2 && llmcpu_q4_batch(width,weights,stride,rows,vectors,count)) return;
            auto strip=llmcpu_q4raw_strip_avx2;
#ifndef LLMCPU_TEST_AVX2_ONLY
            if (llmcpu_vnni()) strip=llmcpu_q4raw_strip_vnni;
#endif
            static const bool trace=std::getenv("LLMCPU_TRACE") &&
                std::fprintf(stderr,"llmcpu Q4_K raw GEMV %s\n",llmcpu_vnni() ? "AVX-VNNI" : "AVX2");
            (void)trace;
            for (int j=0; j<count; ++j) {
                llmcpu_q4raw_prep_avx2(blocks,row_panel,vectors[j].input);
                strip(blocks,vectors[j].output,weights,row_panel,int(rows),stride);
            }
            return;
        }
        const auto dot=ggml_get_type_traits_cpu(type)->vec_dot;
        for (int j=0; j<count; ++j) for (int64_t i=0; i<rows; ++i)
            dot(int(width),vectors[j].output+i,0,weights+i*stride,0,vectors[j].input,0,1);
        return;
    }
    if (type == GGML_TYPE_Q6_K) {
        const auto blocks = int(width/QK_K);
        int j = 0;
        static const bool eight = std::getenv("LLMCPU_Q6_EIGHT") && enabled("Q6_K_eight");
        static const bool five = std::getenv("LLMCPU_Q6_FIVE") && enabled("Q6_K_five");
        if ((eight && count == 8) || (five && count == 5)) {
            const auto base = reinterpret_cast<uintptr_t>(vectors[0].input);
            const auto step = reinterpret_cast<uintptr_t>(vectors[1].input) - base;
            bool regular = step <= INT32_MAX && step >= blocks*sizeof(block_q8_K);
            for (int n = 2; regular && n < count; ++n)
                regular = reinterpret_cast<uintptr_t>(vectors[n].input) == base + n*step;
            if (regular) {
                alignas(32) float out[64];
                const auto kernel = count == 5 ? llmcpu_q6k_five : llmcpu_q6k_eight;
                for (int64_t i=0; i<rows; ++i) {
                    kernel(blocks, out, weights + i*stride, vectors[0].input, int(step));
                    for (int n=0; n<count; ++n) vectors[n].output[i] = out[n];
                }
                return;
            }
        }
        static const bool quad = !std::getenv("LLMCPU_NO_Q6_QUAD") && enabled("Q6_K_quad");
        for (; quad && j+3 < count; j += 4) {
            for (int64_t i=0; i<rows; ++i) {
                float out[4];
                llmcpu_q6k_quad(blocks, out, weights + i*stride, vectors+j);
                for (int x=0; x<4; ++x) vectors[j+x].output[i] = out[x];
            }
        }
        for (; j+1 < count; j += 2) {
            const auto & a = vectors[j];
            const auto & b = vectors[j+1];
            for (int64_t i = 0; i < rows; ++i)
                llmcpu_q6k_pair(blocks, a.output+i, weights + i*stride, a.input, b.output+i, b.input);
        }
        if (j < count) {
            for (int64_t i = 0; i < rows; ++i)
                llmcpu_q6k(blocks, vectors[j].output+i, weights + i*stride, vectors[j].input);
        }
        return;
    }
    const bool q8 = type == GGML_TYPE_Q8_0;
    const auto plain_pair = q8 ? llmcpu_q8x4_pair : llmcpu_q5x4_pair;
    const auto single = q8 ? llmcpu_q8 : llmcpu_q5;
    const auto offset_pair = q8 ? llmcpu_q8x4_offset_pair : llmcpu_q5x4_offset_pair;
    const auto offset_one = q8 ? llmcpu_q8x4_offset : llmcpu_q5x4_offset;
    const auto blocks = int(width/32);
    // Bounded per-worker workspace. Prepare each activation once for the
    // entire slab of neurons. No model-side expansion or extra disk data.
    constexpr int max_blocks = 256;
    // Two four-token panels occupy 2 * (4 * 64 + 32) bytes per block.
    auto & packed=row_panel;
    if (type==GGML_TYPE_MXFP4) {
#ifndef LLMCPU_TEST_AVX2_ONLY
        if (use_mxfp4() && llmcpu_mxrows512(blocks,weights,stride,rows,vectors,count,packed)) return;
#endif
        // A signed -128 activation requires the stock PSIGNB behavior.
        const auto dot=ggml_get_type_traits_cpu(type)->vec_dot;
        for (int j=0;j<count;++j) for (int64_t i=0;i<rows;++i)
            dot(int(width),vectors[j].output+i,0,weights+i*stride,0,vectors[j].input,0,1);
        return;
    }
    // Ordinary rows and MoE use the linked single-vector convention.
    // Dense prefill has already handled any conflicting SGEMM case.
    if (signed_dot32()) {
        for (int j=0; j<count; ++j) {
            if (!llmcpu_signed_q8_exception(blocks,vectors[j].input,0,1)) continue;
            const auto dot=q8 ? stock_q8 : stock_q5;
            for (int t=0; t<count; ++t) for (int64_t i=0; i<rows; ++i)
                dot(int(width),vectors[t].output+i,0,weights+i*stride,0,vectors[t].input,0,1);
            return;
        }
    }
    static const bool use_offsets = !std::getenv("LLMCPU_NO_OFFSETS") && enabled("activation_offsets");
    static const bool grouped = !std::getenv("LLMCPU_NO_GROUPS") && enabled("32_value_groups");
    // Only full, successive GGUF rows qualify. Check both panels for
    // the exceptional -128 code before writing any result.
    static const int twins=[] {
        const auto * s=std::getenv("LLMCPU_Q8_TWIN");
        return s && !std::strcmp(s,"1") ? 1 : s && !std::strcmp(s,"2") ? 2 : 0;
    }();
    if (q8 && grouped && use_offsets && llmcpu_transpose_enabled(count) &&
            blocks<=max_blocks && rows>=16 && rows<=INT32_MAX && stride==size_t(blocks)*34) {
        const bool twin=twins && count==4 && rows%2==0;
        // P-cores gain from trading the FP32 bias register for a second
        // cached vector at wide K. E-cores favor the ordinary correction.
        const bool integer=twin && twins==2 && blocks>=128 &&
                llmcpu::worker_core()==llmcpu::WorkerCore::performance;
        const auto invalid=integer ? llmcpu_prepare_q8_integer4(blocks,packed,vectors) :
                                     llmcpu_prepare_q8_transpose(blocks,packed,vectors,count);
        if (!invalid) {
            llmcpu_q8_prepared(blocks,weights,stride,int(rows),vectors,count,packed,
                               integer ? 2 : int(twin));
            if (twin) {
                static const bool traced=[] {
                    if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr,"llmcpu Q8 two rows mode %d\n",twins);
                    return true;
                }();
                (void)traced;
            }
            if (integer) {
                static const bool traced=[] {
                    if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr,"llmcpu Q8 integer correction AVX-VNNI\n");
                    return true;
                }();
                (void)traced;
            }
            return;
        }
    }
    // For one column, streaming adjacent rows in memory order helps
    // prefetch. Prepare the offsets once for the whole output strip.
    // The Q8 activation code -128 needs the original vpsignb behavior.
    if (count == 1 && use_offsets && rows >= 16 && rows <= INT32_MAX &&
            blocks <= max_blocks && blocks%4 == 0 && stride == size_t(blocks)*(q8 ? 34 : 22)) {
        static const int mode=[] {
            const char * s=std::getenv("LLMCPU_STREAM_ROWS");
            return s ? std::atoi(s) : 0;
        }();
        if ((mode & (q8 ? 1 : 2)) &&
                !llmcpu_prepare32_mantissa(blocks,packed,vectors[0].input,q8 ? 128 : 16)) {
            // Include the entire last cache line in the reservation. No
            // lookahead crosses this worker's strip or an expert boundary.
            const int tail = mode & 4 ? int((1664+stride-1)/stride) : int(rows);
            const int front = std::max(0,int(rows)-tail);
            if (front) {
                (q8 ? llmcpu_stream8_ahead : llmcpu_stream5_ahead)(
                    blocks,vectors[0].output,weights,packed,front);
                static const bool ahead=enabled("row_prefetch");
                (void)ahead;
            }
            (q8 ? llmcpu_stream8 : llmcpu_stream5)(blocks,vectors[0].output+front,
                weights+size_t(front)*stride,packed,int(rows)-front);
            if (q8) {
                static const bool traced=enabled("Q8_0_stream");
                (void)traced;
            } else {
                static const bool traced=enabled("Q5_0_stream");
                (void)traced;
            }
            return;
        }
    }
#ifndef LLMCPU_TEST_AVX2_ONLY
    if (grouped && use_offsets && llmcpu_rows512(type, blocks, weights, stride, rows, vectors, count, packed)) {
        if (dense_one) {
            static const bool traced=std::getenv("LLMCPU_TRACE") &&
                std::fprintf(stderr,"llmcpu Q8_0 GEMV AVX-512 VNNI\n");
            (void)traced;
        }
        return;
    }
#endif
    // At wider K a two-row four-token kernel uses less input scratch
    // and avoids re-reading input vectors for each output row.
    const bool small = blocks <= (q8 ? 36 : 64);
    if (grouped && use_offsets && count == 8 && small && rows >= 16 &&
        !llmcpu_prepare8_mantissa(blocks, packed, vectors, q8 ? 128 : 16)) {
        const auto fn = q8 ? llmcpu_q8_eight : llmcpu_q5_eight;
        for (int64_t i=0; i<rows; ++i) {
            float out[8];
            fn(blocks, out, weights + i*stride, packed);
            for (int j=0; j<8; ++j) vectors[j].output[i] = out[j];
        }
        return;
    }
    // Sharing scales improves a resident dot but can slow a long
    // prompt with many small experts. Keep the two tests independent.
    static const int dual=[] {
        const char * s=std::getenv("LLMCPU_Q8_DUAL");
        return s && *s>='1' && *s<='3' && !s[1] ? *s-'0' : 0;
    }();
    const bool dual4 = q8 && (dual & 2);
    while (grouped && use_offsets && count >= 4 && blocks <= max_blocks && rows >= 16 &&
           !(dual4 ? llmcpu_prepare_q8_dual4(blocks, packed, vectors)
                    : llmcpu_prepare4_mantissa(blocks, packed, vectors, q8 ? 128 : 16))) {
        const auto fn = dual4 ? llmcpu_q8_dual4 : q8 ? llmcpu_q8_four : llmcpu_q5_four;
        if (dual4) {
            static const bool trace=enabled("Q8_0_dual4");
            (void)trace;
        }
        for (int64_t i=0; i<rows; i+=2) {
            float out[8];
            fn(blocks, out, weights + i*stride, packed, int(stride));
            for (int j=0; j<4; ++j) {
                vectors[j].output[i] = out[j];
                vectors[j].output[i+1] = out[j+4];
            }
        }
        count -= 4;
        vectors += 4;
    }
    if ((dual & 1) && q8 && grouped && use_offsets && count == 2 && blocks <= max_blocks && rows >= 16 &&
            !llmcpu_prepare_q8_dual2(blocks, packed, vectors)) {
        static const bool trace=enabled("Q8_0_dual2");
        (void)trace;
        for (int64_t i=0; i<rows; i+=4) {
            float out[8];
            llmcpu_q8_dual2(blocks, out, weights+i*stride, packed, int(stride));
            std::memcpy(vectors[0].output+i, out, 16);
            std::memcpy(vectors[1].output+i, out+4, 16);
        }
        return;
    }
    static const bool triple = !std::getenv("LLMCPU_NO_THREE");
    if (triple && grouped && use_offsets && count == 3 && blocks <= max_blocks && rows >= 16 &&
        !llmcpu_prepare3(blocks, packed, vectors, q8 ? 128 : 16)) {
        const auto fn = q8 ? llmcpu_q8_three : llmcpu_q5_three;
        for (int64_t i=0; i<rows; i+=4) {
            float out[12];
            fn(blocks, out, weights + i*stride, packed, int(stride));
            for (int j=0; j<3; ++j) std::memcpy(vectors[j].output+i, out+4*j, 16);
        }
        return;
    }
    auto prepare = [&](int slot, const void * src) {
        return use_offsets && blocks <= max_blocks && rows >= 16 &&
               !llmcpu_prepare32(blocks, packed+slot*max_blocks*96, src, q8 ? 128 : 16);
    };
    for (int j = 0; j+1 < count; j += 2) {
        const bool ready = prepare(0, vectors[j].input) && prepare(1, vectors[j+1].input);
        const auto kernel = ready ? offset_pair : plain_pair;
        const void * a = ready ? static_cast<const void *>(packed) : vectors[j].input;
        const void * b = ready ? static_cast<const void *>(packed+max_blocks*96) : vectors[j+1].input;
        for (int64_t i = 0; i < rows; i += 4) {
            float out[8];
            kernel(blocks, out, weights + i*stride, a, int(stride), b);
            std::memcpy(vectors[j].output + i, out, 16);
            std::memcpy(vectors[j+1].output + i, out + 4, 16);
        }
    }
    if (count % 2) {
        const auto & v = vectors[count - 1];
        // In a single-token pass each matrix is streamed from memory.
        // Sequential rows win there. In a larger odd batch the slab is hot.
        if (count > 1 && prepare(0, v.input)) {
            for (int64_t i = 0; i < rows; i += 4)
                offset_one(blocks, v.output+i, weights + i*stride, packed, int(stride), nullptr);
        } else {
            for (int64_t i = 0; i < rows; ++i)
                single(blocks, v.output+i, weights + i*stride, v.input);
            if (dense_one && !llmcpu_avx512()) {
                static const bool traced=std::getenv("LLMCPU_TRACE") &&
                    std::fprintf(stderr,"llmcpu Q8_0 GEMV sequential AVX-VNNI\n");
                (void)traced;
            }
        }
    }
}

extern "C" void ggml_gemv_mxfp4_8x8_q8_0(int n, float * s, size_t bs, const void * w,
                                           const void * a, int nr, int nc) {
#ifndef LLMCPU_TEST_AVX2_ONLY
    if (use_mxfp4() && n>0 && !(n%32) && nc>0 && !(nc%8) && nr==1) {
        static const bool trace=std::getenv("LLMCPU_TRACE") &&
            std::fprintf(stderr,"llmcpu MXFP4 GEMV AVX-512 VNNI\n");
        (void)trace;
        llmcpu_mxfp4_512(n/32,s,w,a,nc/8);
        return;
    }
#endif
    stock_mxfp4(n,s,bs,w,a,nr,nc);
}

#include "q40raw.inc"

extern "C" bool llmcpu_use_q40() {
    static const bool use = [] {
        const char * flag = std::getenv("LLMCPU_Q40");
        return flag && std::atoi(flag)==1 && enabled("Q4_0");
    }();
    return use;
}

extern "C" void ggml_gemv_q4_0_8x8_q8_0(int n, float * s, size_t bs, const void * w,
                                        const void * a, int nr, int nc) {
    // The shadow graph must still run the original full projection.
    static const bool shadow = std::getenv("LLMCPU_PROJECTION_CHECK") != nullptr;
    if (!shadow && nr==1 && nc>0 && nc%8==0 && n>0 && n%32==0 && n<=8192 && llmcpu_use_q40()) {
        alignas(64) static thread_local unsigned char input[8192/32*40];
        if (!llmcpu_prepare_q40(n/32,input,a)) {
            static const bool traced=[] {
                if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr,"llmcpu Q4_0 matrix AVX-VNNI\n");
                return true;
            }();
            (void)traced;
            llmcpu_q40(n/32,s,w,input,nc/8);
            return;
        }
    }
    stock_q40(n,s,bs,w,a,nr,nc);
}

extern "C" void ggml_gemv_q4_K_8x8_q8_K(int n, float * s, size_t bs, const void * w,
                                        const void * a, int nr, int nc) {
    static const bool use = q4_enabled("Q4_K");
    if (use && nr == 1 && nc > 0 && !(nc % 8) && n > 0 && !(n % QK_K)) {
#ifndef LLMCPU_TEST_AVX2_ONLY
        if (!llmcpu_vnni()) {
            llmcpu_q4k_avx2(n / QK_K, s, w, a, nc / 8);
            return;
        }
#endif
        // The graph owns the view. A separate head, LoRA or any buffer
        // outside this mapping retains the original interleaved path.
        if (const auto * view = verifying.records) {
            const size_t at = uintptr_t(w)-uintptr_t(view->original);
            const size_t bytes = size_t(n/QK_K)*(nc/8)*sizeof(block_q4_Kx8);
            if (at < view->bytes && bytes <= view->bytes-at) {
                const auto * records = static_cast<const uint8_t *>(view->packed);
                if (view->split) {
                    static const bool shown = enabled("Q4_K split");
                    (void) shown;
                    llmcpu_q4k_split(n/QK_K,s,records+at,a,nc/8);
                } else {
                    static const bool shown = enabled("Q4_K records");
                    (void) shown;
                    llmcpu_q4k_records(n/QK_K,s,records+at,a,nc/8);
                }
                return;
            }
        }
#ifndef LLMCPU_TEST_AVX2_ONLY
        if (llmcpu_avx512()) {
            static const bool trace = std::getenv("LLMCPU_TRACE") &&
                std::fprintf(stderr,"llmcpu Q4_K GEMV AVX-512 VNNI\n");
            (void)trace;
            static const bool paired = [] {
                const auto * flag = std::getenv("LLMCPU_Q4_REPACK_GEMV");
                return flag && !std::strcmp(flag, "1");
            }();
            if (paired) {
                const int blocks = n / QK_K;
                const int pairs = nc / 16;
                if (pairs) {
                    static const bool wide = std::getenv("LLMCPU_TRACE") &&
                        std::fprintf(stderr,"llmcpu Q4_K packed x16 AVX-512 VNNI\n");
                    (void)wide;
                    llmcpu_q4k_packed16_512(blocks, s, w, a, pairs);
                }
                // The final odd x8 tile starts after both streams.
                if (nc % 16) {
                    const size_t offset = size_t(pairs) * 2 * blocks * sizeof(block_q4_Kx8);
                    const auto * tail = static_cast<const unsigned char *>(w) + offset;
                    llmcpu_q4k_packed8_512(blocks, s + pairs * 16, tail, a, 1);
                }
                return;
            }
            llmcpu_q4k_512(n / QK_K, s, w, a, nc / 8);
            return;
        }
#endif
        llmcpu_q4k(n / QK_K, s, w, a, nc / 8);
    } else {
        stock_q4k(n, s, bs, w, a, nr, nc);
    }
}

#include "granite_rows.inc"

// For a single token the selected expert IDs already form a work list.
// A worker quantizes its input into private scratch. The balanced Granite
// path sorts the selected IDs and distributes their rows. For one slot per
// worker, assign slots directly or let a small group split their rows.
// Every worker must make the same decision before the first output store.
extern "C" bool llmcpu_direct_experts(ggml_tensor * dst, int worker, int workers, bool repacked) {
    if ((workers == 2 || workers == 3 || workers == 4) && dst->src[2]->ne[0] == 8)
        return granite_rows(dst, worker, workers, repacked);
    const auto * w = dst->src[0];
    const auto * x = dst->src[1];
    const auto * ids = dst->src[2];
    const bool raw = w->type == GGML_TYPE_Q8_0 || w->type == GGML_TYPE_Q5_0;
    if (repacked ? w->type != GGML_TYPE_Q4_K : !raw) return false;
    static const int packed_group = tile_parameter("LLMCPU_DIRECT_Q4",0,1,64,1);
    static const int raw_group = tile_parameter("LLMCPU_DIRECT_RAW",0,1,64,1);
    const int group = repacked ? packed_group : raw_group;
    if (!group || workers % group || ids->ne[0] != workers || !ggml_is_vector(ids) ||
        ids->type != GGML_TYPE_I32 || w->ne[2] < 1 || w->ne[2] > 256 || w->ne[3] != 1 ||
        !ggml_is_matrix(x) || x->type != GGML_TYPE_F32 || (x->ne[1] != 1 && x->ne[1] != workers) ||
        x->nb[0] != sizeof(float) || x->ne[0] != w->ne[0] || w->ne[0] <= 0 || w->ne[0] > 8192 ||
        w->ne[0] % (repacked ? 256 : 32) || w->ne[1] <= 0 || w->ne[1] > INT32_MAX ||
        w->ne[1] % (8*group) || w->nb[1] != ggml_row_size(w->type,w->ne[0]) ||
        !ggml_is_matrix(dst) || dst->type != GGML_TYPE_F32 || dst->ne[0] != w->ne[1] ||
        dst->ne[1] != workers || dst->nb[0] != sizeof(float)) return false;
    const int width = int(w->ne[0]), nr = int(w->ne[1])/group, experts = int(w->ne[2]);
    const int start = worker%group*nr;
    if (raw && !llmcpu_use_pairs(w->type,width,w->nb[1],nr,1)) return false;
    static const bool active = enabled("direct_experts");
    if (!active) return false;
    static const bool trace = std::getenv("LLMCPU_TRACE") != nullptr;
    if (trace) {
        if (repacked) {
            static const int logged = std::fprintf(stderr,"llmcpu direct Q4_K expert group %d\n",group);
            (void) logged;
        } else {
            static const int logged = std::fprintf(stderr,"llmcpu direct raw expert group %d\n",group);
            (void) logged;
        }
    }
    auto index_at = [&](int slot) {
        int32_t index;
        std::memcpy(&index, static_cast<const char *>(ids->data)+slot*ids->nb[0], sizeof index);
        GGML_ASSERT(index >= -1 && index < experts);
        return index;
    };
    if (worker == 0) {
        if (const auto hint = hint_fn.load(std::memory_order_acquire)) {
            int64_t counts[256]{};
            for (int slot=0; slot<workers; ++slot) {
                const int index = index_at(slot);
                if (index >= 0) ++counts[index];
            }
            hint(w,counts,experts,x);
        }
    }
    static_assert(32*sizeof(block_q8_K) >= 256*sizeof(block_q8_0));
    alignas(64) static thread_local char input[32*sizeof(block_q8_K)];
    const auto quantize = ggml_get_type_traits_cpu(repacked ? GGML_TYPE_Q8_K : GGML_TYPE_Q8_0)->from_float;
    int cached = -1;
    for (int slot=worker/group; slot<workers; slot+=workers/group) {
        const int index = index_at(slot);
        auto * out = reinterpret_cast<float *>(static_cast<char *>(dst->data)+slot*dst->nb[1])+start;
        if (index < 0) {
            std::memset(out,0,nr*sizeof(float));
            continue;
        }
        const int column = x->ne[1] == 1 ? 0 : slot;
        if (cached != column) {
            const auto * source = static_cast<const char *>(x->data)+column*x->nb[1];
            quantize(reinterpret_cast<const float *>(source),input,width);
            cached = column;
        }
        const char * rows = static_cast<const char *>(w->data)+index*w->nb[2]+start*w->nb[1];
        if (repacked) {
            ggml_gemv_q4_K_8x8_q8_K(width,out,w->ne[1],rows,input,1,nr);
        } else {
            const llmcpu_row vec = {input,out};
            if (!w->extra || !llmcpu_palette_product(w,index,start,nr,&vec,1))
                llmcpu_pairs(w->type,width,rows,w->nb[1],nr,&vec,1);
        }
    }
    return true;
}

// A bounded workspace, reused by dense and expert matmuls. The extra
// bytes live only for this strip of rows. The model stays packed as usual.
const llmcpu_header * llmcpu_prepare_headers(const void * weights, int blocks, int tiles, size_t stride,
                                             int vectors, bool routed) {
    static const int dense_min = [] {
        auto s = std::getenv("LLMCPU_DENSE_HEADERS");
        return s ? std::atoi(s) : 12;
    }();
    static const int expert_min = [] {
        auto s = std::getenv("LLMCPU_EXPERT_HEADERS");
        return s ? std::atoi(s) : 16;
    }();
    const int threshold = routed ? expert_min : dense_min;
    constexpr int limit = 128;
    if (threshold < 1 || vectors < threshold || tiles < 1 || blocks < 1 || blocks > limit/tiles ||
        stride != sizeof(block_q4_K)*blocks) return nullptr;
    if (routed) {
        static const bool active = q4_enabled("Q4_K_expert_headers");
        if (!active) return nullptr;
    } else {
        static const bool active = q4_enabled("Q4_K_dense_headers");
        if (!active) return nullptr;
    }
    static thread_local llmcpu_header scratch[limit];
    llmcpu_q4k_headers(blocks*tiles, scratch, weights);
    return scratch;
}

extern "C" void ggml_gemm_q4_K_8x8_q8_K(int n, float * s, size_t bs, const void * w,
                                        const void * a, int nr, int nc) {
    static const bool use = q4_enabled("Q4_K_batch");
    if (!use || nr <= 0 || nr % 4 || nc <= 0 || nc % 8 || n <= 0 || n % QK_K || bs > INT32_MAX) {
        stock_q4k_batch(n, s, bs, w, a, nr, nc);
        return;
    }
    const size_t blocks = n / QK_K;
    struct alignas(32) workspace {
        float partial[64];
        const llmcpu_header * header;
        alignas(32) float scales[64];
    } scratch;
    static_assert(offsetof(workspace, header) == 256 && offsetof(workspace, scales) == 288);
    auto direct = llmcpu_q4k_quad;
    auto prepared = llmcpu_q4k_quad_prepared;
#ifndef LLMCPU_TEST_AVX2_ONLY
    if (llmcpu_avx512()) {
        static const bool trace = std::getenv("LLMCPU_TRACE") &&
            std::fprintf(stderr,"llmcpu Q4_K GEMM AVX-512 VNNI\n");
        (void)trace;
        direct = llmcpu_q4k_quad_512;
        prepared = llmcpu_q4k_quad_512_prepared;
    } else if (!llmcpu_vnni()) {
        direct = llmcpu_q4k_quad_avx2;
        prepared = llmcpu_q4k_quad_avx2_prepared;
    }
#endif
    for (int col = 0; col < nc; col += 8) {
        auto weights = static_cast<const block_q4_Kx8 *>(w) + col / 8 * blocks;
        scratch.header = llmcpu_prepare_headers(weights, int(blocks), 1, blocks*sizeof(block_q4_K), nr, false);
        const auto kernel = scratch.header ? prepared : direct;
        for (int row = 0; row < nr; row += 4) {
            auto x = static_cast<const block_q8_Kx4 *>(a) + row / 4 * blocks;
            kernel(int(blocks), s + row * bs + col, weights, x, int(bs), &scratch);
        }
    }
}

extern "C" void ggml_vec_dot_q4_K_q8_K(int n, float * s, size_t bs, const void * w, size_t bx,
                                       const void * a, size_t by, int nrc) {
    if (use_q4raw() && nrc==1 && n>0 && !(n%QK_K)) {
        static const auto dot=[] {
#ifndef LLMCPU_TEST_AVX2_ONLY
            if (llmcpu_avx512()) return llmcpu_q4raw_512;
            if (llmcpu_vnni()) return llmcpu_q4raw_vnni;
#endif
            return llmcpu_q4raw_avx2;
        }();
        static const bool trace=std::getenv("LLMCPU_TRACE") &&
            std::fprintf(stderr,"llmcpu Q4_K raw dot %s\n",llmcpu_avx512() ? "AVX-512 VNNI" :
                         llmcpu_vnni() ? "AVX-VNNI" : "AVX2");
        (void)trace;
        dot(n/QK_K,s,w,a);
        return;
    }
    static const bool trace=std::getenv("LLMCPU_TRACE") && std::fprintf(stderr,"llmcpu Q4_K raw stock\n");
    (void)trace;
    stock_q4raw(n,s,bs,w,bx,a,by,nrc);
}

extern "C" void ggml_vec_dot_q6_K_q8_K(int n, float * s, size_t bs, const void * w, size_t bx,
                                       const void * a, size_t by, int nrc) {
    static const bool use = enabled("Q6_K");
    if (use && nrc == 1 && n > 0 && !(n % QK_K)) {
#ifndef LLMCPU_TEST_AVX2_ONLY
        if (llmcpu_avx512()) {
            static const bool trace = std::getenv("LLMCPU_TRACE") &&
                std::fprintf(stderr,"llmcpu Q6_K dot AVX-512 VNNI\n");
            (void)trace;
            llmcpu_q6k_512(n / QK_K, s, w, a);
            return;
        }
#endif
        llmcpu_q6k(n / QK_K, s, w, a);
    } else {
        stock_q6k(n, s, bs, w, bx, a, by, nrc);
    }
}

extern "C" void ggml_vec_dot_q5_0_q8_0(int n, float * s, size_t bs, const void * w, size_t bx,
                                       const void * a, size_t by, int nrc) {
    static const bool use = enabled("Q5_0") && !signed_dot32();
    if (use && nrc == 1 && n > 0 && !(n % QK5_0)) {
        llmcpu_q5(n / QK5_0, s, w, a);
    } else {
        stock_q5(n, s, bs, w, bx, a, by, nrc);
    }
}

extern "C" void ggml_vec_dot_q8_0_q8_0(int n, float * s, size_t bs, const void * w, size_t bx,
                                       const void * a, size_t by, int nrc) {
    static const bool use = enabled("Q8_0") && !signed_dot32();
    if (use && nrc == 1 && n > 0 && !(n % QK8_0)) {
        llmcpu_q8(n / QK8_0, s, w, a);
    } else {
        stock_q8(n, s, bs, w, bx, a, by, nrc);
    }
}
