// Bounded vocabulary search, restricted to the launcher's single-slot
// deterministic CPU sampler. Numerical comparisons use the very same
// quantized activation as the original matrix, including its block scales.
#include "repack.h"
#include "ggml-cpu.h"
#include "llama-mmap.h"
#include "llama-vocab.h"
#include "screen_rows.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <vector>

extern "C" {
bool llmcpu_vnni();
void llmcpu_screen8(int, float *, const void *, const void *, int);
void llmcpu_screen_mixed(int, float *, const void *, const void *, int);
float llmcpu_axis_dot(int, const void *, const float *);
void llmcpu_axis_add(int, float *, const void *, const float *);
void llmcpu_lattice2(int, float *, const void *, const void *, int);
void llmcpu_screen2(int, float *, const void *, const void *, int);
void llmcpu_screen3(int, float *, const void *, const void *, int);
void llmcpu_screen3_pair(int, float *, const void *, const void *, int, size_t);
void llmcpu_screen3_quad(int, float *, const void *, const void *, int, size_t);
uint32_t llmcpu_prepare32_mantissa(int, void *, const void *, int);
void llmcpu_pick8(int, float *, const void *, const void *, int, const int32_t *);
int llmcpu_sign_dot(int, const uint8_t *, const int8_t *);
void llmcpu_bound_split(int, double *, const float *, double *);
}

namespace {
constexpr int max_workers = 512;
using llmcpu::ScreenRows;
static_assert(max_workers == ScreenRows::capacity);
constexpr int rank = 8;
constexpr int norms = 4;
constexpr int seeds = 1+norms;
constexpr int correction = seeds+max_workers;
struct Header {
    char tag[8];
    uint32_t rows, width, group, kind;
    unsigned char reserved[40];
};
static_assert(sizeof(Header) == 64);

struct alignas(64) Block {
    int8_t q[32];
    int32_t bias;
    float scale;
    int16_t table[8];
};
static_assert(sizeof(Block)==64 && offsetof(Block,scale)==36 && offsetof(Block,table)==40);

// The bundled client starts a dedicated process for each model and uses
// --parallel 1. A new request re-evaluates sampler eligibility even if
// ggml reuses an existing graph. Before any sampler exists use full scores.
std::atomic<bool> permitted{false};

// One extra bit per coordinate in a separate row-major file. The
// launcher checks the matching source GGUF and base matrix manifest.
struct Signs {
    llama_file file;
    llama_mmap mapping;
    const uint8_t * rows;
    const float * errors;

    Signs(const std::string & path, const Header & base, bool mixed, bool affine, bool shared, bool lattice)
        : file(path.c_str(),"rb"), mapping(&file,0) {
        Header h;
        if (mapping.size() != sizeof h + size_t(base.rows)*(base.width/8 + 2*sizeof(float)))
            throw std::runtime_error("Invalid vocabulary residual size");
        std::memcpy(&h,mapping.addr(),sizeof h);
        if (std::memcmp(h.tag,lattice ? "LMCPURL" : shared ? "LMCPURZ" : affine ? "LMCPURA" : mixed ? "LMCPURM" : "LMCPUR3",8) || h.rows != base.rows ||
                h.width != base.width || h.kind != base.kind || h.group != 256)
            throw std::runtime_error("Incompatible vocabulary residual");
        rows = static_cast<const uint8_t *>(mapping.addr()) + sizeof h;
        errors = reinterpret_cast<const float *>(rows + size_t(h.rows)*(h.width/8));
    }
};

struct Screen {
    llama_file source;
    llama_mmap mapping;
    Header h;
    const char * codes;
    const float * radius;
    std::vector<uint8_t> eligible;
    int vocab;
    float cap;
    const ggml_tensor * head;
    bool check;
    bool mixed;
    bool affine;
    bool lattice;
    std::vector<std::array<uint8_t,32>> order;
    bool three;
    bool dual;
    bool sorted = false;
    bool prefetch = false;
    const float * basis = nullptr;
    const float * axis = nullptr;
    const uint16_t * factors = nullptr;
    std::unique_ptr<Signs> signs;

    Screen(const std::string & path, const llama_vocab & tokens, const ggml_tensor * weight, float limit)
        : source(path.c_str(), "rb"), mapping(&source), vocab(int(tokens.n_tokens())), cap(limit),
          head(weight), check(std::getenv("LLMCPU_SCREEN_CHECK") != nullptr) {
        if (mapping.size() < sizeof h) throw std::runtime_error("Truncated vocabulary screen");
        std::memcpy(&h, mapping.addr(), sizeof h);
        mixed = !std::memcmp(h.tag,"LMCPUM3",8);
        lattice = !std::memcmp(h.tag,"LMCPUL2",8);
        const bool shared = lattice || !std::memcmp(h.tag,"LMCPUZ2",8);
        affine = shared || !std::memcmp(h.tag,"LMCPUA2",8);
        const bool fit = affine || !std::memcmp(h.tag,"LMCPUF3",8);
        const bool split = mixed || fit || !std::memcmp(h.tag,"LMCPUP3",8);
        dual = split || !std::memcmp(h.tag,"LMCPUH3",8);
        three = !affine && (dual || !std::memcmp(h.tag,"LMCPUS3",8));
        const size_t block_size = affine ? 10 : mixed ? 11 : three ? 14 : 18;
        if ((!three && !affine && std::memcmp(h.tag, "LMCPUS1", 8)) || h.group != 32 || h.width < 256 || h.width > 8192 ||
            h.width%256 || h.rows%8 || h.rows < 1024 || h.rows > 1048576 ||
            h.width != weight->ne[0] || h.rows != weight->ne[1] || h.kind != uint32_t(weight->type) ||
            vocab <= 0 || uint32_t(vocab) > h.rows || !std::isfinite(cap) || cap < 0 ||
            mapping.size() != sizeof h + size_t(h.rows)*(h.width/32*block_size + (split ? 4 : dual ? 2 : 1)*sizeof(float))
                                + (split ? (rank+1)*h.width*sizeof(float) : 0)
                                + (shared ? h.width*sizeof(float) + h.rows*sizeof(uint16_t) : 0))
            throw std::runtime_error("Incompatible vocabulary screen");
        codes = static_cast<const char *>(mapping.addr())+sizeof h;
        radius = reinterpret_cast<const float *>(codes+size_t(h.rows)*(h.width/32*block_size));
        if (split) {
            basis = radius + 4*h.rows;
            const char * mode = std::getenv("LLMCPU_SCREEN_ROWS");
            prefetch = mode && !std::strcmp(mode,"2");
            sorted = prefetch || (mode && !std::strcmp(mode,"1"));
            for (uint32_t i=0; i<h.width; ++i)
                if (!(basis[i] >= .25f && basis[i] <= 4.f))
                    throw std::runtime_error("Invalid vocabulary diagonal");
            if (mixed) {
                // Rebuild exactly the encoder's ordering, including ties.
                // Every permutation stays inside a single activation scale.
                order.resize(h.width/32);
                for (uint32_t b=0; b<h.width/32; ++b) {
                    auto & idx = order[b];
                    for (uint8_t j=0; j<32; ++j) idx[j] = j;
                    std::stable_sort(idx.begin(),idx.end(),[&](uint8_t i, uint8_t j) {
                        return basis[32*b+i] > basis[32*b+j];
                    });
                }
            }
            double energy = 0;
            for (uint32_t i=h.width; i<(rank+1)*h.width; ++i)
                energy += double(basis[i])*basis[i];
            if (!(energy <= 9)) throw std::runtime_error("Invalid vocabulary directions");
            if (shared) {
                axis=basis+(rank+1)*h.width;
                factors=reinterpret_cast<const uint16_t *>(axis+h.width);
                double n2=0;
                for (uint32_t j=0; j<h.width; ++j) {
                    const double v=double(axis[j])*basis[j];
                    n2+=v*v;
                }
                if (!(n2>=.999 && n2<=1.001))
                    throw std::runtime_error("Invalid shared vocabulary axis");
                for (uint32_t j=0;j<h.rows;++j)
                    if ((factors[j]&0x7c00)==0x7c00)
                        throw std::runtime_error("Nonfinite vocabulary coefficient");
            }
            if (fit) std::fprintf(stderr, "llmcpu fitted vocabulary estimates\n");
            std::fprintf(stderr, "llmcpu vocabulary subspace rank %d\n",rank);
        }
        if (std::getenv("LLMCPU_SCREEN_SIGN")) {
            if (!(fit || mixed)) throw std::runtime_error("Expected fitted or mixed vocabulary estimates");
#ifdef _WIN32
            const auto extra = std::filesystem::path(_wgetenv(L"LLMCPU_SCREEN_SIGN")).u8string();
#else
            const std::string extra = std::getenv("LLMCPU_SCREEN_SIGN");
#endif
            signs = std::make_unique<Signs>(extra,h,mixed,affine,shared,lattice);
            std::fprintf(stderr,"llmcpu residual sign screen AVX-VNNI\n");
        }
        // A seed must remain eligible even when a fixed-length benchmark
        // suppresses every end-of-generation token.
        eligible.resize(h.rows);
        for (int i=0; i<vocab; ++i) eligible[i] = !tokens.is_eog(i);
        for (auto i : tokens.get_suppress_tokens())
            if (i >= 0 && i < vocab) eligible[i] = 0;
        std::fprintf(stderr, "llmcpu vocabulary screen %u x %u, %d tokens%s\n",
                     h.rows, h.width, vocab, check ? ", shadow" : "");
        if (dual) std::fprintf(stderr, "llmcpu dual vocabulary bounds L2 L3\n");
    }

    float bound(int row, const float * meta) const {
        if (!dual) return radius[row]*meta[1];
        // The L2 and L3 residual radii are interleaved in each row.
        const float * r = radius + (basis ? 4 : 2)*row;
        const float ordinary = std::min(r[0]*meta[1],r[1]*meta[2]);
        return basis ? std::min(ordinary, r[2]*meta[3] + r[3]*meta[4]) : ordinary;
    }

    void split_input(const Block * blocks, float * meta) const {
        // If r is a residual weight row, D the positive diagonal and V
        // the directions, z = x/D = h + V^T c. Then
        // |r.x| <= ||D r|| ||h|| + ||V D r|| ||c||.
        // Calibration affects tightness only. Use the current quantized
        // activation for both norms on every token.
        alignas(32) double hvec[8192], coeff[rank];
        for (uint32_t i=0; i<h.width; ++i)
            hvec[i] = double(blocks[i/32].scale)*blocks[i/32].q[i%32]/basis[i];
        llmcpu_bound_split(int(h.width),coeff,basis+h.width,hvec);
        double tail = 0, projection = 0;
        for (uint32_t i=0; i<h.width; ++i) tail += hvec[i]*hvec[i];
        for (double v : coeff) projection += v*v;
        // Protect the bound even in the near-zero remainder case. With
        // 1/4 <= D <= 4, ||z|| <= 4 ||x||. The addition covers the
        // FP64 division and the eight rounded residual updates.
        meta[3] = float((std::sqrt(tail) + meta[1]*0x1p-32)*(1.+0x1p-16));
        meta[4] = float(std::sqrt(projection)*(1.+0x1p-16));
        if (!signs) return;
        // Quantize only the remainder h. Use the stored scale L to
        // compute both actual lengths. No assumption about quantizer
        // accuracy is required, including when h is exactly zero.
        auto * p = meta + correction;
        auto * t = reinterpret_cast<int8_t *>(p+4);
        double peak = 0;
        for (uint32_t i=0; i<h.width; ++i) peak = std::max(peak,std::abs(hvec[i]));
        p[0] = float(peak/127.);
        double err2 = 0;
        int sum = 0, sum2 = 0;
        const double inv = p[0] > 0 ? 1./p[0] : 0.;
        for (uint32_t i=0; i<h.width; ++i) {
            const int a = int(std::nearbyint(hvec[i]*inv));
            t[i] = int8_t(a);
            sum += a;
            sum2 += a*a;
            const double diff = hvec[i] - double(p[0])*a;
            err2 += diff*diff;
        }
        p[1] = float(sum);
        p[2] = float((std::sqrt(err2) + meta[1]*0x1p-32)*(1.+0x1p-16));
        p[3] = float(p[0]*std::sqrt(double(sum2))*(1.+0x1p-16));
    }

    // u = D(w-a). With h = z - V^T c and t a signed byte vector,
    // u.z = beta L sigma.t + u.(h-Lt) + (u-beta sigma).Lt + (Vu).c.
    // The three norms include rounding allowances for the two FP32
    // matrix products. Return a symmetric bound around the shifted score.
    double sign_bound(int i, const float * meta, double & center) const {
        const auto * p = meta + correction;
        const auto * row = signs->rows + size_t(i)*(h.width/8);
        const int pos = llmcpu_sign_dot(int(h.width/256),row,reinterpret_cast<const int8_t *>(p+4));
        const auto * b = signs->errors + 2*i;
        const auto * r = radius + 4*i;
        center += double(b[0])*p[0]*(2*pos-double(p[1]));
        if (!(b[0] >= 0 && b[1] >= 0 && std::isfinite(center))) return INFINITY;
        return double(r[2])*p[2] + double(b[1])*p[3] + double(r[3])*meta[4];
    }
};

// Each worker quantizes a few kilobytes privately. No shared activation
// buffer survives a graph and no worker can overwrite another request.
struct Input {
    alignas(64) unsigned char bytes[8192/256*sizeof(block_q8_K)];
    const ggml_type_traits_cpu * type;
    const ggml_tensor * weight;
    int width;

    void quantize(const Screen & s, const void * x) {
        type = ggml_get_type_traits_cpu(s.head->type);
        weight = s.head;
        width = int(s.h.width);
        static_assert(sizeof(block_q8_0)*256 <= sizeof bytes);
        ggml_get_type_traits_cpu(type->vec_dot_type)->from_float(static_cast<const float *>(x), bytes, width);
    }

    float dot(int row) const {
        float score;
        const auto * w = static_cast<const char *>(weight->data) + size_t(row)*weight->nb[1];
        type->vec_dot(width, &score, 0, w, 0, bytes, 0, 1);
        return score;
    }

    float pack(Block * out, int bias, float * norm15) const {
        double norm2 = 0;
        double power = 0;
        for (int i=0; i<width/32; ++i) {
            const int8_t * q;
            float d;
            if (type->vec_dot_type == GGML_TYPE_Q8_0) {
                const auto & b = reinterpret_cast<const block_q8_0 *>(bytes)[i];
                q = b.qs;
                d = ggml_fp16_to_fp32(b.d);
            } else {
                const auto & b = reinterpret_cast<const block_q8_K *>(bytes)[i/8];
                q = b.qs + i%8*32;
                d = b.d;
            }
            if (!std::isfinite(d) || std::abs(d) > 0x1p32f || (d != 0 && std::abs(d) < 0x1p-32f))
                return -1;
            int sum = 0, squares = 0;
            for (int j=0; j<32; ++j) {
                // Avoid the exceptional signed byte in the reference
                // PSIGNB path. Ordinary ggml activations use [-127,127].
                if (q[j] == -128) return -1;
                sum += q[j];
                squares += int(q[j])*q[j];
            }
            std::memcpy(out[i].q, q, sizeof out[i].q);
            out[i].bias = -bias*sum;
            out[i].scale = d;
            norm2 += double(d)*d*squares;
            if (norm15) {
                // Hölder conjugate of 3 is 3/2. The input is already
                // quantized, so only 128 distinct powers are needed.
                static const auto lut = [] {
                    std::array<double,128> table{};
                    for (int j=0; j<128; ++j) table[j]=j*std::sqrt(double(j));
                    return table;
                }();
                double local = 0;
                for (int j=0; j<32; ++j) local += lut[std::abs(int(q[j]))];
                const double a = std::abs(double(d));
                power += a*std::sqrt(a)*local;
            }
        }
        // Round away from zero including the eventual FP32 multiply.
        if (norm15) {
            const double root = std::cbrt(power);
            *norm15 = float(root*root*(1.+0x1p-16));
        }
        return float(std::sqrt(norm2)*(1.+0x1p-16));
    }
};

// A column owns its estimate, input lengths and one exact lower
// bound per worker. Verification columns may share weight reads only.
void seed(const Screen & s, const Input & x, float * y, int first, int end, int ith) {
    if (s.sorted) {
        const int offset = llmcpu_unique_max(end-first,y+first);
        if (offset >= 0 && s.eligible[first+offset]) {
            y[s.h.rows+seeds+ith] = x.dot(first+offset);
            return;
        }
    }
    int best = -1;
    float high = -INFINITY;
    for (int i=first; i<end; ++i) {
        if (y[i] > high && s.eligible[i]) {
            high = y[i];
            best = i;
        }
    }
    if (best >= 0) y[s.h.rows+seeds+ith] = x.dot(best);
}

void single(const Screen & s, Block * blocks, float * y, int first, int end) {
    const int k = int(s.h.width);
    if (s.affine) {
        // All bounds use the unmodified quantized input. The integer
        // kernel operates in sixteenths of the original scale.
        const float projection=s.axis ? llmcpu_axis_dot(k/32,blocks,s.axis) : 0.f;
        if (s.lattice) {
            for (int b=0;b<k/32;++b) llmcpu::lattice_corrections(blocks[b].q,blocks[b].table);
            static const bool tagged=[] {
                if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr,"llmcpu octet lattice AVX-VNNI\n");
                return true;
            }();
            (void)tagged;
        } else {
            for (int b=0; b<k/32; ++b) blocks[b].scale *= 0x1p-4f;
        }
        (s.lattice ? llmcpu_lattice2 : llmcpu_screen2)(
            k/32,y+first,s.codes+size_t(first)*(k/32*10),blocks,(end-first)/8);
        if (s.axis) {
            llmcpu_axis_add((end-first)/8,y+first,s.factors+first,&projection);
            static const bool logged_axis = [] {
                if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr,"llmcpu vocabulary rank-one correction AVX2\n");
                return true;
            }();
            (void)logged_axis;
        }
        static const bool logged = [] {
            if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr,"llmcpu affine 2-bit screen AVX-VNNI\n");
            return true;
        }();
        (void) logged;
    } else if (s.mixed) {
        // The bounds and the reference use the original coordinate order.
        // Permute only this worker's 32-byte VNNI inputs for the estimate.
        for (int b=0; b<k/32; ++b) {
            int8_t q[32];
            std::memcpy(q,blocks[b].q,sizeof q);
            for (int i=0; i<32; ++i) blocks[b].q[i] = q[s.order[b][i]];
        }
        llmcpu_screen_mixed(k/32, y+first, s.codes+size_t(first)*(k/32*11), blocks, (end-first)/8);
        static const bool logged = [] {
            if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr,"llmcpu mixed 3/2-bit screen AVX-VNNI\n");
            return true;
        }();
        (void) logged;
    } else if (s.three) {
        llmcpu_screen3(k/32, y+first, s.codes+size_t(first)*(k/32*14), blocks, (end-first)/8);
        static const bool logged = [] {
            if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr,"llmcpu 3-bit screen AVX-VNNI\n");
            return true;
        }();
        (void) logged;
    } else {
        llmcpu_screen8(k/32, y+first, s.codes+size_t(first)*(k/32*18), blocks, (end-first)/8);
    }
}

template<int Columns>
struct EstimatePanel {
    Input x[Columns];
    Block blocks[Columns][8192/32];
};

template<int Columns>
void estimate_groups(ggml_tensor * dst, int ith, int nth, void * opaque, EstimatePanel<Columns> & panel) {
    const auto & s = *static_cast<const Screen *>(opaque);
    const int n = int(s.h.rows), k = int(s.h.width);
    const auto pitch = dst->ne[0];
    const int first = n/8*ith/nth*8, end = n/8*(ith+1)/nth*8;
    const bool allowed = nth <= max_workers && permitted.load(std::memory_order_relaxed);
    auto & x=panel.x;
    auto & blocks=panel.blocks;
    static_assert(sizeof(blocks[0]) == 16384);
    // With long drafts, keep a strip of codes in private cache while
    // four independent groups of four tokens consume it. At most 256
    // KiB of code bytes plus the inputs and output fragment are live.
    for (int col=0; col<dst->ne[1];) {
        const int count = std::min(Columns,int(dst->ne[1])-col);
        auto * y = static_cast<float *>(dst->data)+col*pitch;
        bool active[Columns] = {};
        for (int j=0; j<count; ++j) {
            auto * meta = y+j*pitch+n;
            if (ith == 0) {
                meta[0] = float(nth);
                meta[1] = meta[2] = meta[3] = meta[4] = -1;
            }
            if (!allowed) continue;
            meta[seeds+ith] = -INFINITY;
            x[j].quantize(s,static_cast<const float *>(dst->src[0]->data)+(col+j)*k);
            const float norm = x[j].pack(blocks[j],s.affine ? 1 : s.three ? 4 : 8,s.dual && ith == 0 ? meta+2 : nullptr);
            if (ith == 0) {
                meta[1] = norm;
                if (norm > 0 && s.basis) s.split_input(blocks[j],meta);
            }
            active[j] = norm > 0 && first < end;
        }
        ScreenRows::strips<Columns>(first,end,k/32,count,[&](int lo,int hi,int group,int width) {
            const auto * tile=width>1 ? s.codes+size_t(lo)*(k/32*14) : nullptr;
            if (width==4 && active[group] && active[group+1] && active[group+2] && active[group+3]) {
                llmcpu_screen3_quad(k/32,y+group*pitch+lo,tile,blocks+group,(hi-lo)/8,size_t(pitch)*sizeof(float));
                static const bool logged = [] {
                    if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr,"llmcpu four-column vocabulary screen AVX-VNNI\n");
                    return true;
                }();
                (void) logged;
            } else if (width==2 && active[group] && active[group+1]) {
                llmcpu_screen3_pair(k/32,y+group*pitch+lo,tile,blocks+group,(hi-lo)/8,size_t(pitch)*sizeof(float));
                static const bool logged = [] {
                    if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr,"llmcpu paired vocabulary screen AVX-VNNI\n");
                    return true;
                }();
                (void) logged;
            } else {
                // Odd tail, zero norm or unsupported activation in one column.
                for (int j=group; j<group+width; ++j)
                    if (active[j]) single(s,blocks[j],y+j*pitch,lo,hi);
            }
        });
        for (int j=0; j<count; ++j)
            if (active[j]) seed(s,x[j],y+j*pitch,first,end,ith);
        col += count;
    }
}

void estimate(ggml_tensor * dst, int ith, int nth, void * opaque) {
    static const bool quad=[] {
        const auto * value = std::getenv("LLMCPU_SCREEN_QUAD");
        return value && !std::strcmp(value,"1");
    }();
    static const bool tile=[] {
        const auto * value=std::getenv("LLMCPU_SCREEN_TILE");
        return !value || std::strcmp(value,"0")!=0;
    }();
    if (quad && tile && dst->ne[1]>32) {
        // Keep the larger scratch off the worker stack. Validity, norms
        // and seeds are always initialized again for this graph.
        static thread_local std::unique_ptr<EstimatePanel<16>> storage;
        if (!storage) storage.reset(new EstimatePanel<16>);
        static const bool logged=[] {
            if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr,"llmcpu vocabulary cache block 16\n");
            return true;
        }();
        (void)logged;
        estimate_groups(dst,ith,nth,opaque,*storage);
    } else if (quad && dst->ne[1]>=4) {
        EstimatePanel<4> local;
        estimate_groups(dst,ith,nth,opaque,local);
    } else {
        EstimatePanel<2> local;
        estimate_groups(dst,ith,nth,opaque,local);
    }
}

float cutoff(const Screen & s, const float * meta) {
    if (!(meta[1] > 0) || (s.dual && !(meta[2] > 0))) return -INFINITY;
    if (s.basis && (!(meta[3] > 0) || !(meta[4] >= 0))) return -INFINITY;
    const float lower = *std::max_element(meta+seeds, meta+seeds+int(meta[0]));
    return ScreenRows::cutoff(lower,s.cap);
}

void trace_bounded() {
    static const bool traced = [] {
        if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr, "llmcpu bounded greedy AVX-VNNI\n");
        return true;
    }();
    (void) traced;
}

void refine_column(const Screen & s, const float * coarse, const float * src, float * out, int first, int end) {
    const auto * meta = coarse+s.h.rows;
    const float threshold = cutoff(s,meta);
    Input x;
    x.quantize(s,src);
    if (threshold == -INFINITY) {
        for (int i=first; i<end; ++i) out[i] = x.dot(i);
        return;
    }
    trace_bounded();
    // Strict comparison keeps ties. Non-finite upper bounds fall back
    // to the original quantized dot product. The radius also includes
    // FP32 multiplication, accumulation and reduction error.
    for (int i=first; i<end; ++i) {
        const float upper = coarse[i] + s.bound(i,meta);
        if (upper < threshold && std::isfinite(upper)) {
            out[i] = -INFINITY;
            continue;
        }
        if (s.signs && std::isfinite(upper)) {
            double center = coarse[i];
            const double delta = s.sign_bound(i,meta,center);
            if (center + delta < threshold) {
                out[i] = -INFINITY;
                continue;
            }
        }
        out[i] = x.dot(i);
    }
}

// The first graph operation writes per-worker shortlists. The graph
// boundary makes every count available before any consumer partitions
// its slice. No per-row lock, task queue or persistent scratch is needed.
void shortlist(ggml_tensor * dst, int ith, int nth, void * opaque) {
    const auto & s = *static_cast<const Screen *>(opaque);
    const int n = int(s.h.rows);
    for (int col=0; col<dst->ne[1]; ++col) {
        const auto * coarse = static_cast<const float *>(dst->src[0]->data)+col*dst->src[0]->ne[0];
        auto * list = static_cast<int32_t *>(dst->data)+col*dst->ne[0];
        ScreenRows::select(list,n,coarse,s.radius,coarse+n,cutoff(s,coarse+n),ith,nth);
    }
}

// Once the bounds have produced a sorted list, the next row's address
// no longer depends on a floating-point comparison. The exact loop can
// overlap its current dot with misses on two further rows. Sign filters
// write only to local scratch. The shared list still defines every
// worker's output boundaries and must stay immutable until the barrier.
bool sparse_q8(const Screen & s, const Input & x, const int32_t * list, const float * coarse,
               float * out, int ith, int nth, float threshold) {
    if (x.weight->type != GGML_TYPE_Q8_0 || x.width%128 || x.width>8192 ||
        x.weight->nb[1] != x.width/32*sizeof(block_q8_0)) return false;
    alignas(64) unsigned char packed[256*96];
    const int blocks=x.width/32;
    if (llmcpu_prepare32_mantissa(blocks,packed,x.bytes,128)) return false;
    const auto * base=static_cast<const char *>(x.weight->data);
    ScreenRows::chunks(list,int(s.h.rows),out,ith,nth,[&](int start, const int32_t * ids, int count) {
        const char * w=base+size_t(start)*x.weight->nb[1];
        auto batch=[&](const int32_t * rows,int n) {
            if (!n) return;
            llmcpu_pick8(blocks,out+start,w,packed,n,rows);
            static const bool logged=[] {
                if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr,"llmcpu sparse Q8_0 AVX-VNNI\n");
                return true;
            }();
            (void)logged;
        };
        if (!s.signs) {
            batch(ids,count);
            return;
        }
        const auto * meta=coarse+s.h.rows;
        alignas(64) int32_t survivors[256];
        int kept=0;
        for (int j=0;j<count;++j) {
            const int i=start+ids[j];
            if (std::isfinite(coarse[i])) {
                double center=coarse[i];
                const double delta=s.sign_bound(i,meta,center);
                if (center+delta < threshold) continue;
            }
            survivors[kept++]=ids[j];
            if (kept==256) {
                batch(survivors,kept);
                kept=0;
            }
        }
        batch(survivors,kept);
    });
    return true;
}

void refine(ggml_tensor * dst, int ith, int nth, void * opaque) {
    const auto & s = *static_cast<const Screen *>(opaque);
    const int n = int(s.h.rows);
    for (int col=0; col<dst->ne[1]; ++col) {
        const auto * coarse = static_cast<const float *>(dst->src[0]->data)+col*dst->src[0]->ne[0];
        const auto * src = static_cast<const float *>(dst->src[1]->data)+col*s.h.width;
        auto * out = static_cast<float *>(dst->data)+col*n;
        if (s.sorted) {
            const auto * counts = dst->src[3];
            const auto * list = static_cast<const int32_t *>(counts->data)+col*counts->ne[0];
            if (list[0]) {
                trace_bounded();
                static const bool logged = [] {
                    if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr,"llmcpu balanced vocabulary AVX2\n");
                    return true;
                }();
                (void)logged;
                Input x;
                x.quantize(s,src);
                const auto * meta = coarse+n;
                const float threshold = cutoff(s,meta);
                if (s.prefetch && sparse_q8(s,x,list,coarse,out,ith,nth,threshold)) continue;
                ScreenRows::refine(list,n,out,ith,nth,[&](int i) {
                    if (s.signs && std::isfinite(coarse[i])) {
                        double center = coarse[i];
                        const double delta = s.sign_bound(i,meta,center);
                        if (center + delta < threshold) return -INFINITY;
                    }
                    return x.dot(i);
                });
                continue;
            }
        }
        refine_column(s,coarse,src,out,n*ith/nth,n*(ith+1)/nth);
    }
}

// The graph boundary publishes every producer's results. Give each
// column one owner for the final scan and any exceptional full repair.
void restore(ggml_tensor * dst, int ith, int nth, void * opaque) {
    const auto & s=*static_cast<const Screen *>(opaque);
    for (int col=ith; col<dst->ne[1]; col+=nth) {
        auto * scores=static_cast<float *>(dst->data)+col*s.h.rows;
        Input x;
        bool ready=false;
        if (ScreenRows::restore(s.vocab,scores,s.eligible.data(),s.cap,[&](int i) {
            if (!ready) {
                x.quantize(s,static_cast<const float *>(dst->src[1]->data)+col*s.h.width);
                ready=true;
            }
            return x.dot(i);
        }) && std::getenv("LLMCPU_TRACE"))
            std::fprintf(stderr,"llmcpu restored ambiguous vocabulary scores\n");
    }
}

// Check every bound and both ordinary and end-token-suppressed winners.
// The candidate-history test also reproduces the mask after comparison. One
// writer is essential even when the backend chooses more than one task.
bool compare_column(const Screen & s, const float * subset, const float * full, const float * coarse) {
    const float norm = coarse[s.h.rows+1];
    const float * meta = coarse+s.h.rows;
    const float threshold = cutoff(s,meta);
    int corrected=0, escaped=0;
    int kept=0, different=0, outside=0, lost=0;
    float high=-INFINITY, active=-INFINITY;
    for (int i=0; i<s.vocab; ++i) {
        high = std::max(high, full[i]);
        if (s.eligible[i]) active = std::max(active, full[i]);
        if (norm > 0 && !(std::abs(double(full[i])-coarse[i]) <= s.bound(i,coarse+s.h.rows))) ++outside;
        if (s.signs && threshold != -INFINITY && coarse[i]+s.bound(i,meta) >= threshold) {
            double center = coarse[i];
            const double delta = s.sign_bound(i,meta,center);
            ++corrected;
            if (!(std::abs(double(full[i])-center) <= delta)) ++escaped;
        }
        if (subset[i] == -INFINITY) continue;
        ++kept;
        if (std::memcmp(full+i, subset+i, sizeof(float))) ++different;
    }
    for (int i=0; i<s.vocab; ++i)
        if ((full[i] == high || (s.eligible[i] && full[i] == active)) && subset[i] == -INFINITY) ++lost;
    std::fprintf(stderr, "llmcpu screen check %d %d %d %d %d %d\n",
                 s.vocab, kept, different, outside, lost, int(norm > 0));
    if (s.signs && norm > 0)
        std::fprintf(stderr, "llmcpu sign check %d %d %d %d\n",
                     s.vocab, threshold == -INFINITY ? s.vocab : corrected, kept, escaped);
    return !lost && !outside && !escaped && !different;
}

void compare(ggml_tensor * dst, int ith, int, void * opaque) {
    if (ith) return;
    const auto & s = *static_cast<const Screen *>(opaque);
    const auto * subset = static_cast<const float *>(dst->src[0]->data);
    const auto * full = static_cast<const float *>(dst->src[1]->data);
    const auto * coarse = static_cast<const float *>(dst->src[2]->data);
    const int cols = int(dst->ne[1]);
    if (cols > 1) std::fprintf(stderr,"llmcpu screen group %d\n",cols);
    bool valid = true;
    for (int j=0; j<cols; ++j)
        valid &= compare_column(s,subset+j*s.h.rows,full+j*s.h.rows,coarse+j*dst->src[2]->ne[0]);
    const size_t count = size_t(cols)*s.h.rows;
    std::memcpy(dst->data, full, count*sizeof(float));
    // Give the drafter exactly the same available IDs in the shadow
    // and screened passes. The independently computed full scores are
    // used above to certify even the rows discarded by the search.
    if (valid && std::getenv("LLMCPU_DRAFT_RECENT")) {
        static const bool logged=[] {
            std::fprintf(stderr,"llmcpu masked reference candidates\n");
            return true;
        }();
        (void)logged;
        auto * out=static_cast<float *>(dst->data);
        for (size_t i=0; i<count; ++i) if (subset[i]==-INFINITY) out[i]=-INFINITY;
    }
}
} // namespace

void llmcpu_screen_permit(bool enabled) {
    permitted.store(enabled, std::memory_order_relaxed);
}

ggml_tensor * llmcpu_screen(ggml_context * ctx, ggml_tensor * original, const llama_vocab & vocab, float cap) {
    if (!std::getenv("LLMCPU_SCREEN") || !llmcpu_vnni() || original->op != GGML_OP_MUL_MAT ||
        original->src[2] || original->src[3] || !ggml_is_matrix(original)) return original;
    const int64_t columns = original->ne[1];
    if (columns != 1) {
        const char * limit = std::getenv("LLMCPU_SCREEN_BATCH");
        if (!limit || columns < 2 || columns > 512 || columns > std::atoi(limit)) return original;
    }
    auto * head = original->src[0];
    auto * input = original->src[1];
    if (!head->buffer || !head->data || head->op != GGML_OP_NONE || head->view_src ||
        (head->type != GGML_TYPE_Q8_0 && head->type != GGML_TYPE_Q6_K) ||
        input->type != GGML_TYPE_F32 || !ggml_is_matrix(input) || input->ne[1] != columns || !ggml_is_contiguous(input) ||
        !ggml_is_matrix(head) || !ggml_is_contiguous(head) || head->ne[0] != input->ne[0]) return original;
    const auto * buffer = ggml_backend_buffer_name(head->buffer);
    if (std::strcmp(buffer, "CPU") && std::strcmp(buffer, "CPU_Mapped")) return original;

#ifdef _WIN32
    static Screen s(std::filesystem::path(_wgetenv(L"LLMCPU_SCREEN")).u8string(), vocab, head, cap);
#else
    static Screen s(std::getenv("LLMCPU_SCREEN"), vocab, head, cap);
#endif
    if (s.head != head || (columns > 1 && (!s.three || s.mixed))) return original;
    ggml_tensor * inputs[] = {input, head};
    const int scratch = correction + (s.signs ? 4+s.h.width/4 : 0);
    auto * y = ggml_custom_4d(ctx, GGML_TYPE_F32, s.h.rows+scratch, columns, 1, 1,
                             inputs, 2, estimate, GGML_N_TASKS_MAX, &s);
    ggml_tensor * args[] = {y, input, head, nullptr};
    if (s.sorted)
        args[3] = ggml_custom_4d(ctx, GGML_TYPE_I32, s.h.rows+ScreenRows::offset, columns, 1, 1,
                                 args, 1, shortlist, GGML_N_TASKS_MAX, &s);
    auto * scores = ggml_custom_4d(ctx, GGML_TYPE_F32, s.h.rows, columns, 1, 1,
                                  args, s.sorted ? 4 : 3, refine, GGML_N_TASKS_MAX, &s);
    scores = ggml_custom_inplace(ctx,scores,inputs,2,restore,GGML_N_TASKS_MAX,&s);
    if (!s.check) return scores;
    ggml_tensor * refs[] = {scores, original, y};
    return ggml_custom_4d(ctx, GGML_TYPE_F32, s.h.rows, columns, 1, 1, refs, 3, compare, 1, &s);
}
