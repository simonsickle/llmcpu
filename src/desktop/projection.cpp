// Candidate search for MTP and DSpark prediction graphs. Only the draft reads this
// approximation. Candidate scores are re-evaluated with the original
// quantized head. The target still verifies every position normally.
#include "repack.h"
#include "ggml-cpu.h"
#include "llama-mmap.h"
#include "llama-model.h"
#include "llama.h"
#include "recent.hpp"
#include "rows.h"
#include "slab8.hpp"
#include <memory>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <vector>

extern "C" {
bool llmcpu_vnni();
void llmcpu_q6k_five(int, float *, const void *, const void *, int);
void llmcpu_f32_wide(int, float *, const float *, const float *, int, int);
void llmcpu_sketch8(int, float *, const void *, const unsigned char *, int);
int llmcpu_unique_max(int, const float *);
}

namespace {
struct Header {
    char tag[8];
    uint32_t rows, width, rank, kind;
    unsigned char reserved[40];
};
static_assert(sizeof(Header) == 64);

struct Search {
    llama_file source;
    llama_mmap map;
    Header h;
    const float * basis;
    const char * packed;
    int keep;
    int candidates;

    explicit Search(const std::string & path) : source(path.c_str(), "rb"), map(&source) {
        if (map.size() < sizeof h) throw std::runtime_error("Truncated MTP projection");
        std::memcpy(&h, map.addr(), sizeof h);
        if (std::memcmp(h.tag, "LMCPUR1", 8) || h.rank < 32 || h.rank > 1024 || h.rank%32 ||
            h.width < h.rank || h.width > 8192 || h.width%32 || h.rows < 1024 || h.rows > 1048576 ||
            h.rows%8 || (h.kind != GGML_TYPE_Q4_0 && h.kind != GGML_TYPE_Q6_K) ||
            map.size() != sizeof h + sizeof(float)*h.width*h.rank + size_t(h.rows)*(h.rank+8))
            throw std::runtime_error("Incompatible MTP projection");
        basis = reinterpret_cast<const float *>(static_cast<const char *>(map.addr())+sizeof h);
        packed = reinterpret_cast<const char *>(basis + h.width*h.rank);
        const char * n = std::getenv("LLMCPU_DRAFT_CANDIDATES");
        candidates = std::clamp(n ? std::atoi(n) : 1024, 1, 65536);
        const char * prefix = std::getenv("LLMCPU_DRAFT_KEEP");
        keep = std::clamp(prefix ? std::atoi(prefix) : 4096, 0, int(h.rows)-512) & ~7;
        std::fprintf(stderr, "llmcpu MTP projection rank %u, %d candidates, %d prefix, 512 tail\n",
                     h.rank, candidates, keep);
    }
};

// The bundled server has one draft per process. The mmap stays live for
// all of its graphs. Keep the tensor itself scoped to each graph below.
Search & get_search() {
#ifdef _WIN32
    static Search search(std::filesystem::path(_wgetenv(L"LLMCPU_DRAFT_PROJECTION")).u8string());
#else
    static Search search(std::getenv("LLMCPU_DRAFT_PROJECTION"));
#endif
    return search;
}

void project(ggml_tensor * dst, int ith, int nth, void * opaque) {
    const auto & s = *static_cast<const Search *>(opaque);
    const auto * x = static_cast<const float *>(dst->src[0]->data);
    const int k = int(s.h.width);
    const int first = int(s.h.rank/2)*ith/nth;
    const int end = int(s.h.rank/2)*(ith+1)/nth;
    if (first < end)
        llmcpu_f32_wide(k*4, static_cast<float *>(dst->data)+2*first, s.basis+2*first*k,
                        x, k*4, end-first);
}

struct Candidate {
    float score;
    int row;
};

// There is one active MTP request per bundled server. Only the
// submitting thread inspects target logits. Publish an immutable list
// for the draft workers, since ggml may reuse a graph across requests.
struct Observer {
    llama_context * target=nullptr;
    llmcpu::RecentHistory history;
    float floor=-std::numeric_limits<float>::infinity();
    float gap=-1.f;
};
thread_local Observer observer;
std::shared_ptr<const llmcpu::RecentRows> current;

int recent_prefix() {
    static const int n=[] {
        const char * env=std::getenv("LLMCPU_DRAFT_RECENT");
        return env && llmcpu_vnni() ? std::atoi(env) : -1;
    }();
    return n;
}

struct Rescore {
    const ggml_tensor * head;
    const ggml_type_traits_cpu * traits;
    float * out;
    int width, group;
    bool q40 = false;
    alignas(32) unsigned char prepared[8192/32*40];
    alignas(32) unsigned char activation[8192/256*sizeof(block_q8_K)];

    Rescore(const ggml_tensor * matrix, const float * input, float * scores)
        : head(matrix), traits(ggml_get_type_traits_cpu(matrix->type)), out(scores),
          width(int(matrix->ne[0])), group(!std::strcmp(ggml_backend_buffer_name(matrix->buffer),"CPU_REPACK") ? 8 : 1) {
        static_assert(sizeof(block_q8_0)*256 <= sizeof activation);
        ggml_get_type_traits_cpu(traits->vec_dot_type)->from_float(input, activation, width);
        if (group==8 && matrix->type==GGML_TYPE_Q4_0 && llmcpu_use_q40() &&
            !llmcpu_prepare_q40(width/32,prepared,activation)) {
            // One conversion per worker and position, even for thousands
            // of isolated tiles of eight nonconsecutive vocabulary rows.
            static const bool traced=[] {
                if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr,"llmcpu Q4_0 shortlist AVX-VNNI\n");
                return true;
            }();
            (void)traced;
            q40=true;
        }
    }
    void operator()(int offset, int count) const {
        if (count<=0) return;
        const auto * w=static_cast<const char *>(head->data);
        if (q40) {
            llmcpu_q40(width/32,out+offset,w+offset*head->nb[1],prepared,count/8);
        } else if (group==8) {
            ggml_gemv_q4_0_8x8_q8_0(width, out+offset, 0, w+offset*head->nb[1], activation, 1, count);
        } else {
            for (int j=offset; j<offset+count; ++j)
                traits->vec_dot(width, out+j, 0, w+j*head->nb[1], 0, activation, 0, 1);
        }
    }
};

void recent_score(ggml_tensor * dst, int ith, int nth, void * opaque) {
    const auto * head=static_cast<const ggml_tensor *>(opaque);
    const auto * input=static_cast<const float *>(dst->src[0]->data);
    auto * out=static_cast<float *>(dst->data);
    const auto select=std::atomic_load(&current);
    const int n=int(head->ne[1]);
    const Rescore rescore(head,input,out);
    const int group=rescore.group;
    if (!select || select->vocab!=n) {
        const int first=n/group*ith/nth*group;
        rescore(first,n/group*(ith+1)/nth*group-first);
        return;
    }
    static const bool trace=[&] {
        if (std::getenv("LLMCPU_TRACE"))
            std::fprintf(stderr,"llmcpu recent MTP AVX2 %d prefix, %d per tile\n",select->keep,group);
        return true;
    }();
    (void)trace;
    // Balance by the number of real dot products. Each worker owns the
    // gaps after its respective rows, so filling skipped logits needs no
    // barrier. Consecutive tiles share one repacked kernel invocation.
    const int total=select->count(group);
    const int begin=total*ith/nth, end=total*(ith+1)/nth;
    if (begin==end) return;
    const int first=select->row(begin,group);
    const int stop=select->row(end,group);
    std::fill(out+(begin ? first : 0),out+stop,-INFINITY);
    for (int i=begin; i<end;) {
        const int row=select->row(i,group);
        int j=i+1;
        while (j<end && select->row(j,group)==row+group*(j-i)) ++j;
        rescore(row,group*(j-i));
        i=j;
    }
}

// The base columns use the same row set. Quantize each activation once
// per worker, then decode a Q6_K row once for all positions. Hold the
// column sums in the same order as the original single-vector dot.
static void spark_panel(const ggml_tensor * head,ggml_tensor * dst,
                        const llmcpu::RecentRows & ids,int begin,int end) {
    constexpr int blocks=9;
    constexpr int columns=5;
    const int rows=int(head->ne[1]);
    const int start=begin ? ids.row(begin,1) : 0;
    const int stop=end==ids.count(1) ? rows : ids.row(end,1);
    const auto * w=static_cast<const char *>(head->data);
    const auto * src=static_cast<const float *>(dst->src[0]->data);
    const auto quantize=ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float;
    alignas(64) block_q8_K activation[columns][blocks];
    float * out[columns];
    for (int j=0; j<columns; ++j) {
        quantize(src+size_t(j)*blocks*QK_K,activation[j],blocks*QK_K);
        out[j]=static_cast<float *>(dst->data)+size_t(j)*rows;
        std::fill(out[j]+start,out[j]+stop,-INFINITY);
    }
    float sums[columns];
    for (int i=begin; i<end; ++i) {
        const int row=ids.row(i,1);
        const auto * weights=w+size_t(row)*head->nb[1];
        llmcpu_q6k_five(blocks,sums,weights,activation,sizeof activation[0]);
        for (int j=0; j<columns; ++j) out[j][row]=sums[j];
    }
    if (!begin && std::getenv("LLMCPU_TRACE")) {
        static thread_local unsigned seen=0;
        if (!(seen&(1u<<columns))) {
            seen|=1u<<columns;
            std::fprintf(stderr,"llmcpu DSpark panel AVX-VNNI %d\n",columns);
        }
    }
}

// At eight positions the pinned CPU runtime switches to a different
// reduction tree. Match its block-level rounding for the sparse case
// and for uncategorized requests that need every physical row.
static void spark_tiled(const ggml_tensor * head,ggml_tensor * dst,
                        const llmcpu::RecentRows * ids,int begin,int end) {
    constexpr int blocks=9, columns=8;
    const int rows=int(head->ne[1]);
    const int start=ids && begin ? ids->row(begin,1) : begin;
    const int stop=ids ? (end==ids->count(1) ? rows : ids->row(end,1)) : end;
    const auto * w=static_cast<const char *>(head->data);
    const auto * src=static_cast<const float *>(dst->src[0]->data);
    const auto quantize=ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float;
    llmcpu::Slab8 panel[blocks];
    alignas(64) block_q8_K activation[blocks];
    float * out[columns];
    for (int j=0; j<columns; ++j) {
        quantize(src+size_t(j)*blocks*QK_K,activation,blocks*QK_K);
        for (int k=0; k<blocks; ++k) panel[k].put(j,activation[k]);
        out[j]=static_cast<float *>(dst->data)+size_t(j)*rows;
        if (ids) std::fill(out[j]+start,out[j]+stop,-INFINITY);
    }
    for (int i=begin; i<end; ++i) {
        const int row=ids ? ids->row(i,1) : i;
        float sums[columns];
        llmcpu_q6k_tiled8(blocks,sums,w+size_t(row)*head->nb[1],panel);
        for (int j=0; j<columns; ++j) out[j][row]=sums[j];
    }
    if (!begin && ids) {
        static const bool traced=[] {
            if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr,"llmcpu DSpark tiled AVX-VNNI 8\n");
            return true;
        }();
        (void)traced;
    }
}

// The Inkling prediction model uses the same token IDs for two
// projections. Its first matrix has physical padding, the recurrent
// correction does not. Never ask either matrix for a row past its end.
void spark_score(ggml_tensor * dst,int ith,int nth,void * opaque) {
    const auto * head=static_cast<const ggml_tensor *>(opaque);
    const auto select=std::atomic_load(&current);
    const int width=int(head->ne[0]), rows=int(head->ne[1]);
    const bool active=select && select->vocab==200058 && rows>=select->vocab;
    const int total=active ? select->count(1) : rows;
    const int begin=total*ith/nth, end=total*(ith+1)/nth;
    if (begin==end) return;
    if (active && !ith && std::getenv("LLMCPU_TRACE")) {
        static thread_local int reported=0;
        const int bit=width==256 ? 1 : 2;
        if (!(reported&bit)) {
            reported|=bit;
            std::fprintf(stderr,"llmcpu DSpark recent AVX2 %d %d %d\n",select->keep,width,rows);
        }
    }
    if (width==2304 && dst->ne[1]==8 && llmcpu_tiled_eligible(head,dst->src[0])) {
        spark_tiled(head,dst,active ? select.get() : nullptr,begin,end);
        return;
    }
    static const bool panel=[] {
        const auto * mode=std::getenv("LLMCPU_DSPARK_PANEL");
        return mode && !std::strcmp(mode,"1") && llmcpu_vnni();
    }();
    if (panel && active && width==2304 && dst->ne[1]==5) {
        spark_panel(head,dst,*select,begin,end);
        return;
    }
    for (int column=0; column<dst->ne[1]; ++column) {
        const auto * x=static_cast<const float *>(dst->src[0]->data)+size_t(column)*width;
        auto * out=static_cast<float *>(dst->data)+size_t(column)*rows;
        const Rescore rescore(head,x,out);
        if (!active) {
            rescore(begin,end-begin);
            continue;
        }
        // Every worker owns a disjoint slice of real scores and the
        // gaps between them. The last also masks any physical padding.
        const int start=begin ? select->row(begin,1) : 0;
        const int stop=end==total ? rows : select->row(end,1);
        std::fill(out+start,out+stop,-INFINITY);
        for (int i=begin; i<end; ++i) rescore(select->row(i,1),1);
    }
}

void spark_check(ggml_tensor * dst,int ith,int,void * opaque) {
    if (ith) return;
    const auto * head=static_cast<const ggml_tensor *>(opaque);
    const auto * subset=static_cast<const float *>(dst->src[0]->data);
    const auto * full=static_cast<const float *>(dst->src[1]->data);
    const auto select=std::atomic_load(&current);
    for (int j=0; j<dst->ne[1]; ++j) {
        int kept=0, different=0;
        for (int i=0; i<dst->ne[0]; ++i) {
            if (subset[i]==-INFINITY) continue;
            ++kept;
            if (std::memcmp(full+i,subset+i,sizeof(float))) ++different;
        }
        if (select && select->vocab==200058) {
            GGML_ASSERT(kept==select->count(1));
            for (int i=0; i<kept; ++i) GGML_ASSERT(subset[select->row(i,1)]!=-INFINITY);
            const int best=llmcpu_unique_max(select->vocab,full);
            std::fprintf(stderr,"llmcpu DSpark check %d %d %d %d\n",int(head->ne[0]),kept,different,
                         best<0 ? -1 : int(subset[best]!=-INFINITY));
        }
        subset+=dst->ne[0];
        full+=dst->ne[0];
    }
    // Feed the full scores back to the Markov chain and sampler.
    std::memcpy(dst->data,dst->src[1]->data,ggml_nbytes(dst));
}

void score(ggml_tensor * dst, int ith, int nth, void * opaque) {
    const auto & s = get_search();
    const auto * projection = static_cast<const float *>(dst->src[0]->data);
    const auto * input = static_cast<const float *>(dst->src[1]->data);
    const auto * head = static_cast<const ggml_tensor *>(opaque);
    auto * out = static_cast<float *>(dst->data);
    const int rank = int(s.h.rank), rows = int(s.h.rows);

    // Quantize one short vector per worker. Identical local copies avoid
    // an extra graph node, thread barrier and shared mutable scratch.
    alignas(32) unsigned char x[1024];
    float high = 0;
    for (int i=0; i<rank; ++i) high = std::max(high, std::abs(projection[i]));
    const float scale = high > 0 && std::isfinite(high) ? 127.0f/high : 0;
    for (int i=0; i<rank; ++i) {
        const float v = scale*projection[i];
        x[i] = std::isfinite(v) ? static_cast<unsigned char>(128 + int(std::nearbyint(std::clamp(v, -127.f, 127.f)))) : 128;
    }
    const Rescore rescore(head,input,out);
    const int group=rescore.group;

    // Share both common tokens and the search interval across workers.
    // The projection stores eight neighboring vocabulary rows per tile.
    auto split = [&](int n, int t) { return n/8*t/nth*8; };
    const int start = split(s.keep, ith);
    rescore(start, split(s.keep, ith+1)-start);
    const int tail = rows-512;
    rescore(tail + split(512, ith), split(512, ith+1)-split(512, ith));
    const int first = s.keep+split(tail-s.keep, ith);
    const int end = s.keep+split(tail-s.keep, ith+1);
    if (end <= first) return;
    llmcpu_sketch8(rank, out+first, s.packed+size_t(first)*(rank+8), x, (end-first)/8);

    // A repacked Q4_0 matrix is only addressable in complete eight-row
    // tiles. Keep the best tile scores and refine every row in each.
    static thread_local std::vector<Candidate> temp;
    temp.resize((end-first)/group);
    auto * next = temp.data();
    for (int i=first; i<end; i+=group) {
        const float value = group == 1 ? out[i] : *std::max_element(out+i, out+i+group);
        *next++ = {std::isfinite(value) ? value : -INFINITY, i};
    }
    std::fill(out+first, out+end, -INFINITY);
    const int budget = std::min(int(temp.size()), (s.candidates+nth-1)/nth);
    if (budget < int(temp.size()))
        std::nth_element(temp.begin(), temp.begin()+budget, temp.end(), [](Candidate a, Candidate b) {
            return a.score != b.score ? a.score > b.score : a.row < b.row;
        });
    for (int j=0; j<budget; ++j) rescore(temp[j].row, group);
}

// A development check runs both graphs on the very same hidden vector,
// measures coverage, and always returns the original full draft logits.
void compare(ggml_tensor * dst, int ith, int, void *) {
    // The CPU planner uses n_tasks as a hint. The graph can still call
    // every worker. Only one may write the result and report this step.
    if (ith != 0) return;
    const int count = int(dst->ne[0]);
    const auto * subset = static_cast<const float *>(dst->src[0]->data);
    const auto * full = static_cast<const float *>(dst->src[1]->data);
    const int best = llmcpu_unique_max(count, full);
    int kept=0, different=0;
    for (int i=0; i<count; ++i) {
        if (subset[i] == -INFINITY) continue;
        ++kept;
        if (std::memcmp(full+i, subset+i, sizeof(float))) ++different;
    }
    const bool control = best >= count-512;
    const int keep=recent_prefix()>=0 ? recent_prefix() : get_search().keep;
    const bool reserved = best >= 0 && (best < keep || control);
    const bool fixed = best >= 0 && (best < 32768 || control);
    std::fprintf(stderr, "llmcpu projection check %d %d %d %d %d\n",
                 best < 0 ? -1 : int(subset[best] != -INFINITY), kept, different, int(reserved), int(fixed));
    std::memcpy(dst->data, full, size_t(count)*sizeof(float));
}
} // namespace

// Restrict only the local greedy DSpark graph on the supported Inkling
// layout. Differently shaped, offloaded, adapter and training graphs
// retain their original projections.
ggml_tensor * llmcpu_dspark_projection(ggml_context * ctx,ggml_tensor * head,ggml_tensor * input) {
    if (!std::getenv("LLMCPU_DSPARK_RECENT") || recent_prefix()<0 || !head || !input ||
        !head->buffer || !head->data || head->op!=GGML_OP_NONE || head->view_src ||
        head->type!=GGML_TYPE_Q6_K || input->type!=GGML_TYPE_F32 ||
        !ggml_is_contiguous(input) || !ggml_is_matrix(input) || !ggml_is_matrix(head) ||
        !ggml_is_contiguous(head) || head->ne[0]!=input->ne[0] ||
        input->ne[1]<1 || input->ne[1]>8) return nullptr;
    const bool correction=head->ne[0]==256 && head->ne[1]==200058;
    const bool base=head->ne[0]==2304 && head->ne[1]==201024;
    if (!base && !correction) return nullptr;
    // Forced tiling below the eight-column threshold is a diagnostic
    // setting. Keep ggml's complete head for those uncommon shapes.
    if (input->ne[1]!=8 && llmcpu_tiled_eligible(head,input)) return nullptr;
    const char * type=ggml_backend_buffer_name(head->buffer);
    if (std::strcmp(type,"CPU_Mapped") && std::strcmp(type,"CPU")) return nullptr;
    auto * scores=ggml_custom_4d(ctx,GGML_TYPE_F32,head->ne[1],input->ne[1],1,1,
                                 &input,1,spark_score,GGML_N_TASKS_MAX,head);
    if (!std::getenv("LLMCPU_PROJECTION_CHECK")) return scores;
    ggml_tensor * refs[]={scores,ggml_mul_mat(ctx,head,input)};
    return ggml_custom_4d(ctx,GGML_TYPE_F32,head->ne[1],input->ne[1],1,1,
                          refs,2,spark_check,1,head);
}

void llmcpu_recent_begin(llama_context * target) {
    const int prefix=recent_prefix();
    if (prefix<0) return;
    std::atomic_store(&current,std::shared_ptr<const llmcpu::RecentRows>{});
    observer.target=nullptr;
    observer.gap=-1.f;
    if (target && observer.history.reset(llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(target))),prefix,
                                         std::getenv("LLMCPU_DSPARK_RECENT")!=nullptr)) {
        observer.target=target;
        // Only Inkling applies cap*tanh(z/cap) after the output matrix.
        // Qwen's unused hparam defaults to 30 but its graph passes raw
        // scores, including the -infinity mask, to the sampler.
        const auto * model=llama_get_model(target);
        const bool capped=model->arch==LLM_ARCH_INKLING2 || model->arch==LLM_ARCH_INKLING2_LOOP;
        const float cap=capped ? model->hparams.f_final_logit_softcapping : 0.0f;
        observer.floor=std::getenv("LLMCPU_SCREEN") && cap>0 ? -cap : -std::numeric_limits<float>::infinity();
    }
}

float llmcpu_recent_gap() {
    return observer.gap;
}

void llmcpu_recent_observe(llama_context * ctx, int index) {
    if (!ctx || ctx!=observer.target) return;
    const float * scores=llama_get_logits_ith(ctx,index);
    observer.history.observe(scores,observer.floor);
    // The score margin concerns the last committed step only. A
    // screen can hide a runner-up, so this can only guide scheduling.
    static const bool margin=[] {
        const auto * flag=std::getenv("LLMCPU_DRAFT_ADAPTIVE");
        return flag && !std::strcmp(flag,"2");
    }();
    if (margin && scores) {
        observer.gap=llmcpu_score_gap(observer.history.vocab,scores);
        static const bool logged=[] {
            if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr,"llmcpu target margin AVX2\n");
            return true;
        }();
        (void)logged;
    } else observer.gap=-1.f;
    // The trace must demonstrate that the draft actually saw a mask,
    // even when the screen fell back to a full row on another step.
    static const bool trace=std::getenv("LLMCPU_SCREEN") && std::getenv("LLMCPU_TRACE");
    static thread_local bool seen=false;
    if (trace && scores && !seen) {
        const auto end=scores+observer.history.vocab;
        if (std::find(scores,end,observer.floor)!=end) {
            std::fprintf(stderr,"llmcpu recent screened target AVX2\n");
            seen=true;
        }
    }
}

void llmcpu_recent_publish(const std::vector<int32_t> * prompt, int32_t last, bool eligible) {
    if (recent_prefix()<0) return;
    std::shared_ptr<const llmcpu::RecentRows> next;
    if (eligible && observer.target && prompt) {
        next=std::make_shared<const llmcpu::RecentRows>(observer.history.build(*prompt,last));
        if (next->observations>0) {
            static const bool trace=[] {
                if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr,"llmcpu recent target logits AVX2\n");
                return true;
            }();
            (void)trace;
        }
    }
    std::atomic_store(&current,next);
}

ggml_tensor * llmcpu_projection(ggml_context * ctx, ggml_tensor * head, ggml_tensor * input) {
    if ((recent_prefix()<0 && !std::getenv("LLMCPU_DRAFT_PROJECTION")) || !llmcpu_vnni() || !head->buffer ||
        input->type != GGML_TYPE_F32 || !ggml_is_contiguous(input) || !ggml_is_vector(input) ||
        !ggml_is_contiguous(head) || !ggml_is_matrix(head) || head->ne[0] != input->ne[0]) return nullptr;
    const char * buffer = ggml_backend_buffer_name(head->buffer);
    const bool packed = !std::strcmp(buffer, "CPU_REPACK");
    if ((packed && head->type != GGML_TYPE_Q4_0) ||
        (!packed && std::strcmp(buffer, "CPU_Mapped") && std::strcmp(buffer, "CPU"))) return nullptr;
    // CPU_REPACK only permits matmul consumers. A custom op can read a
    // permanent host weight directly, but must never hide a computed
    // input from the scheduler or request a copy of the packed bytes.
    if (head->op != GGML_OP_NONE || head->view_src || !head->data) return nullptr;
    if (recent_prefix()>=0) {
        if ((head->type!=GGML_TYPE_Q4_0 && head->type!=GGML_TYPE_Q6_K) ||
                head->ne[0]<256 || head->ne[0]>8192 || head->ne[0]%256 ||
                head->ne[1]<2048 || head->ne[1]>1048576 || head->ne[1]%8) return nullptr;
        auto * scores=ggml_custom_4d(ctx,GGML_TYPE_F32,head->ne[1],1,1,1,
                                     &input,1,recent_score,GGML_N_TASKS_MAX,head);
        if (!std::getenv("LLMCPU_PROJECTION_CHECK")) return scores;
        ggml_tensor * refs[]={scores,ggml_mul_mat(ctx,head,input)};
        return ggml_custom_4d(ctx,GGML_TYPE_F32,head->ne[1],1,1,1,refs,2,compare,1,nullptr);
    }
    auto & search = get_search();
    if (head->ne[0] != search.h.width || head->ne[1] != search.h.rows || uint32_t(head->type) != search.h.kind)
        throw std::runtime_error("MTP head and projection dimensions differ");
    auto * y = ggml_custom_4d(ctx, GGML_TYPE_F32, search.h.rank, 1, 1, 1,
                            &input, 1, project, GGML_N_TASKS_MAX, &search);
    ggml_tensor * inputs[] = {y, input};
    auto * scores = ggml_custom_4d(ctx, GGML_TYPE_F32, search.h.rows, 1, 1, 1,
                                  inputs, 2, score, GGML_N_TASKS_MAX, head);
    if (std::getenv("LLMCPU_PROJECTION_CHECK")) {
        ggml_tensor * refs[] = {scores, ggml_mul_mat(ctx, head, input)};
        return ggml_custom_4d(ctx, GGML_TYPE_F32, search.h.rows, 1, 1, 1,
                              refs, 2, compare, 1, nullptr);
    }
    return scores;
}
