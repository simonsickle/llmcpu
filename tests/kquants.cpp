// Exercise the exact internal ggml block layout used by the desktop build.
// Compare against the original x86 functions from the SAME build, not a
// dequantized approximation with different FP32 accumulation order.
#include "cpu.inc"
#include "screen_rows.hpp"
#include "repack.h"
#include "tiled/tiled-kernel.h"
#include "ggml-cpu.h"
#include "ops.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "suffix.hpp"
#include "consensus.hpp"
#include "splice.hpp"
#include "draft.hpp"
#include "recent.hpp"
#include "series.hpp"
#include "range_forecast.hpp"
#include "routes.hpp"
#include "tiles.hpp"
#include "rows.h"
#include "upper.hpp"
#include "palette.hpp"
#include "dense_layout.hpp"
#include "depth.hpp"
#include "delta.hpp"
#include "controller.hpp"
#include "gate.hpp"
#include "hyper.hpp"
#include "conv.hpp"
#include "rms.hpp"
#include "ggml-cpu-impl.h"
#ifdef LLMCPU_SGEMM
#include "llamafile/sgemm.h"
#endif
#include <algorithm>
#include <atomic>
#include <thread>
#include <chrono>
#include <cmath>
#include <limits>
#include <memory>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

extern "C" {
int llmcpu_unique_max(int, const float *);
int llmcpu_last_max(int, const float *);
unsigned llmcpu_touch(unsigned, const void *, size_t);
void llmcpu_sketch8(int, float *, const void *, const unsigned char *, int);
void llmcpu_screen8(int, float *, const void *, const void *, int);
void llmcpu_screen_mixed(int, float *, const void *, const void *, int);
float llmcpu_axis_dot(int, const void *, const float *);
void llmcpu_axis_add(int, float *, const void *, const float *);
void llmcpu_lattice2(int, float *, const void *, const void *, int);
void llmcpu_screen2(int, float *, const void *, const void *, int);
void llmcpu_screen3(int, float *, const void *, const void *, int);
void llmcpu_screen3_pair(int, float *, const void *, const void *, int, size_t);
void llmcpu_screen3_quad(int, float *, const void *, const void *, int, size_t);
int llmcpu_sign_dot(int, const uint8_t *, const int8_t *);
void llmcpu_pack(int, void *, const void *, size_t, int);
void llmcpu_pack_mxfp4(int, void *, const void *, size_t, int);
void llmcpu_q4k(int, float *, const void *, const void *, int);
void llmcpu_q6k_five(int, float *, const void *, const void *, int);
void llmcpu_q6k_eight(int, float *, const void *, const void *, int);
void llmcpu_q6k_quad(int, float *, const void *, const llmcpu_row *);
void llmcpu_q6k(int, float *, const void *, const void *);
void llmcpu_q5(int, float *, const void *, const void *);
void llmcpu_q8(int, float *, const void *, const void *);
void llmcpu_stream8(int, float *, const void *, const void *, int);
void llmcpu_pick8(int, float *, const void *, const void *, int, const int32_t *);
void llmcpu_stream5(int, float *, const void *, const void *, int);
void llmcpu_stream8_ahead(int, float *, const void *, const void *, int);
void llmcpu_stream5_ahead(int, float *, const void *, const void *, int);
uint32_t llmcpu_prepare32(int, void *, const void *, int);
uint32_t llmcpu_prepare32_mantissa(int, void *, const void *, int);
void llmcpu_prompt_w8(int, void *, const void *, size_t);
void llmcpu_prompt_ordered(int, float *, const void *, const void *);
void llmcpu_diagonal_w8(int, void *, const void *, size_t);
void llmcpu_diagonal_w5(int, void *, const void *, size_t);
void llmcpu_prompt_diagonal(int, float *, const void *, const void *);
void llmcpu_prompt_carry(int, float *, const void *, const void *, void *, size_t);
void llmcpu_q5x4_offset_pair(int, float *, const void *, const void *, int, const void *);
void llmcpu_q8x4_offset_pair(int, float *, const void *, const void *, int, const void *);
uint32_t llmcpu_prepare4_mantissa(int, void *, const llmcpu_row *, int);
void llmcpu_q5_four(int, float *, const void *, const void *, int);
void llmcpu_q8_four(int, float *, const void *, const void *, int);
uint32_t llmcpu_prepare8_mantissa(int, void *, const llmcpu_row *, int);
void llmcpu_q5_eight(int, float *, const void *, const void *);
void llmcpu_q8_eight(int, float *, const void *, const void *);
void llmcpu_q5x4_pair(int, float *, const void *, const void *, int, const void *);
void llmcpu_q8x4_pair(int, float *, const void *, const void *, int, const void *);
void stock_q40(int, float *, size_t, const void *, const void *, int, int);
void stock_q4k(int, float *, size_t, const void *, const void *, int, int);
void stock_q4k_batch(int, float *, size_t, const void *, const void *, int, int);
void stock_q5raw(int, float *, size_t, const void *, size_t, const void *, size_t, int);
void stock_q4raw(int, float *, size_t, const void *, size_t, const void *, size_t, int);
void stock_q6k(int, float *, size_t, const void *, size_t, const void *, size_t, int);
void stock_q5(int, float *, size_t, const void *, size_t, const void *, size_t, int);
void stock_q8(int, float *, size_t, const void *, size_t, const void *, size_t, int);
}

static std::mt19937 rng(42);
extern "C" void llmcpu_bound_split(int, double *, const float *, double *);

static void check_bound_split() {
    std::mt19937 r(24363);
    for (int k : {16,32,256,2048,2304,5120,8192}) {
        std::vector<float> basis(8*k);
        std::vector<double> z(k+2);
        for (auto & value : basis) value = float((int(r()%2001)-1000)/(1000.*std::sqrt(double(k))));
        // These rows are intentionally correlated, including a duplicate.
        std::copy_n(basis.data(),k,basis.data()+2*k);
        for (auto & v : z) v=double(int(r()%2001)-1000)/97;
        const auto original=z;
        double coeff[10] = {-781.,0,0,0,0,0,0,0,0,429.};
        llmcpu_bound_split(k,coeff+1,basis.data(),z.data()+1);
        if (z[0]!=original[0] || z.back()!=original.back() || coeff[0]!=-781. || coeff[9]!=429.)
            std::exit(2);
        auto expected = original;
        for (int j=0; j<8; ++j) {
            double dot=0;
            for (int i=0; i<k; ++i) dot += expected[i+1]*basis[j*k+i];
            if (!(std::abs(dot-coeff[j+1]) < 1e-10)) std::exit(2);
            for (int i=0; i<k; ++i) expected[i+1] -= coeff[j+1]*basis[j*k+i];
        }
        for (int i=1; i<=k; ++i)
            if (!(std::abs(expected[i]-z[i]) < 1e-11)) std::exit(2);
    }
    std::puts("AVX2 subspace coefficients and residuals match FP64 through 8192 inputs, including guards.");
}

static void check_mantissa() {
    block_q8_0 input{}, weights[8];
    alignas(32) unsigned char packed[288];
    struct alignas(32) X { int8_t x[32]; int32_t bias[8]; float d[8]; } x;
    static_assert(sizeof(X)==96 && offsetof(X,bias)==32 && offsetof(X,d)==64);
    input.d = 0x3c00; // binary16 one
    for (int a=-128; a<=127; ++a) {
        std::memset(input.qs,a,32);
        const bool fallback = llmcpu_prepare32_mantissa(1,&x,&input,128) != 0;
        if (fallback != (a == -128)) std::exit(2);
        if (fallback) continue;
        for (int j=0; j<8; ++j) {
            if (x.bias[j] != 0x4b400000-4*128*a || x.d[j] != 1) std::exit(2);
        }
        for (int w=-128; w<128; w+=8) {
            for (int i=0; i<8; ++i) {
                weights[i].d = input.d;
                std::memset(weights[i].qs, w+i, 32);
            }
            llmcpu_prompt_w8(1, packed, weights, sizeof(block_q8_0));
            float result[8];
            llmcpu_prompt_ordered(1, result, packed, &x);
            llmcpu_diagonal_w8(1, packed, weights, sizeof(block_q8_0));
            float diagonal[8];
            llmcpu_prompt_diagonal(1,diagonal,packed,&x);
            if (std::memcmp(diagonal,result,sizeof(result))) std::exit(2);
            for (int i=0; i<8; ++i) {
                float expected = float(32*a*(w+i));
                if (std::memcmp(result+i, &expected, sizeof(float))) std::exit(2);
            }
        }
    }
    std::puts("Mantissa offset dots match 65,280 signed byte pairs and reject the exceptional activation.");
}

// A Qwen4 MTP catch-up graph still fills the pool mask even when no
// attention kernel reads it. Fewer new tokens can need a larger mask
// because the number of earlier pools has increased. Keep the leaf and
// live token IDs disjoint across allocation reuse, before writing either.
static void check_growing_input() {
    auto * alloc=ggml_gallocr_new(ggml_backend_cpu_buffer_type());
    for (const auto [pools,tokens] : {std::pair{128,512},std::pair{256,331},
                                      std::pair{256,32},std::pair{512,320}}) {
        auto * ctx=ggml_init({2u<<20,nullptr,true});
        auto * graph=ggml_new_graph_custom(ctx,32,false);
        auto * mask=ggml_new_tensor_2d(ctx,GGML_TYPE_F16,pools,tokens);
        auto * ids=ggml_new_tensor_1d(ctx,GGML_TYPE_I32,tokens);
        ggml_set_input(mask);
        ggml_set_input(ids);
        ggml_build_forward_expand(graph,mask);
        ggml_build_forward_expand(graph,ids);
        auto * table=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,256,512);
        ggml_build_forward_expand(graph,ggml_get_rows(ctx,table,ids));
        if (!ggml_gallocr_alloc_graph(alloc,graph)) std::exit(2);
        const auto start=reinterpret_cast<uintptr_t>(mask->data);
        const auto other=reinterpret_cast<uintptr_t>(ids->data);
        if (!start || !other || ggml_gallocr_get_buffer_size(alloc,0)<ggml_nbytes(mask)+ggml_nbytes(ids) ||
            (start<other+ggml_nbytes(ids) && other<start+ggml_nbytes(mask))) {
            std::fprintf(stderr,"MTP pool mask overlaps token IDs at %d pools and %d tokens.\n",pools,tokens);
            std::exit(2);
        }
        ggml_free(ctx);
    }
    ggml_gallocr_free(alloc);
    std::puts("Growing MTP input leaves stay separate from live token IDs.");
}

static void check_draft_odds() {
    llmcpu::DraftOdds a,b;
    // Neither the rejected tail nor an abstention has an accuracy label.
    a.observe(7,2,200.,100.);
    b.observe(3,2,200.,100.);
    if (!(a.evidence>0 && a.evidence==b.evidence) || a.debt!=-1 || a.skip()) std::exit(2);
    const double vote=a.evidence;
    a.observe(0,0,150.,100.);
    if (a.evidence!=vote || a.debt!=-.25 || a.skip()) std::exit(2);
    for (int i=0;i<7;++i) {
        auto invalid=a;
        switch (i) {
            case 0: invalid.observe(8,0,180.,100.); break;
            case 1: invalid.observe(3,-1,180.,100.); break;
            case 2: invalid.observe(1,2,180.,100.); break;
            case 3: invalid.observe(3,0,INFINITY,100.); break;
            case 4: invalid.observe(3,0,180.,NAN); break;
            case 5: invalid.observe(3,0,180.,0.); break;
            case 6: invalid.observe(3,0,0.,100.); break;
        }
        if (invalid.evidence!=vote || invalid.debt!=a.debt || invalid.skip()) std::exit(2);
    }
    a={};
    for (int round=0;round<5;++round) {
        a.observe(7,0,200.,100.);
        const int expected=std::min(16<<round,128);
        if (a.pause!=expected || a.debt || a.evidence) std::exit(2);
        for (int j=0;j<expected;++j) if (!a.skip()) std::exit(2);
        if (a.skip()) std::exit(2);
    }
    a.observe(7,7,330.,100.);
    if (a.backoff || a.evidence!=3. || a.skip()) std::exit(2);
    a.observe(3,2,200.,100.);
    if (a.skip()) std::exit(2);
    // Sustained losses alone can pause even without observed failures.
    a={};
    a.observe(0,0,300.,100.);
    if (a.skip()) std::exit(2);
    a.observe(0,0,300.,100.);
    if (a.pause!=16) std::exit(2);
    llmcpu::DraftWindow w;
    w.adaptive=w.block=w.use_odds=true;
    if (!w.configure_budget(37) || w.skip()) std::exit(2);
    w.odds.observe(2,0,200.,100.);
    if (!w.skip() || w.previous!=llmcpu::DraftWindow::Step::direct) std::exit(2);
    w.reset();
    if (w.odds.pause || w.odds.backoff || w.skip() ||
        w.previous!=llmcpu::DraftWindow::Step::neural) std::exit(2);
}

static void check_draft_window() {
    check_growing_input();
    check_draft_odds();
    llmcpu::DraftWindow w;
    llama_token_data scores[] = {{9, 4000.f, 0}, {8, 4000.f, 0}, {1, -INFINITY, 0}};
    llama_token_data_array top{scores, 3, 0, true};
    if (llmcpu::top_mass(top) != .5f || w.done(top, 1, 0, 1)) std::exit(2);
    w.threshold = .4f;
    w.begin();
    if (w.done(top, 1, 0, 4) || !w.done(top, 2, 0, 4)) std::exit(2);
    w.begin();
    if (w.done(top, 1, 3, 4) || w.done(top, 2, 3, 4) || !w.done(top, 3, 3, 4)) std::exit(2);
    w.begin();
    if (!w.done(top, 1, 0, 1)) std::exit(2);
    scores[1].logit = -INFINITY;
    if (llmcpu::top_mass(top) != 1.f) std::exit(2);
    w.adaptive = true;
    if (!w.skip()) std::exit(2);
    w.cost.observe_direct(120.);
    if (!w.skip()) std::exit(2);
    w.cost.observe_direct(100.);
    if (w.skip() || w.cost.direct != 100.) std::exit(2);
    for (int i=0; i<3; ++i) w.cost.observe_draft(190., 0);
    for (int i=0; i<5; ++i) if (!w.skip()) std::exit(2);
    if (w.skip()) std::exit(2);
    for (int i=0; i<8; ++i) w.cost.observe_draft(220., 3);
    if (w.skip() || w.cost.backoff != 0) std::exit(2);
    w.reset();
    if (!w.skip() || w.cost.direct || w.cost.debt) std::exit(2);
    // A bad probe can trigger a pause. Only a fresh streak of three
    // direct high-margin steps may end it early, never a single spike.
    w.margin=true;
    w.cost.observe_direct(100.);
    w.cost.observe_direct(100.);
    w.cost.observe_draft(220.,0,true);
    if (w.cost.pause!=8 || !w.skip(3.f) || !w.skip(3.f) || !w.skip(-1.f) ||
        !w.skip(2.f) || !w.skip(2.f) || w.skip(2.f) || w.cost.streak || w.cost.pause) std::exit(2);
    for (int round=0; round<5; ++round) {
        w.cost.observe_draft(220.,0,true);
        const int expected=std::min(16<<round,64);
        if (w.cost.pause!=expected) std::exit(2);
        for (int j=0;j<expected;++j) if (!w.skip(.05f)) std::exit(2);
        if (w.skip(0.f)) std::exit(2);
    }
    w.cost.observe_draft(180.,4,true);
    if (w.cost.backoff || w.skip()) std::exit(2);
    w.reset();
    if (w.cost.samples || w.cost.streak || w.cost.debt || w.cost.pause || !w.skip(4.f)) std::exit(2);
    w.margin=false;
    using Budget=llmcpu::DraftBudget;
    // Enumerate MTP prefixes using a single paid drafting interval.
    // No proposal beyond the first disagreement may supply a label.
    {
        Budget b;
        std::mt19937 rng(41189);
        int no_guess=0, partial=0, all=0;
        for (auto model : {Budget::qwen4,Budget::qwen38}) for (int i=0; i<8192; ++i) {
            b.reset(model);
            b.begin();
            const int n=1+int(rng()%15), minimum=int(rng()%(n+1));
            const double paid=500.+rng()%170000;
            double prefix=1., gain=1., best_ratio=-1.;
            int best=-1;
            b.scale=.4+double(rng()%140)/100.;
            for (int j=0; j<=n; ++j) {
                if (j) {
                    const double p=double(rng()%10001)/10000.;
                    prefix*=.025+.95*p;
                    gain+=prefix;
                    b.stop(p,j,minimum,n,false,true);
                }
                const double ratio=gain/(paid+b.scale*b.verification(j));
                if (j>=minimum && ratio>best_ratio) {
                    best=j;
                    best_ratio=ratio;
                }
            }
            if (b.best_mtp(n,minimum,paid)!=best || b.best_mtp(n,minimum,-1)!=n ||
                b.best_mtp(n-1,0,paid)!=n-1 || b.best_mtp(n,n+1,paid)!=n ||
                b.best_mtp(n,minimum,NAN)!=n) std::exit(2);
            if (!best) ++no_guess;
            else if (best<n) ++partial;
            else ++all;
            const double original=b.draft;
            const int kept=int(rng()%(best+1));
            if (best) b.observe(best,kept,n*original,b.scale*b.verification(best),true);
            else b.observe_time(0,n,n*original,b.scale*b.verification(0));
            if (b.draft!=original || b.samples!=1) std::exit(2);
            for (int j=0; j<n; ++j)
                if (b.position[j].seen!=int(j<best && j<=kept)) std::exit(2);
        }
        if (!no_guess || !partial || !all) std::exit(2);
        std::printf("MTP prefixes match 16384 exhaustive searches: %d skipped, %d trimmed, %d complete.\n",
                    no_guess,partial,all);
        llmcpu::DraftWindow state;
        state.trim=true;
        if (!state.configure_budget(17)) std::exit(2);
        state.begin();
        if (state.skip()) std::exit(2);
        state.budget.stop(0.,1,0,7,false,true);
        if (state.trim_mtp(1,0)!=0 || !state.abstained) std::exit(2);
        state.reset();
        if (state.abstained || state.budget.used || state.trim_mtp(3,0)!=3) std::exit(2);
    }
    // Enumerate every offered prefix independently. Check the zero
    // action, censored feedback and a shorter remaining output limit.
    {
        Budget b;
        std::mt19937 rng(7109);
        int skip=0, shorten=0, full=0;
        for (int t=0; t<8192; ++t) {
            b.reset(Budget::inkling);
            b.begin();
            const int count=int(rng()%7)+1, minimum=int(rng()%(count+1));
            double product=1., sum=1.;
            int best=0;
            double ratio=minimum ? -1. : sum/b.cost(0);
            for (int j=1; j<=count; ++j) {
                const double p=double(rng()%10001)/10000.;
                product*=.025+.95*p;
                sum+=product;
                if (j>=minimum && sum/b.cost(j)>ratio) {
                    best=j;
                    ratio=sum/b.cost(j);
                }
                if (b.stop(p,j,minimum,count,true)!=(j==count)) std::exit(2);
            }
            if (b.best_prefix(count,minimum)!=best || b.best_prefix(count-1,0)!=count-1) std::exit(2);
            if (!best) ++skip;
            else if (best<count) ++shorten;
            else ++full;
            b.observe(best,best,16000.,b.verification(best));
            for (int j=0; j<7; ++j)
                if (b.position[j].seen!=int(j<best)) std::exit(2);
        }
        if (!skip || !shorten || !full) std::exit(2);
        std::printf("DSpark prefixes match 8192 exhaustive searches: %d skipped, %d trimmed, %d complete.\n",
                    skip,shorten,full);
    }
    for (auto model : {Budget::qwen4,Budget::qwen38,Budget::inkling}) {
        Budget b;
        b.reset(model);
        // One anchor is always committed. A failed first guess reveals
        // nothing about the rest. No feedback crosses request boundaries.
        if (!b.stop(.001,1,1,7) || b.progress<=1. || b.progress>=1.1) std::exit(2);
        b.begin();
        if (b.stop(.999,1,1,7)) std::exit(2);
        if (b.stop(.2,2,3,7) || !b.stop(.999,3,3,3)) std::exit(2);
        b.observe(3,1,8000.,150000.);
        if (b.position[0].hits!=1 || b.position[1].hits || b.position[1].seen!=1 ||
            b.position[2].seen || b.confidence[7].hits!=1 || b.confidence[7].seen!=1 ||
            b.confidence[1].hits || b.confidence[1].seen!=1 || b.samples!=1) std::exit(2);
        b.begin();
        b.observe(1,0,8000.,140000.);
        if (b.samples!=1 || b.used || b.progress!=1. || b.prefix!=1.) std::exit(2);
        const double old=b.cost(3);
        for (int i=1; i<=7; ++i) if (b.stop(1.,i,7,7)!=(i==7)) std::exit(2);
        b.observe(7,7,1.e20,1.e20);
        if (b.cost(3)>=2*old || b.cost(3)<=old || b.position[6].hits!=1) std::exit(2);
        b.reset(model);
        if (b.samples || b.position[0].seen || b.confidence[7].hits || b.scale!=1.) std::exit(2);
    }
    for (int code : {-1,0,10,18,28,38,99,101,107,116,216,308,315,415}) {
        llmcpu::DraftWindow invalid;
        if (invalid.configure_budget(code) || invalid.budget.model!=Budget::off) std::exit(2);
    }
    for (int which : {1,2}) for (int cap=1; cap<=15; ++cap) {
        llmcpu::DraftWindow long_run;
        if (!long_run.configure_budget((cap<=7 ? 10 : 100)*which+cap) ||
            long_run.max_guesses!=cap || long_run.budget.model!=which) std::exit(2);
        auto & b=long_run.budget;
        for (int j=1; j<=cap; ++j) {
            if (b.stop(1.,j,cap,cap)!=(j==cap) || !(b.cost(j)>b.cost(j-1))) std::exit(2);
        }
        b.observe(cap,cap-1,cap*6000.,b.verification(cap));
        if (b.position[cap-1].seen!=1 || b.position[cap-1].hits) std::exit(2);
        b.reset(b.model);
        // Strong local evidence can justify every length including 15.
        for (int i=0; i<128; ++i) {
            b.confidence[7].add(true);
            for (auto & pos:b.position) pos.add(true);
        }
        for (int j=1; j<=cap; ++j) {
            if (b.stop(1.,j,1,cap)!=(j==cap)) {
                std::fprintf(stderr,"Unexpected stop model %d, cap %d, j %d\n",which,cap,j);
                std::exit(2);
            }
        }
        b.begin();
        if (!b.stop(0.,1,1,cap)) std::exit(2);
    }
    w.adaptive=false;
    w.threshold=0;
    w.budget.reset(Budget::qwen4);
    w.max_guesses=2;
    w.begin();
    if (w.skip() || w.done(top,1,1,5) || !w.done(top,2,1,5)) std::exit(2);
    w.submit(2);
    w.accept(0);
    if (w.budget.position[0].seen!=1 || w.budget.position[1].seen) std::exit(2);
    w.reset();
    if (w.budget.used || w.budget.position[0].seen || w.budget.model!=Budget::qwen4) std::exit(2);
    std::puts("Draft cost and confidence respect request boundaries, minimums and limits.");
}
static void randomize(void * data, size_t n) {
    auto p = static_cast<unsigned char *>(data);
    while (n--) *p++ = static_cast<unsigned char>(rng());
}

static void compare(const char * name, int blocks, const std::vector<float> & ref,
                    const std::vector<float> & test) {
    for (size_t i = 0; i < ref.size(); ++i) {
        if (std::memcmp(&ref[i], &test[i], sizeof(float))) {
            std::fprintf(stderr, "%s, %d blocks, element %zu: stock %.9g, assembly %.9g\n",
                         name, blocks, i, ref[i], test[i]);
            std::exit(1);
        }
    }
}

template<typename F> static double time_it(F fn, int repeats) {
    double ms[7];
    for (double & sample : ms) {
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < repeats; ++i) fn();
        sample = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    }
    std::sort(ms, ms + 7);
    return ms[3];
}

// The prompt panel sizes are deliberately neither powers of two nor
// multiples of the assembly register tile after adding the padded stride.
static void check_panel(int width, int tokens, int rows, bool bench) {
    const int blocks = width / 256;
    const int stride = rows + 13;
    std::vector<block_q4_Kx8> w(blocks*(rows/8));
    std::vector<block_q8_Kx4> x(blocks*(tokens/4));
    for (auto & b : w) {
        randomize(&b, sizeof b);
        for (int j=0; j<8; ++j) {
            b.d[j] = 0x1800 + rng()%0x1400;
            b.dmin[j] = 0x1400 + rng()%0x1800;
        }
    }
    for (auto & b : x) {
        randomize(b.qs, sizeof b.qs);
        for (auto & d : b.d) d = (int(rng()%2000)-1000)/65536.f;
        for (auto & sum : b.bsums) sum = int16_t(int(rng()%4096)-2048);
    }
    std::vector<float> ref(stride*tokens+5, -142.f);
    auto out = ref;
    auto stock = [&] { stock_q4k_batch(width, ref.data()+2, stride, w.data(), x.data(), tokens, rows); };
    auto tuned = [&] { ggml_gemm_q4_K_8x8_q8_K(width, out.data()+2, stride, w.data(), x.data(), tokens, rows); };
    stock();
    tuned();
    compare("Q4_K prompt panel", blocks, ref, out);
    if (bench) {
        const int reps = 1 + 200000000/(width*tokens*rows);
        const auto t1 = time_it(stock, reps), t2 = time_it(tuned, reps);
        std::printf("K=%d Q4_K panel %dx%d %.3f -> %.3f ms (%.2fx)\n",
                    width, rows, tokens, t1/reps, t2/reps, t1/t2);
    }
}

#include "records.inc"
#include "panel_cost.inc"

static void exercise(int blocks, int tiles, int pattern, bool bench) {
    std::vector<block_q4_Kx8> q4(blocks * tiles);
    std::vector<block_q6_K> q6(blocks * tiles);
    std::vector<block_q8_K> a(blocks);
    for (auto & b : q4) {
        randomize(&b, sizeof b);
        for (int i = 0; i < 8; ++i) {
            b.d[i] = 0x1800 + (rng() % 0x1800);
            b.dmin[i] = 0x1400 + (rng() % 0x1800);
        }
        if (pattern) std::memset(b.qs, 255, sizeof b.qs);
    }
    for (auto & b : q6) {
        randomize(&b, sizeof b);
        b.d = 0x1400 + (rng() % 0x1800);
        if (pattern) {
            std::memset(b.ql, 255, sizeof b.ql);
            std::memset(b.qh, 255, sizeof b.qh);
            std::memset(b.scales, pattern == 1 ? 128 : 127, sizeof b.scales);
        }
    }
    for (auto & b : a) {
        randomize(b.qs, sizeof b.qs);
        b.d = ((int)(rng() % 2000) - 1000) / 65536.f;
        if (pattern) std::memset(b.qs, pattern == 1 ? 128 : 127, sizeof b.qs);
        for (int j = 0; j < 16; ++j) {
            int sum = 0;
            for (int k = 0; k < 16; ++k) sum += b.qs[j * 16 + k];
            b.bsums[j] = (int16_t)sum;
        }
    }

    std::vector<float> ref(tiles * 8 + 2, 1234.5f), test = ref;
    auto original4 = [&] { stock_q4k(256 * blocks, ref.data()+1, tiles*8, q4.data(), a.data(), 1, tiles*8); };
    auto fast4 = [&] { llmcpu_q4k(blocks, test.data()+1, q4.data(), a.data(), tiles); };
    original4();
    fast4();
    compare("Q4_K", blocks, ref, test);
    std::fill_n(test.data()+1, tiles*8, -211.f);
    ggml_gemv_q4_K_8x8_q8_K(blocks*256,test.data()+1,tiles*8,q4.data(),a.data(),1,tiles*8);
    compare("Q4_K dispatch", blocks, ref, test);
    check_records(blocks,tiles,q4,a,ref);

    auto b = a;
    std::reverse(b.begin(), b.end());
    for (auto & q : b) q.d *= -0.75f;
    std::vector<float> ref2(tiles*8+7, -321), test2 = ref2;
    stock_q4k(256*blocks, ref2.data()+3, tiles*8, q4.data(), b.data(), 1, tiles*8);
    auto paired = [&] {
        llmcpu_pair pair;
        pair.out[0] = test.data()+1;
        pair.out[1] = test2.data()+3;
        llmcpu_q4k_routed(blocks, &pair, q4.data(), a.data(), tiles, b.data());
    };
    std::fill(test.begin()+1, test.end()-1, -123.f);
    paired();
    compare("Q4_K routed A", blocks, ref, test);
    compare("Q4_K routed B", blocks, ref2, test2);
    auto c = a, d = b;
    for (auto & q : c) {
        for (int i=0; i<256; i+=16) std::reverse(q.qs+i, q.qs+i+16);
        q.d *= 1.125f;
    }
    for (auto & q : d) {
        std::reverse(q.qs, q.qs+256);
        std::reverse(q.bsums, q.bsums+16);
        q.d *= 0.375f;
    }
    std::vector<float> ref3(tiles*8+11, 91), test3 = ref3;
    std::vector<float> ref4(tiles*8+17, -45), test4 = ref4;
    stock_q4k(256*blocks, ref3.data()+4, tiles*8, q4.data(), c.data(), 1, tiles*8);
    stock_q4k(256*blocks, ref4.data()+7, tiles*8, q4.data(), d.data(), 1, tiles*8);
    std::vector<llmcpu_header> headers(blocks*tiles);
    llmcpu_q4k_headers(blocks*tiles, headers.data(), q4.data());
    // Exercise the selected entry as well as the 256-bit assembly below.
    // Null pointers for missing inputs catch an accidental fourth read.
    for (int n : {2,3,4}) for (bool prepared : {false,true}) {
        if (prepared && n != 4) continue;
        auto route = llmcpu_route_kernel(n,prepared,false);
        if (!route) {
            GGML_ASSERT(n == 2 && !llmcpu_avx512());
            continue;
        }
        const block_q8_K * inputs[] = {a.data(),b.data(),c.data(),d.data()};
        const std::vector<float> * refs[] = {&ref,&ref2,&ref3,&ref4};
        const int offsets[] = {1,3,4,7};
        std::vector<float> out[4];
        llmcpu_four group{};
        for (int j=0; j<n; ++j) {
            out[j] = *refs[j];
            group.input[j] = inputs[j];
            group.out[j] = out[j].data()+offsets[j];
            std::fill_n(group.out[j], 8*tiles, -200.f);
        }
        for (int t=0; t<tiles; ++t) {
            group.first = headers.data()+t*blocks;
            group.end = group.first+blocks;
            route(blocks,&group,q4.data()+t*blocks);
            for (int j=0; j<n; ++j) group.out[j]+=8;
        }
        for (int j=0; j<n; ++j) compare("Q4_K route dispatch",blocks,*refs[j],out[j]);
    }
    auto triple = [&] {
        llmcpu_four group;
        group.input[0]=a.data(); group.input[1]=b.data();
        group.input[2]=c.data(); group.input[3]=nullptr;
        group.out[0]=test.data()+1; group.out[1]=test2.data()+3;
        group.out[2]=test3.data()+4; group.out[3]=nullptr;
        for (int i=0; i<tiles; ++i) {
            llmcpu_q4k_route3(blocks, &group, q4.data()+i*blocks);
            for (int j=0; j<3; ++j) group.out[j] += 8;
        }
    };
    std::fill_n(test.data()+1, tiles*8, 22.f);
    std::fill_n(test2.data()+3, tiles*8, 54.f);
    triple();
    compare("Q4_K routed triple A", blocks, ref, test);
    compare("Q4_K routed triple B", blocks, ref2, test2);
    compare("Q4_K routed triple C", blocks, ref3, test3);
    auto grouped4 = [&](bool prepared, bool fold=false) {
        llmcpu_four group;
        group.input[0]=a.data(); group.input[1]=b.data();
        group.input[2]=c.data(); group.input[3]=d.data();
        group.out[0]=test.data()+1; group.out[1]=test2.data()+3;
        group.out[2]=test3.data()+4; group.out[3]=test4.data()+7;
        for (int i=0; i<tiles; ++i) {
            if (prepared) {
                group.first = headers.data()+i*blocks;
                group.end = group.first+blocks;
                (fold ? llmcpu_q4k_min4_prepared : llmcpu_q4k_route4_prepared)(blocks, &group, q4.data()+i*blocks);
            } else {
                (fold ? llmcpu_q4k_min4 : llmcpu_q4k_route4)(blocks, &group, q4.data()+i*blocks);
            }
            for (auto & ptr : group.out) ptr += 8;
        }
    };
    std::fill(test.begin()+1, test.end()-1, -123.f);
    std::fill_n(test2.data()+3, tiles*8, 78.f);
    auto route4 = [&] { grouped4(false); };
    route4();
    compare("Q4_K routed quad A", blocks, ref, test);
    compare("Q4_K routed quad B", blocks, ref2, test2);
    compare("Q4_K routed quad C", blocks, ref3, test3);
    compare("Q4_K routed quad D", blocks, ref4, test4);
    std::fill_n(test.data()+1, tiles*8, 77.f);
    std::fill_n(test2.data()+3, tiles*8, 78.f);
    std::fill_n(test3.data()+4, tiles*8, 79.f);
    std::fill_n(test4.data()+7, tiles*8, 80.f);
    grouped4(true);
    compare("Q4_K expanded A", blocks, ref, test);
    compare("Q4_K expanded B", blocks, ref2, test2);
    compare("Q4_K expanded C", blocks, ref3, test3);
    compare("Q4_K expanded D", blocks, ref4, test4);
    for (bool prepared : {false, true}) {
        std::fill_n(test.data()+1, tiles*8, 77.f);
        std::fill_n(test2.data()+3, tiles*8, 78.f);
        std::fill_n(test3.data()+4, tiles*8, 79.f);
        std::fill_n(test4.data()+7, tiles*8, 80.f);
        grouped4(prepared, true);
        compare("Q4_K folded A", blocks, ref, test);
        compare("Q4_K folded B", blocks, ref2, test2);
        compare("Q4_K folded C", blocks, ref3, test3);
        compare("Q4_K folded D", blocks, ref4, test4);
    }
    if (bench) {
        auto twice = [&] {
            fast4();
            llmcpu_q4k(blocks, test2.data()+3, q4.data(), b.data(), tiles);
        };
        const int reps = 50000/(blocks*tiles);
        const double t1 = time_it(twice, reps), t2 = time_it(paired, reps);
        std::printf("K=%d two GEMVs -> routed pair %.3f -> %.3f ms (%.2fx)\n", blocks*256, t1, t2, t1/t2);
        auto three = [&] {
            paired();
            llmcpu_q4k(blocks, test3.data()+4, q4.data(), c.data(), tiles);
        };
        const double t3old = time_it(three, reps), t3 = time_it(triple, reps);
        std::printf("K=%d routed pair plus one -> triple %.3f -> %.3f ms (%.2fx)\n",
                    blocks*256, t3old, t3, t3old/t3);
        const double t4 = time_it(route4, reps);
        const double tf = time_it([&] { grouped4(false, true); }, reps);
        const double tp = time_it([&] { grouped4(true); }, reps);
        const double tfp = time_it([&] { grouped4(true, true); }, reps);
        std::printf("K=%d folded min %.3f -> %.3f ms (%.2fx), prepared %.3f -> %.3f ms (%.2fx)\n",
                    blocks*256, t4, tf, t4/tf, tp, tfp, tp/tfp);
        auto eight_groups = [&] {
            llmcpu_q4k_headers(blocks*tiles, headers.data(), q4.data());
            for (int i=0; i<8; ++i) grouped4(true);
        };
        const double te = time_it(eight_groups, reps/8+1)*reps/(8*(reps/8+1));
        std::printf("K=%d shared headers %.3f -> %.3f ms (%.2fx)\n", blocks*256, t4, te, t4/te);
        std::printf("K=%d two routed pairs -> quad %.3f -> %.3f ms (%.2fx)\n",
                    blocks*256, t2*2, t4, t2*2/t4);
    }

    auto original6 = [&] {
        for (int j = 0; j < tiles; ++j)
            stock_q6k(blocks * 256, ref.data()+1+j, 0, q6.data()+blocks*j, 0, a.data(), 0, 1);
    };
    auto fast6 = [&] {
        for (int j = 0; j < tiles; ++j)
            llmcpu_q6k(blocks, test.data()+1+j, q6.data()+blocks*j, a.data());
    };
    original6();
    fast6();
    compare("Q6_K", blocks, ref, test);
    std::fill_n(test.data()+1, tiles, -232.f);
    for (int j = 0; j < tiles; ++j)
        ggml_get_type_traits_cpu(GGML_TYPE_Q6_K)->vec_dot(
            blocks*256, test.data()+1+j, 0, q6.data()+blocks*j, 0, a.data(), 0, 1);
    compare("Q6_K dispatch", blocks, ref, test);
    for (int j = 0; j < tiles; ++j)
        stock_q6k(blocks*256, ref2.data()+3+j, 0, q6.data()+blocks*j, 0, b.data(), 0, 1);
    std::fill(test.begin()+1, test.begin()+1+tiles, -1.f);
    std::fill(test2.begin()+3, test2.begin()+3+tiles, -1.f);
    const llmcpu_row inputs[] = {
        {reinterpret_cast<const char *>(a.data()), test.data()+1},
        {reinterpret_cast<const char *>(b.data()), test2.data()+3},
    };
    auto paired6 = [&] {
        llmcpu_pairs(GGML_TYPE_Q6_K, blocks*256, reinterpret_cast<const char *>(q6.data()),
                     sizeof(block_q6_K)*blocks, tiles, inputs, 2);
    };
    paired6();
    compare("Q6_K pair A", blocks, ref, test);
    compare("Q6_K pair B", blocks, ref2, test2);
    for (int j = 0; j < tiles; ++j) {
        stock_q6k(blocks*256, ref3.data()+4+j, 0, q6.data()+blocks*j, 0, c.data(), 0, 1);
        stock_q6k(blocks*256, ref4.data()+7+j, 0, q6.data()+blocks*j, 0, d.data(), 0, 1);
    }
    const llmcpu_row four6[] = {
        inputs[0], inputs[1], {reinterpret_cast<const char *>(c.data()), test3.data()+4},
        {reinterpret_cast<const char *>(d.data()), test4.data()+7}
    };
    auto grouped6 = [&] {
        for (int j=0; j<tiles; ++j) {
            float values[4];
            llmcpu_q6k_quad(blocks, values, q6.data()+blocks*j, four6);
            for (int i=0; i<4; ++i) four6[i].output[j] = values[i];
        }
    };
    grouped6();
    compare("Q6_K quad A", blocks, ref, test);
    compare("Q6_K quad B", blocks, ref2, test2);
    compare("Q6_K quad C", blocks, ref3, test3);
    compare("Q6_K quad D", blocks, ref4, test4);
    const int step6 = blocks + 1; // a padded, deliberately non-tight stride
    std::vector<block_q8_K> inputs6(8*step6);
    std::vector<float> baseline6(8*tiles+2, 123.f), output6 = baseline6;
    llmcpu_row eight6[8];
    for (int n=0; n<8; ++n) {
        const auto & v = n%4 == 0 ? a : n%4 == 1 ? b : n%4 == 2 ? c : d;
        auto row = inputs6.data()+n*step6;
        std::copy_n(v.data(), blocks, row);
        for (int i=0; i<blocks; ++i) row[i].d *= (n+1)*0.125f;
        eight6[n] = {reinterpret_cast<const char *>(row), output6.data()+1+n*tiles};
        for (int j=0; j<tiles; ++j)
            stock_q6k(blocks*256, baseline6.data()+1+n*tiles+j, 0, q6.data()+blocks*j, 0, row, 0, 1);
    }
    auto five = [&] {
        float values[7]={-3.f,0.f,0.f,0.f,0.f,0.f,3.f};
        for (int j=0; j<tiles; ++j) {
            llmcpu_q6k_five(blocks, values+1, q6.data()+blocks*j, inputs6.data(), step6*sizeof(block_q8_K));
            if (values[0]!=-3.f || values[6]!=3.f) std::exit(2);
            for (int n=0; n<5; ++n) eight6[n].output[j] = values[n+1];
        }
    };
    five();
    auto expected5=baseline6;
    std::fill(expected5.begin()+1+5*tiles,expected5.end(),123.f);
    compare("Q6_K five", blocks, expected5, output6);
    auto eight = [&] {
        alignas(32) float scratch[64];
        for (int j=0; j<tiles; ++j) {
            llmcpu_q6k_eight(blocks, scratch, q6.data()+blocks*j, inputs6.data(), step6*sizeof(block_q8_K));
            for (int n=0; n<8; ++n) eight6[n].output[j] = scratch[n];
        }
    };
    eight();
    compare("Q6_K eight", blocks, baseline6, output6);
    if (bench) {
        auto twice = [&] {
            fast6();
            for (int j = 0; j < tiles; ++j)
                llmcpu_q6k(blocks, test2.data()+3+j, q6.data()+blocks*j, b.data());
        };
        const int reps = 150000/(blocks*tiles);
        const double t1 = time_it(twice, reps), t2 = time_it(paired6, reps);
        std::printf("K=%d Q6_K two GEMVs -> pair %.3f -> %.3f ms (%.2fx)\n", blocks*256, t1, t2, t1/t2);
        const double t4 = time_it(grouped6, reps);
        std::printf("K=%d Q6_K two pairs -> quad %.3f -> %.3f ms (%.2fx)\n", blocks*256, t2*2, t4, t2*2/t4);
        auto four_one = [&] {
            for (int j=0; j<tiles; ++j) {
                float values[4];
                llmcpu_q6k_quad(blocks,values,q6.data()+blocks*j,eight6);
                for (int n=0; n<4; ++n) eight6[n].output[j]=values[n];
                llmcpu_q6k(blocks,eight6[4].output+j,q6.data()+blocks*j,eight6[4].input);
            }
        };
        const double t41=time_it(four_one,reps/2+1), t5=time_it(five,reps/2+1);
        std::printf("K=%d Q6_K quad+single -> five %.3f -> %.3f ms (%.2fx)\n", blocks*256,t41,t5,t41/t5);
        auto two_quads = [&] {
            for (int n : {0, 4}) {
                for (int j=0; j<tiles; ++j) {
                    float values[4];
                    llmcpu_q6k_quad(blocks, values, q6.data()+blocks*j, eight6+n);
                    for (int i=0; i<4; ++i) eight6[n+i].output[j] = values[i];
                }
            }
        };
        const double pair4 = time_it(two_quads, reps/2+1), t8 = time_it(eight, reps/2+1);
        std::printf("K=%d Q6_K two quads -> eight %.3f -> %.3f ms (%.2fx)\n", blocks*256, pair4, t8, pair4/t8);
    }

    for (int rows : {4, 8, 16, 20}) {
        std::vector<block_q8_Kx4> input(blocks * rows / 4);
        for (auto & b : input) {
            randomize(b.qs, sizeof b.qs);
            if (pattern) std::memset(b.qs, pattern == 1 ? 128 : 127, sizeof b.qs);
            for (float & d : b.d) d = ((int)(rng() % 2000) - 1000) / 65536.f;
            for (auto & sum : b.bsums) sum = int16_t(int(rng() % 4096) - 2048);
        }
        const int stride = tiles * 8 + 7;
        std::vector<float> baseline(stride * rows + 2, 1234.5f), output = baseline;
        auto before = [&] { stock_q4k_batch(256*blocks, baseline.data()+1, stride, q4.data(),
                                             input.data(), rows, tiles*8); };
        auto after = [&] { ggml_gemm_q4_K_8x8_q8_K(256*blocks, output.data()+1, stride, q4.data(),
                                                    input.data(), rows, tiles*8); };
        before();
        after();
        compare("Q4_K batch", blocks, baseline, output);
        if (bench && (rows == 4 || rows == 16)) {
            const int repeats = 50000 / (blocks * tiles * rows);
            const double t1 = time_it(before, repeats), t2 = time_it(after, repeats);
            std::printf("K=%d Q4_K x%d %.3f -> %.3f ms (%.2fx)\n", blocks*256, rows, t1, t2, t1/t2);
        }
    }

    if (bench) {
        const int iters = 50000 / (blocks * tiles);
        const double a4 = time_it(original4, iters);
        const double b4 = time_it(fast4, iters);
        const double a6 = time_it(original6, iters * 6);
        const double b6 = time_it(fast6, iters * 6);
        std::printf("K=%d Q4_K %.3f -> %.3f ms (%.2fx), Q6_K %.3f -> %.3f ms (%.2fx)\n",
                    blocks*256, a4, b4, a4/b4, a6, b6, a6/b6);
    }
}

static int weight_code(const block_q8_0 &, int);
static int weight_code(const block_q5_0 &, int);

// These bare assembly primitives implement the PSIGNB convention of
// b13171 SGEMM. Native vector dots can instead use signed products.
// Keep testing -128 on both the primitives and the public dispatcher.
template<class T>
static float wrapping_dot32(int blocks,const T * w,const block_q8_0 * x) {
    float sums[8]{};
    for (int b=0; b<blocks; ++b) {
        const float scale=ggml_fp16_to_fp32(w[b].d)*ggml_fp16_to_fp32(x[b].d);
        for (int i=0; i<8; ++i) {
            int dot=0;
            for (int j=4*i; j<4*i+4; ++j) {
                const int code=weight_code(w[b],j);
                const int q=x[b].qs[j];
                dot+=code*(code<0 && q==-128 ? 128 : q);
            }
            sums[i]=std::fma(scale,float(dot),sums[i]);
        }
    }
    for (int n=4; n; n/=2) for (int i=0; i<n; ++i) sums[i]+=sums[i+n];
    return sums[0];
}

template<class T> static void check32(const char * name, int blocks, int pattern, bool bench,
                                      decltype(stock_q5) * stock, decltype(llmcpu_q5) * fast) {
    std::vector<T> w(blocks);
    std::vector<block_q8_0> a(blocks);
    for (int i = 0; i < blocks; ++i) {
        randomize(&w[i], sizeof(T));
        randomize(&a[i], sizeof(a[i]));
        if (pattern) {
            std::memset(w[i].qs, pattern == 1 ? 128 : 127, sizeof(w[i].qs));
            std::memset(a[i].qs, pattern == 1 ? 128 : 127, sizeof(a[i].qs));
        }
        w[i].d = (rng() & 0x8000) | (0x1800 + (rng() % 0x1800));
        a[i].d = (rng() & 0x8000) | (0x1800 + (rng() % 0x1800));
    }
    std::vector<float> ref(3, 1234.5f), test = ref;
    auto old = [&] { stock(blocks * 32, ref.data()+1, 0, w.data(), 0, a.data(), 0, 1); };
    auto run = [&] { fast(blocks, test.data()+1, w.data(), a.data()); };
    old();
    if (llmcpu_signed_q8_exception(blocks,a.data(),0,1))
        ref[1]=wrapping_dot32(blocks,w.data(),a.data());
    run();
    compare(name, blocks, ref, test);
    const bool five = sizeof(T) == sizeof(block_q5_0);
    auto pair = five ? llmcpu_q5x4_pair : llmcpu_q8x4_pair;
    const int stride = int((blocks+1)*sizeof(T));
    std::vector<T> matrix(4*(blocks+1));
    for (int i=0; i<4; ++i) {
        std::copy(w.begin(), w.end(), matrix.begin()+i*(blocks+1));
        for (int k=0; k<blocks; ++k) {
            auto & value = matrix[i*(blocks+1)+k];
            value.d += i;
            if (!pattern) randomize(value.qs, sizeof value.qs);
        }
    }
    auto b = a;
    std::reverse(b.begin(), b.end());
    for (auto & value : b) value.d ^= 0x8000;
    std::vector<float> ref4(10, -83.f), tile(10, -83.f);
    auto serial = [&](int n) {
        for (int j=0; j<n; ++j)
            for (int i=0; i<4; ++i)
                stock(blocks*32, ref4.data()+1+4*j+i, 0, matrix.data()+i*(blocks+1),
                      0, j ? b.data() : a.data(), 0, 1);
    };
    auto two = [&] { pair(blocks, tile.data()+1, matrix.data(), a.data(), stride, b.data()); };
    serial(2);
    if (llmcpu_signed_q8_exception(blocks,a.data(),0,1))
        for (int j=0; j<2; ++j) for (int i=0; i<4; ++i)
            ref4[1+4*j+i]=wrapping_dot32(blocks,matrix.data()+i*(blocks+1),j ? b.data() : a.data());
    two();
    compare("4x2", blocks, ref4, tile);
    if (bench) {
        const auto t1 = time_it(old, 1000000 / blocks);
        const auto t2 = time_it(run, 1000000 / blocks);
        std::printf("K=%d %s %.3f -> %.3f ms (%.2fx)\n", blocks*32, name, t1, t2, t1/t2);
        const int reps = 125000 / blocks;
        const auto base2 = time_it([&]{serial(2);}, reps), fast2 = time_it(two, reps);
        std::printf("K=%d %s direct 4x2 %.2fx vs stock\n", blocks*32, name, base2/fast2);
    }
}

// Exercise production dispatch including activation preparation, per-row
// scales, the odd tail, padded inputs, and the exceptional -128 fallback.
template<class T> static void check_rows(int blocks, int rows, int count, bool bench) {
    const bool five = sizeof(T) == sizeof(block_q5_0);
    const auto type = five ? GGML_TYPE_Q5_0 : GGML_TYPE_Q8_0;
    const auto stock = five ? stock_q5 : stock_q8;
    const int pitch = blocks+1;
    std::vector<T> w(rows*pitch);
    std::vector<block_q8_0> x(count*pitch);
    randomize(w.data(), w.size()*sizeof(T));
    randomize(x.data(), x.size()*sizeof(block_q8_0));
    for (auto & b : w) b.d = (rng() & 0x8000) | (0x1000 + rng()%0x2400);
    for (auto & b : x) {
        b.d = (rng() & 0x8000) | (0x1000 + rng()%0x2400);
        for (auto & v : b.qs) if (v == -128) v = -127;
    }
    const size_t stride = pitch*sizeof(T);
    const int output = rows+5;
    std::vector<float> ref(output*count+2, -51.f), test = ref;
    std::vector<llmcpu_row> vectors(count);
    for (int j=0; j<count; ++j) {
        vectors[j].input = reinterpret_cast<const char *>(x.data() + j*pitch);
        vectors[j].output = test.data() + 1 + j*output;
    }
    auto serial = [&] {
        for (int j=0; j<count; ++j) for (int i=0; i<rows; ++i)
            stock(blocks*32, ref.data()+1+j*output+i, 0, w.data()+i*pitch, 0, x.data()+j*pitch, 0, 1);
    };
    auto run = [&] {
        llmcpu_pairs(type, blocks*32, reinterpret_cast<const char *>(w.data()), stride,
                     rows, vectors.data(), count);
    };
    serial();
    run();
    compare("offset rows", blocks, ref, test);
    if (!five && count>=2 && count<=8 && blocks<=256) {
        constexpr int guard=32;
        constexpr int pitches[]={0,0,160,256,288,384,448,576,576};
        alignas(32) static unsigned char temp[576*256+2*guard];
        const int bytes=pitches[count]*blocks;
        std::memset(temp,0xa5,bytes+2*guard);
        auto * packed=temp+guard;
        const auto & kernel=llmcpu_transpose_kernels[count];
        GGML_ASSERT(!llmcpu_prepare_q8_transpose(blocks,packed,vectors.data(),count));
        // Remove the padded pitch only on the weight side. Inputs and
        // destinations keep their nonadjacent rows and canary regions.
        std::vector<T> contiguous(rows*blocks);
        for (int r=0; r<rows; ++r)
            std::copy_n(w.data()+r*pitch,blocks,contiguous.data()+r*blocks);
        const int step=34*blocks;
        const int front=std::max(0,rows-(1600+step-1)/step);
        for (const int split : {0,front}) {
            std::fill(test.begin(),test.end(),-51.f);
            float * ends[8]={};
            if (split) {
                for (int i=0; i<count; ++i) ends[i]=vectors[i].output+split;
                kernel.ahead(blocks,ends,contiguous.data(),packed,split);
            }
            for (int i=0; i<count; ++i) ends[i]=vectors[i].output+rows;
            kernel.plain(blocks,ends,contiguous.data()+split*blocks,packed,rows-split);
            compare("transposed Q8 lanes",blocks,ref,test);
        }
        if (count>=3) {
            std::fill(test.begin(),test.end(),-51.f);
            const bool done=llmcpu_q8_slices(blocks,reinterpret_cast<const char *>(contiguous.data()),
                                             rows,vectors.data(),count,packed);
            if (done) compare("carried Q8 activation slices",blocks,ref,test);
            else GGML_ASSERT(blocks<=108);
            // The general llmcpu_pairs contract needs a multiple of
            // four rows. The slice loop itself can also end on a single
            // row after its 32-row strip. Guard the unused outputs.
            if (done && rows==36) {
                auto last=ref;
                for (int j=0; j<count; ++j)
                    std::fill_n(last.data()+1+j*output+33,3,-51.f);
                std::fill(test.begin(),test.end(),-51.f);
                GGML_ASSERT(llmcpu_q8_slices(blocks,reinterpret_cast<const char *>(contiguous.data()),
                                             33,vectors.data(),count,packed));
                compare("one-row Q8 slice tail",blocks,last,test);
            }
        }
        if (count==4 && rows%2==0) {
            for (int twin:{1,2}) {
                if (twin==2) GGML_ASSERT(!llmcpu_prepare_q8_integer4(blocks,packed,vectors.data()));
                std::fill(test.begin(),test.end(),-51.f);
                llmcpu_q8_prepared(blocks,reinterpret_cast<const char *>(contiguous.data()),step,rows,
                                   vectors.data(),count,packed,twin);
                compare("two rows, four Q8 activations",blocks,ref,test);
            }
        }
        std::fill(test.begin(),test.end(),-51.f);
        llmcpu_pairs(type,blocks*32,reinterpret_cast<const char *>(contiguous.data()),step,
                     rows,vectors.data(),count);
        compare("contiguous verification dispatch",blocks,ref,test);
        for (int t=0; t<count; ++t) for (int lane=0; lane<32; ++lane) {
            auto & q=x[t*pitch+blocks-1].qs[lane];
            const auto old=q;
            q=-128;
            GGML_ASSERT(llmcpu_prepare_q8_transpose(blocks,packed,vectors.data(),count));
            if (count==4) GGML_ASSERT(llmcpu_prepare_q8_integer4(blocks,packed,vectors.data()));
            if (lane==31) {
                // Rejecting a late panel may not leave an early panel
                // partially committed. Compare the entire fallback.
                serial();
                std::fill(test.begin(),test.end(),-51.f);
                llmcpu_pairs(type,blocks*32,reinterpret_cast<const char *>(contiguous.data()),step,
                             rows,vectors.data(),count);
                compare("transposed exceptional activation",blocks,ref,test);
            }
            q=old;
        }
        serial();
        for (int i=0; i<guard; ++i) GGML_ASSERT(temp[i]==0xa5 && packed[bytes+i]==0xa5);
    }
    if (!five && (count==2 || count==4) && blocks<=256) {
        alignas(32) static unsigned char temp[4*256*80+64];
        const int bytes=80*count*blocks;
        const auto prepare=count==2 ? llmcpu_prepare_q8_dual2 : llmcpu_prepare_q8_dual4;
        const auto kernel=count==2 ? llmcpu_q8_dual2 : llmcpu_q8_dual4;
        std::memset(temp,0xa5,bytes+64);
        auto packed=temp+32;
        GGML_ASSERT(!prepare(blocks,packed,vectors.data()));
        std::fill(test.begin(),test.end(),-51.f);
        for (int i=0; i<rows; i+=8/count) {
            float out[10] = {123.f};
            out[9] = -123.f;
            kernel(blocks,out+1,w.data()+i*pitch,packed,int(stride));
            GGML_ASSERT(out[0] == 123.f && out[9] == -123.f);
            for (int t=0; t<count; ++t) for (int r=0; r<8/count; ++r)
                vectors[t].output[i+r] = out[1+(count==2 ? 4*t+r : 4*r+t)];
        }
        compare("two-token Q8 lanes",blocks,ref,test);
        for (int t=0; t<count; ++t) for (int lane : {0,15,16,31}) {
            auto & v=x[t*pitch+blocks-1].qs[lane];
            const auto saved=v;
            v=-128;
            GGML_ASSERT(prepare(blocks,packed,vectors.data()));
            v=saved;
        }
        for (int i=0;i<32;++i)
            GGML_ASSERT(temp[i]==0xa5 && temp[32+bytes+i]==0xa5);
    }
    if (count==1 && blocks%4==0 && blocks<=256) {
        alignas(32) unsigned char input[256*96];
        std::vector<T> contiguous(blocks*rows);
        for (int i=0;i<rows;++i)
            std::copy_n(w.data()+i*pitch,blocks,contiguous.data()+i*blocks);
        if (llmcpu_prepare32_mantissa(blocks,input,x.data(),five ? 16 : 128)) std::exit(2);
        std::fill_n(test.data()+1,rows,0.f);
        (five ? llmcpu_stream5 : llmcpu_stream8)(blocks,test.data()+1,contiguous.data(),input,rows);
        compare("sequential rows",blocks,ref,test);
        if (!five) {
            for (int step : {1,2,7,rows}) {
                auto expected=ref;
                std::vector<int32_t> ids;
                for (int i=0;i<rows;++i) {
                    if ((rows-1-i)%step==0) ids.push_back(i);
                    else expected[1+i]=-INFINITY;
                }
                std::fill_n(test.data()+1,rows,-INFINITY);
                llmcpu_pick8(blocks,test.data()+1,contiguous.data(),input,int(ids.size()),ids.data());
                compare("sparse with prefetch",blocks,expected,test);
            }
            std::copy(ref.begin(),ref.end(),test.begin());
        }
        const size_t bytes=blocks*sizeof(T);
        const int look=rows-int((1664+bytes-1)/bytes);
        if (look>0) {
            std::fill_n(test.data()+1,rows,0.f);
            (five ? llmcpu_stream5_ahead : llmcpu_stream8_ahead)(
                blocks,test.data()+1,contiguous.data(),input,look);
            (five ? llmcpu_stream5 : llmcpu_stream8)(
                blocks,test.data()+1+look,contiguous.data()+blocks*look,input,rows-look);
            compare("sequential with prefetch",blocks,ref,test);
        }
        // Force the exceptional signed input through the public dispatcher.
        auto odd=x;
        odd[0].qs[0]=-128;
        vectors[0].input=reinterpret_cast<const char *>(odd.data());
        for (int i=0;i<rows;++i)
            stock(blocks*32,ref.data()+1+i,0,contiguous.data()+i*blocks,0,odd.data(),0,1);
        llmcpu_pairs(type,blocks*32,reinterpret_cast<const char *>(contiguous.data()),
                     blocks*sizeof(T),rows,vectors.data(),1);
        compare("sequential fallback",blocks,ref,test);
        vectors[0].input=reinterpret_cast<const char *>(x.data());
        serial();
        run();
    }
    auto prepared_pairs = [&] {
        alignas(32) static unsigned char temp[2][256*96];
        const auto kernel = five ? llmcpu_q5x4_offset_pair : llmcpu_q8x4_offset_pair;
        for (int start=0; start<count; start+=2) {
            for (int j=0; j<2; ++j) {
                if (llmcpu_prepare32(blocks, temp[j], vectors[start+j].input, five ? 16 : 128)) std::exit(2);
            }
            for (int i=0; i<rows; i+=4) {
                float out[8];
                kernel(blocks, out, w.data()+i*pitch, temp[0], int(stride), temp[1]);
                std::memcpy(vectors[start].output+i, out, 16);
                std::memcpy(vectors[start+1].output+i, out+4, 16);
            }
        }
    };
    if (count >= 4 && count%4 == 0 && blocks <= 256) {
        prepared_pairs();
        compare("prepared pairs", blocks, ref, test);
        alignas(32) static unsigned char temp[4*256*96];
        const auto kernel = five ? llmcpu_q5_four : llmcpu_q8_four;
        auto batch = [&] {
            for (int start=0; start<count; start+=4) {
                if (llmcpu_prepare4_mantissa(blocks, temp, vectors.data()+start, five ? 16 : 128)) std::exit(2);
                for (int i=0; i<rows; i+=2) {
                    float values[8];
                    kernel(blocks, values, w.data()+i*pitch, temp, int(stride));
                    for (int j=0; j<4; ++j) {
                        vectors[j+start].output[i]   = values[j];
                        vectors[j+start].output[i+1] = values[j+4];
                    }
                }
            }
        };
        std::fill(test.begin(), test.end(), -51.f);
        batch();
        compare("four rows", blocks, ref, test);
        if (bench) {
            const int reps = 1000000/(blocks*rows*count)+1;
            const auto before = time_it(prepared_pairs, reps), after = time_it(batch, reps);
            std::printf("K=%d %s pairs -> four %.3f -> %.3f ms (%.2fx)\n",
                        blocks*32, ggml_type_name(type), before, after, before/after);
        }
    }
    if (count == 8 && blocks <= 256) {
        alignas(32) static unsigned char temp[8*256*96];
        const auto kernel = five ? llmcpu_q5_eight : llmcpu_q8_eight;
        auto batch = [&] {
            if (llmcpu_prepare8_mantissa(blocks, temp, vectors.data(), five ? 16 : 128)) std::exit(2);
            for (int i=0; i<rows; ++i) {
                float values[8];
                kernel(blocks, values, w.data()+i*pitch, temp);
                for (int j=0; j<count; ++j) vectors[j].output[i] = values[j];
            }
        };
        std::fill(test.begin(), test.end(), -51.f);
        batch();
        compare("eight rows", blocks, ref, test);
        if (bench) {
            const int reps = 1000000/(blocks*rows*count)+1;
            const auto before = time_it(prepared_pairs, reps), after = time_it(batch, reps);
            std::printf("K=%d %s pairs -> eight %.3f -> %.3f ms (%.2fx)\n",
                        blocks*32, ggml_type_name(type), before, after, before/after);
        }
        for (int i=0; i<count; ++i) {
            auto & v = x[i*pitch+blocks-1].qs[31];
            auto saved = v;
            v = -128;
            if (!llmcpu_prepare8_mantissa(blocks, temp, vectors.data(), five ? 16 : 128)) std::exit(2);
            v = saved;
        }
    }
    if (bench) {
        const int reps = 500000 / (blocks*rows*count) + 1;
        const auto orig = time_it(serial, reps), fast = time_it(run, reps);
        std::printf("K=%d %s rows %dx%d incl. preparation %.3f -> %.3f ms (%.2fx)\n",
                    blocks*32, ggml_type_name(type), rows, count, orig, fast, orig/fast);
    }
    // A single -128 near the end of either vector must disqualify it.
    for (int j=0; j<count; ++j) {
        auto & last = x[j*pitch+blocks-1].qs[31];
        last = -128;
        serial();
        run();
        compare("offset fallback", blocks, ref, test);
        last = 127;
    }
}

#ifdef LLMCPU_SGEMM
static void check_matrix6(int m, int n, int k, int threads) {
    const int lda = k+1, ldb = k+3, ldc = m+7;
    std::vector<block_q6_K> w(lda*m);
    std::vector<block_q8_K> x(ldb*n);
    std::vector<float> ref(ldc*n+2, 123.f), test = ref;
    randomize(w.data(), w.size()*sizeof(w[0]));
    for (auto & b : w) b.d = 0x1400 + rng()%0x1800;
    for (auto & b : x) {
        randomize(b.qs, sizeof(b.qs));
        b.d = (int(rng()%2000)-1000) / 65536.f;
        for (int j=0; j<16; ++j) {
            b.bsums[j] = 0;
            for (int i=0; i<16; ++i) b.bsums[j] += b.qs[16*j+i];
        }
    }
    for (int j=0; j<n; ++j)
        for (int i=0; i<m; ++i)
            stock_q6k(k*256, ref.data()+1+j*ldc+i, 0, w.data()+i*lda, 0, x.data()+j*ldb, 0, 1);
    ggml_compute_params p = {};
    p.nth = threads;
    for (p.ith=0; p.ith<threads; ++p.ith) {
        if (!llmcpu_dense(&p, m, n, k, w.data(), lda, x.data(), ldb, test.data()+1, ldc,
                          GGML_TYPE_Q6_K, GGML_TYPE_Q8_K, GGML_TYPE_F32)) std::exit(2);
    }
    compare("Q6_K matrix", k, ref, test);
}

static void check_f32(int m, int k, int threads, bool bench) {
    const int lda = bench ? k : k+1;
    std::vector<float> w(lda*m), x(k);
    for (auto & v : w) v = float(int(rng()%100001)-50000)/1147.f;
    for (auto & v : x) v = float(int(rng()%1531)-765)/251.f;
    std::vector<float> ref(m+2, 123.f), test = ref;
    auto original = [&] {
        const auto dot = ggml_get_type_traits_cpu(GGML_TYPE_F32)->vec_dot;
        for (int i=0; i<m; ++i)
            dot(k, ref.data()+1+i, 0, w.data()+i*lda, 0, x.data(), 0, 1);
    };
    auto optimized = [&] {
        ggml_compute_params p = {};
        p.nth = threads;
        for (p.ith=0; p.ith < threads; ++p.ith)
            if (!llmcpu_dense(&p, m, 1, k, w.data(), lda, x.data(), k, test.data()+1,
                              m, GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F32)) std::exit(2);
    };
    original();
    optimized();
    compare("F32 matrix", k, ref, test);
    if (bench) {
        const int reps = 12000000 / (m*k) + 1;
        const auto t1 = time_it(original, reps), t2 = time_it(optimized, reps);
        std::printf("K=%d F32 %dx1 %.3f -> %.3f ms (%.2fx)\n", k, m, t1, t2, t1/t2);
    }
}

template <class T> static void check_ordered(ggml_type type, int m, int n, int k, int threads, bool bench) {
    const int lda = k+1, ldb = k+3, ldc = m+5;
    std::vector<T> w(lda*m), x(ldb*n);
    auto sample = [] {
        float v = float(int(rng()%50007)-25003)/613.f;
        if constexpr (sizeof(T) == sizeof(float)) return v;
        else return ggml_fp32_to_bf16(v);
    };
    for (auto & v : w) v = sample();
    for (auto & v : x) v = sample();
    std::vector<float> ref(ldc*n+2, 123.f), test = ref;
    ggml_compute_params p = {};
    p.nth = threads;
    const auto dot = ggml_get_type_traits_cpu(type)->vec_dot;
    for (int j=0; j<n; ++j) for (int i=0; i<m; ++i)
        dot(k, ref.data()+1+j*ldc+i, 0, w.data()+i*lda, 0, x.data()+j*ldb, 0, 1);
    auto one = [&] {
        for (p.ith=0; p.ith<threads; ++p.ith) for (int j=0; j<n; ++j)
            if (!llmcpu_dense(&p, m, 1, k, w.data(), lda, x.data()+j*ldb, ldb,
                              test.data()+j*ldc+1, ldc, type, type, GGML_TYPE_F32)) std::exit(2);
    };
    auto ordered = [&] {
        for (p.ith=0; p.ith<threads; ++p.ith)
            if (!llmcpu_dense(&p, m, n, k, w.data(), lda, x.data(), ldb,
                              test.data()+1, ldc, type, type, GGML_TYPE_F32)) std::exit(2);
    };
    llmcpu_set_verify({32, n, 15});
    if (!llmcpu_stable(n, 4) || llmcpu_stable(n+1, 2)) std::exit(2);
    ordered();
    compare("ordered verification", k, ref, test);
    if (bench) {
        const int reps = 8000000 / (m*n*k) + 1;
        const auto t1 = time_it(one, reps), t2 = time_it(ordered, reps);
        std::printf("K=%d ordered %s %dx%d %.3f -> %.3f ms (%.2fx)\n",
                    k, ggml_type_name(type), m, n, t1, t2, t1/t2);
    }
    llmcpu_set_verify({});
    if (llmcpu_stable(n, 4)) std::exit(2);
}

static void check_bf16(int m, int n, int k, int threads, bool bench) {
    const int lda = k+1, ldb = k+3, ldc = m+7;
    std::vector<ggml_bf16_t> w(lda*m), x(ldb*n);
    for (auto & v : w) v = ggml_fp32_to_bf16(float(int(rng()%100001)-50000)/1147.f);
    for (auto & v : x) v = ggml_fp32_to_bf16(float(int(rng()%1531)-765)/251.f);
    std::vector<float> ref(ldc*n+2, 123.f), test = ref;
    // tinyBLAS uses the live graph barrier and atomic chunk queue. Start
    // a one-thread graph so its reference has a valid single-worker pool.
    auto tpp = ggml_threadpool_params_default(1);
    auto pool = ggml_threadpool_new(&tpp);
    auto ctx = ggml_init({ggml_graph_overhead_custom(8, false)+4096, nullptr, false});
    auto graph = ggml_new_graph_custom(ctx, 8, false);
    auto plan = ggml_graph_plan(graph, 1, pool);
    if (ggml_graph_compute(graph, &plan) != GGML_STATUS_SUCCESS) std::exit(2);
    auto compute = [&](decltype(llamafile_sgemm) * kernel, std::vector<float> & out) {
        ggml_compute_params params = {};
        if (kernel == llamafile_sgemm) params.threadpool = pool;
        params.nth = params.threadpool ? 1 : threads;
        for (int i = 0; i < params.nth; ++i) {
            params.ith = i;
            if (!kernel(&params, m, n, k, w.data(), lda, x.data(), ldb, out.data()+1,
                        ldc, GGML_TYPE_BF16, GGML_TYPE_BF16, GGML_TYPE_F32)) std::exit(2);
        }
    };
    auto original = [&] {
        if (n > 1) return compute(llamafile_sgemm, ref);
        const auto dot = ggml_get_type_traits_cpu(GGML_TYPE_BF16)->vec_dot;
        for (int i=0; i<m; ++i)
            dot(k, ref.data()+1+i, 0, w.data()+i*lda, 0, x.data(), 0, 1);
    };
    auto optimized = [&] { compute(llmcpu_dense, test); };
    original();
    optimized();
    compare("BF16 matrix", k, ref, test);
    if (bench) {
        const int reps = 8000000 / (m*n*k) + 1;
        const auto t1 = time_it(original, reps), t2 = time_it(optimized, reps);
        std::printf("K=%d BF16 %dx%d %.3f -> %.3f ms (%.2fx)\n", k, m, n, t1, t2, t1/t2);
    }
    ggml_threadpool_free(pool);
    ggml_free(ctx);
}

template<class T>
static void check_matrix(int m, int n, int k, int threads, bool bench, bool wrap=false) {
    const int lda = k+1, ldb = k+3, ldc = m+7;
    constexpr bool q4 = sizeof(T) == sizeof(block_q4_0);
    const auto type = q4 ? GGML_TYPE_Q4_0 : sizeof(T) == sizeof(block_q5_0) ? GGML_TYPE_Q5_0 : GGML_TYPE_Q8_0;
    std::vector<T> w(lda*m);
    std::vector<block_q8_0> x(ldb*n);
    std::vector<float> ref(ldc*n+2, 123.f), test = ref;
    randomize(w.data(), w.size()*sizeof(T));
    randomize(x.data(), x.size()*sizeof(block_q8_0));
    for (auto & b : w) b.d = 0x1400 + rng()%0x1800;
    for (auto & b : x) {
        b.d = 0x9400 + rng()%0x1800;
        for (auto & v : b.qs) if (v == -128) v = -127;
    }
    if (wrap) {
        // Last input, last block. Force a negative high nibble.
        w[k-1].qs[15] = 0;
        if constexpr (sizeof(T) == sizeof(block_q5_0)) w[k-1].qh[3] &= 0x7f;
        x[(n-1)*ldb+k-1].qs[31] = -128;
    }
    auto compute = [&](decltype(llamafile_sgemm) * kernel, std::vector<float> & out) {
        ggml_compute_params params = {};
        params.nth = threads;
        for (int i = 0; i < threads; ++i) {
            params.ith = i;
            if (!kernel(&params, m, n, k, w.data(), lda, x.data(), ldb, out.data()+1,
                        ldc, type, GGML_TYPE_Q8_0, GGML_TYPE_F32)) std::exit(2);
        }
    };
    auto original = [&] {
        if (n != 1) return compute(llamafile_sgemm, ref);
        auto dot = q4 ? ggml_get_type_traits_cpu(type)->vec_dot : type == GGML_TYPE_Q8_0 ? stock_q8 : stock_q5;
        for (int i=0; i<m; ++i)
            dot(k*32, ref.data()+1+i, 0, w.data()+i*lda, 0, x.data(), 0, 1);
    };
    auto optimized = [&] { compute(llmcpu_dense, test); };
    original();
    optimized();
    compare("SGEMM", k, ref, test);
    if (bench) {
        const int reps = 1000000 / (m*n*k) + 1;
        const auto t1 = time_it(original, reps), t2 = time_it(optimized, reps);
        std::printf("K=%d %s SGEMM %dx%d %.3f -> %.3f ms (%.2fx)\n",
                    k*32, ggml_type_name(type), m, n, t1, t2, t1/t2);
    }
}
#endif

static void check_prompt_panel(int blocks, int rows, int n, bool bench) {
    const int lda = blocks+1, ldb = blocks+3, ldc = rows+5;
    std::vector<block_q8_0> w(lda*rows), x(ldb*n);
    std::vector<float> ref(ldc*n+2, -42.f), actual=ref, base=ref;
    randomize(w.data(), w.size()*sizeof(block_q8_0));
    randomize(x.data(), x.size()*sizeof(block_q8_0));
    for (auto & b : w) b.d = (rng()&0x8000) | (0x1400 + rng()%0x1600);
    for (auto & b : x) {
        b.d = (rng()&0x8000) | (0x1400 + rng()%0x1600);
        for (auto & q : b.qs) if (q == -128) q = -127;
    }
    w[0].qs[0] = -128;
    auto panel = [&] {
        return llmcpu_prompt_panel(blocks, rows, n, reinterpret_cast<const char *>(w.data()), lda*sizeof(w[0]),
                                  reinterpret_cast<const char *>(x.data()), ldb*sizeof(x[0]), actual.data()+1, ldc);
    };
    auto baseline = [&] {
        for (int a=0; a<n; a+=8) {
            llmcpu_row inputs[8];
            const int count = std::min(n-a, 8);
            for (int t=0; t<count; ++t)
                inputs[t] = {reinterpret_cast<const char *>(x.data()+(a+t)*ldb), base.data()+1+(a+t)*ldc};
            llmcpu_pairs(GGML_TYPE_Q8_0, blocks*32, reinterpret_cast<const char *>(w.data()),
                         lda*sizeof(w[0]), rows, inputs, count);
        }
    };
    if (!panel()) std::exit(2);
    baseline();
    double max_diff=0, high=0;
    for (int a=0; a<n; ++a) for (int r=0; r<rows; ++r) {
        float sum = 0;
        for (int b=0; b<blocks; ++b) {
            const auto & wt = w[r*lda+b];
            const auto & act = x[a*ldb+b];
            int dot=0;
            for (int j=0; j<32; ++j) dot += int(wt.qs[j])*act.qs[j];
            const float d = ggml_fp16_to_fp32(wt.d)*ggml_fp16_to_fp32(act.d);
            sum = std::fma(d, float(dot), sum);
        }
        const int i=1+a*ldc+r;
        ref[i]=sum;
        max_diff = std::max(max_diff, std::abs(double(sum)-base[i]));
        high = std::max(high, std::abs(double(sum)));
    }
    compare("Q8_0 block sum", blocks, ref, actual);
    if (max_diff > 1.e-4*high) std::exit(2);
    if (bench) {
        const int reps = 8000000/(rows*n*blocks)+1;
        const double before=time_it(baseline,reps), after=time_it(panel,reps);
        std::printf("K=%d Q8_0 block sums %dx%d %.3f -> %.3f ms (%.2fx) max diff / peak %.3g\n",
                    blocks*32, rows, n, before, after, before/after, max_diff/high);
    }
    x[(n-1)*ldb+blocks-1].qs[31] = -128;
    if (panel()) std::exit(2);
}

static int weight_code(const block_q8_0 & w, int j) {
    return w.qs[j];
}
static int weight_code(const block_q5_0 & w, int j) {
    const int lo = (w.qs[j%16] >> (j/16*4)) & 15;
    return lo + (((w.qh[j/8] >> (j%8)) & 1) << 4) - 16;
}

template<class W> static void check_prompt_routes(int blocks, int rows, int n, bool bench, int pad=1) {
    const auto type = sizeof(W) == 22 ? GGML_TYPE_Q5_0 : GGML_TYPE_Q8_0;
    const int lda = blocks+pad, ldb = blocks+2, ldc=rows+9;
    std::vector<W> weights(rows*lda);
    std::vector<block_q8_0> x(n*ldb);
    std::vector<float> ref(n*ldc+2, 127.5f), observed=ref;
    std::vector<llmcpu_row> vectors(n);
    std::mt19937 random(7503);
    for (auto & b : weights) {
        for (size_t i=0; i<sizeof b; ++i) reinterpret_cast<unsigned char *>(&b)[i] = uint8_t(random());
        b.d = (random()&0x8000) | (0x1400+random()%0x1600);
    }
    for (auto & b : x) {
        for (auto & q : b.qs) q = int8_t(int(random()%255)-127);
        b.d = (random()&0x8000) | (0x1400+random()%0x1600);
    }
    for (int t=0; t<n; ++t) {
        const int src=(t*5+3)%n, dst=(t*7+1)%n;
        vectors[t] = {reinterpret_cast<const char *>(x.data()+src*ldb), observed.data()+dst*ldc+1};
        for (int r=0; r<rows; ++r) {
            float sum=0;
            for (int b=0; b<blocks; ++b) {
                const auto & w=weights[r*lda+b];
                const auto & act=x[src*ldb+b];
                int dot=0;
                for (int j=0; j<32; ++j) dot += weight_code(w,j)*act.qs[j];
                const float d=ggml_fp16_to_fp32(w.d)*ggml_fp16_to_fp32(act.d);
                sum=std::fma(d, float(dot), sum);
            }
            ref[1+dst*ldc+r] = sum;
        }
    }
    const auto * w = reinterpret_cast<const char *>(weights.data());
    const size_t stride = lda*sizeof(W);
    auto grouped = [&] { return llmcpu_prompt_routes(type,blocks*32,rows,n,w,stride,vectors.data()); };
    if (n <= 32 && n%4 == 0) {
        if (!grouped()) std::exit(2);
        compare("routed Q5/Q8 prompt",blocks,ref,observed);
    } else if (grouped()) std::exit(2);
    auto baseline = [&] {
        for (int i=0; i<n; i+=8)
            llmcpu_pairs(type,blocks*32,w,stride,rows,vectors.data()+i,std::min(8,n-i));
    };
    auto ordered = [&] {
        return llmcpu_ordered_panel(type, blocks*32, rows, n, w, stride, vectors.data());
    };
    const auto dot = type == GGML_TYPE_Q8_0 ? stock_q8 : stock_q5;
    for (const auto & v : vectors) {
        for (int r=0; r<rows; ++r)
            dot(blocks*32,ref.data()+(v.output-observed.data())+r,0,w+r*stride,0,v.input,0,1);
    }
    baseline();
    compare("routed Q5/Q8 row baseline",blocks,ref,observed);
    std::fill(observed.begin(),observed.end(),127.5f);
    if (!ordered()) std::exit(2);
    compare("ordered Q5/Q8 prompt",blocks,ref,observed);
    // Exercise both permutations regardless of the launcher's dispatch
    // policy. A repeated input byte in the exhaustive test above could
    // otherwise hide a swap between neighboring reduction terms.
    struct alignas(32) Row { unsigned char data[96]; };
    struct alignas(32) Tile { unsigned char data[288]; };
    std::vector<Row> inputs(n*blocks);
    std::vector<Tile> packed(blocks);
    const auto pack = type==GGML_TYPE_Q8_0 ? llmcpu_diagonal_w8 : llmcpu_diagonal_w5;
    auto diagonal = [&] {
        for (int t=0; t<n; ++t)
            if (llmcpu_prepare32_mantissa(blocks,inputs.data()+t*blocks,vectors[t].input,128)) return false;
        for (int i=0; i<rows; i+=8) {
            pack(blocks,packed.data(),w+i*stride,stride);
            for (int t=0; t<n; ++t)
                llmcpu_prompt_diagonal(blocks,vectors[t].output+i,packed.data(),inputs.data()+t*blocks);
        }
        return true;
    };
    std::fill(observed.begin(),observed.end(),127.5f);
    if (!diagonal()) std::exit(2);
    compare("diagonal Q5/Q8 prompt",blocks,ref,observed);
    struct alignas(32) Partial { float sums[64]; };
    std::vector<Partial> partial(n);
    for (int chunk : {1,79,96}) {
        if (chunk==1 && blocks>8) continue;
        std::fill(observed.begin(),observed.end(),127.5f);
        for (int i=0; i<rows; i+=8) {
            pack(blocks,packed.data(),w+i*stride,stride);
            for (int first=0; first<blocks; first+=chunk) {
                const int len=std::min(blocks-first,chunk);
                const size_t flags=(first ? 1 : 0)+(first+len==blocks ? 2 : 0);
                for (int t=0; t<n; ++t)
                    llmcpu_prompt_carry(len,vectors[t].output+i,packed.data()+first,
                                        inputs.data()+t*blocks+first,partial[t].sums,flags);
                if (first+len!=blocks)
                    for (auto & v : vectors) for (int j=0; j<8; ++j)
                        if (v.output[i+j]!=127.5f) std::exit(2);
            }
        }
        compare("carried Q5/Q8 prompt",blocks,ref,observed);
    }
    if (bench) {
        const int reps=4000000/(blocks*rows*n)+1;
        const auto before=time_it(baseline,reps), after=time_it(grouped,reps);
        std::printf("K=%d %s routed sums %dx%d %.3f -> %.3f ms (%.2fx)\n",
                    blocks*32,ggml_type_name(type),rows,n,before,after,before/after);
        const auto exact=time_it(ordered,reps);
        std::printf("K=%d %s ordered %dx%d %.3f -> %.3f ms (%.2fx)\n",
                    blocks*32,ggml_type_name(type),rows,n,before,exact,before/exact);
        const auto paired=time_it(diagonal,reps);
        std::printf("K=%d %s diagonal %dx%d %.3f -> %.3f ms (%.2fx)\n",
                    blocks*32,ggml_type_name(type),rows,n,exact,paired,exact/paired);
    }
    // Put the exceptional activation in the last group. A rejected
    // panel must not leave a partially computed output behind.
    x[((n-1)*5+3)%n*ldb+blocks-1].qs[31] = -128;
    std::fill(observed.begin(),observed.end(),127.5f);
    if (ordered() || !std::all_of(observed.begin(),observed.end(),[](float v){ return v==127.5f; }) ||
            grouped() || diagonal()) std::exit(2);
}

static int check_panel_worker(int argc, char ** argv) {
    if (argc!=3 || !pin_record_worker(argv[2]) || !llmcpu_vnni()) return 2;
    using namespace llmcpu;
    const auto core=worker_core();
    if (core==WorkerCore::unknown) return 2;
    using P=PanelLayout;
    using C=WorkerCore;
    if (panel_layout(C::unknown,2,2048,64,8,true)!=P::original ||
        panel_layout(C::performance,0,2048,64,8,true)!=P::original ||
        panel_layout(C::performance,1,2048,64,8,true)!=P::inputs ||
        panel_layout(C::performance,1,2048,64,8,false)!=P::diagonal ||
        panel_layout(C::performance,1,4096,64,8,true)!=P::diagonal ||
        panel_layout(C::performance,2,2048,64,16,true)!=P::diagonal ||
        panel_layout(C::efficiency,1,4096,64,16,true)!=P::inputs ||
        panel_layout(C::efficiency,1,4096,64,32,true)!=P::original ||
        panel_layout(C::efficiency,2,4096,64,32,true)!=P::inputs ||
        panel_layout(C::efficiency,2,4096,64,23,true)!=P::original ||
        panel_layout(C::efficiency,2,4096,8,16,true)!=P::original ||
        panel_layout(C::efficiency,2,4096,64,16,false)!=P::original) return 2;
    ggml_cpu_init();
    for (int blocks:{16,36,64,72,128,256}) for (int n:{8,16,24,32,64})
        for (int pad:{0,1}) check_prompt_routes<block_q8_0>(blocks,16,n,false,pad);
    std::printf("Q8 panel outputs match on %s worker %s, including padding, guards and signed fallback.\n",
                core==C::performance ? "P" : "E",argv[2]);
    return 0;
}

static void check_palette(bool bench, bool five) {
    std::mt19937 g(20394);
    std::vector<llmcpu::Palette> table(llmcpu::palette_limit+1);
    for (auto & entry : table)
        for (auto & c : entry.code) c = five ? uint8_t(112+g()%32) : uint8_t(g());
    const auto lut = reinterpret_cast<const uint8_t *>(table.data());
    std::vector<uint16_t> half(llmcpu::palette_limit);
    std::vector<float> deltas(llmcpu::palette_limit);
    for (size_t j=0; j<half.size(); ++j) {
        half[j] = (g()&0x8000) | (0x1400+g()%0x1600);
        deltas[j] = ggml_fp16_to_fp32(half[j]);
    }
    const auto type = five ? GGML_TYPE_Q5_0 : GGML_TYPE_Q8_0;
    const auto stock = five ? stock_q5 : stock_q8;
    const auto stride = five ? sizeof(block_q5_0) : sizeof(block_q8_0);
    const char * label = five ? "Q5_0 palette" : "Q8_0 palette";
    for (int k : {1, 3, 36, 72, 256}) {
        const int rows=80, experts=3, first=7, count=64, expert=2;
        std::vector<block_q8_0> x(k);
        std::vector<llmcpu::PaletteBlock> packed(k*rows*experts);
        std::vector<unsigned char> original(stride*packed.size());
        for (size_t i=0; i<packed.size(); ++i) {
            auto & p = packed[i];
            auto * w = original.data()+stride*i;
            const bool last = i == size_t((expert*rows+first)*k);
            p.offset = uint16_t(8*(last ? llmcpu::palette_limit-1 : g()%llmcpu::palette_limit));
            p.scale = half[p.offset/8];
            std::memcpy(w,&p.scale,2);
            for (int j=0; j<16; ++j) {
                p.index[j] = uint8_t(g());
                const int q0 = int(table[p.offset/8].code[p.index[j]&15])-128;
                const int q1 = int(table[p.offset/8].code[16+(p.index[j]>>4)])-128;
                if (five) {
                    w[j+6] = uint8_t(((q0+16)&15) | (((q1+16)&15)<<4));
                    w[2+j/8] |= uint8_t((q0>=0) << (j%8));
                    w[4+j/8] |= uint8_t((q1>=0) << (j%8));
                } else {
                    w[2+j] = uint8_t(q0);
                    w[18+j] = uint8_t(q1);
                }
            }
        }
        for (auto & b : x) {
            b.d = (g()&0x8000) | (0x1400+g()%0x1600);
            for (auto & q : b.qs) q = int8_t(int(g()%255)-127);
        }
        ggml_tensor tensor{};
        tensor.type = type;
        tensor.ne[0] = k*32;
        tensor.ne[1] = rows;
        tensor.ne[2] = experts;
        tensor.ne[3] = 1;
        tensor.data = original.data();
        llmcpu::PaletteData data{&tensor, tensor.data, lut, reinterpret_cast<const uint8_t *>(packed.data())};
        tensor.extra = &data;
        std::vector<float> ref(count+2,311.25f), actual=ref;
        const auto * base = original.data()+(expert*rows+first)*k*stride;
        for (int i=0; i<count; ++i) stock(k*32,ref.data()+1+i,0,base+i*k*stride,0,x.data(),0,1);
        llmcpu_row v{reinterpret_cast<const char *>(x.data()),actual.data()+1};
        auto fast = [&] { return llmcpu_palette_product(&tensor,expert,first,count,&v,1); };
        if (!fast()) std::exit(2);
        compare(label, k, ref, actual);
        if (bench && k == 36) {
            auto normal = [&] { llmcpu_pairs(type,k*32,reinterpret_cast<const char *>(base),k*stride,count,&v,1); };
            const auto a = time_it(normal,1000), b = time_it(fast,1000);
            std::printf("K=1152 %s 64 rows, random table indices, %.3f -> %.3f ms (%.2fx)\n",label,a,b,a/b);
        }
        std::vector<llmcpu::JointBlock> joint(packed.size());
        for (size_t i=0; i<packed.size(); ++i) {
            std::memcpy(joint[i].index,packed[i].index,16);
            joint[i].offset=packed[i].offset;
        }
        llmcpu::JointTable lookup[experts]{};
        lookup[expert] = {lut,reinterpret_cast<const uint8_t *>(deltas.data())};
        data.joint=lookup;
        data.records=reinterpret_cast<const uint8_t *>(joint.data());
        std::fill(actual.begin(),actual.end(),311.25f);
        if (!fast()) std::exit(2);
        compare("Joint expert dictionary", k, ref, actual);
        // Test discontiguous expert routes, all partially filled register
        // groups, and the transition to transposed, ordered 8-row panels.
        // Every output row has left and right canaries. Rejecting the
        // final activation must leave all preceding outputs untouched.
        for (int tokens : {2,3,4,5,6,7,8,9,13,16,31,32}) {
            constexpr int pitch = count+3;
            std::vector<block_q8_0> inputs((k+1)*tokens);
            for (auto & b : inputs) {
                b.d = (g()&0x8000) | (0x1400+g()%0x1600);
                for (auto & q : b.qs) q = int8_t(int(g()%255)-127);
            }
            std::vector<llmcpu_row> routes(tokens);
            std::vector<float> want(pitch*tokens,311.25f), got=want;
            const int nr = tokens <= 8 ? count-4 : count;
            for (int j=0; j<tokens; ++j) {
                const auto * in = inputs.data()+(k+1)*(tokens-1-j);
                routes[j] = {reinterpret_cast<const char *>(in),got.data()+pitch*j+1};
                for (int i=0; i<nr; ++i)
                    stock(k*32,want.data()+pitch*j+1+i,0,base+i*k*stride,0,in,0,1);
            }
            auto run = [&] { return llmcpu_palette_product(&tensor,expert,first,nr,routes.data(),tokens); };
            if (!run()) std::exit(2);
            compare("Joint routed products",k,want,got);
            inputs[k-1].qs[31] = -128;
            std::fill(got.begin(),got.end(),311.25f);
            if (run() || std::any_of(got.begin(),got.end(),[](float f){ return f != 311.25f; }))
                std::exit(2);
        }
        x.back().qs[31] = -128;
        std::fill(actual.begin(),actual.end(),311.25f);
        if (fast() || std::any_of(actual.begin(),actual.end(),[](float f){ return f != 311.25f; })) std::exit(2);
        data.joint=nullptr;
        data.records=reinterpret_cast<const uint8_t *>(packed.data());
        if (fast() || std::any_of(actual.begin(),actual.end(),[](float f){ return f != 311.25f; })) std::exit(2);
    }
    std::printf("%s scores match stock, with expert offsets, guards and -128 fallback.\n",label);
}

// Construct independent source and sidecar matrices. Check both ends of
// the table directory, odd work splits and the no-write fallback.
#include "fold_routes.inc"
#include "fold6.inc"
#include "fold4.inc"

static void check_dense_layout(bool bench, bool bf, bool diagonal=false) {
    struct alignas(32) Tile { uint8_t bytes[544]; };
    static_assert(sizeof(Tile) == 544);
    const char * name = bf ? "BF16 high-byte" : diagonal ? "Q8_0 paired" : "Q8_0 tiled";
    const auto type = bf ? GGML_TYPE_BF16 : GGML_TYPE_Q8_0;
    const auto dot = bf ? ggml_get_type_traits_cpu(type)->vec_dot : stock_q8;
    std::mt19937 gen(51015);
    for (int k : {64, 256, 2048, 4096, 8192}) {
        const int rows = bf && k == 2048 ? 260 : 80;
        auto ctx = ggml_init({ggml_tensor_overhead()*2, nullptr, true});
        auto w = ggml_new_tensor_2d(ctx, type, k, rows);
        auto buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_cpu_buffer_type());
        std::vector<ggml_bf16_t> floats(k);
        std::vector<block_q8_0> x(k/32);
        std::vector<uint8_t> tables, records;
        std::vector<Tile> tiles;
        if (bf) {
            for (auto & f : floats) f = ggml_fp32_to_bf16(float(int(gen()%8193)-4096)/2048.f);
            tables.resize(32*(llmcpu::dense_tables+1));
            for (auto & a : tables) a = uint8_t(55+gen()%10+((gen()&1)<<7));
            records.resize(size_t(k/64)*rows*98);
            auto * raw = static_cast<ggml_bf16_t *>(w->data);
            for (int i=0; i<rows; ++i) for (int j=0; j<k; j+=64) {
                auto * p = records.data()+98*(((i&~1)*k+j*2)/64+(i&1));
                const uint16_t off = uint16_t(8*(i == 0 ? llmcpu::dense_tables-1 : gen()%llmcpu::dense_tables));
                std::memcpy(p+96, &off, 2);
                for (int s=0; s<96; ++s) p[s] = uint8_t(gen());
                for (int s=0; s<64; ++s) {
                    const int idx = (p[64+s%32] >> (s<32 ? 0 : 4))&15;
                    const auto upper = tables[4*off+(s&16)+idx];
                    const int pos = j+(s&32)+(s&3)+((s&12)<<1)+((s&16)>>2);
                    const uint16_t bits = uint16_t((upper<<8) | p[s]);
                    std::memcpy(raw+i*k+pos, &bits, 2);
                }
            }
        } else {
            for (auto & b : x) {
                b.d = uint16_t(0x1100+gen()%0x1200);
                for (auto & a : b.qs) a = int8_t(int(gen()%255)-127);
            }
            tiles.resize(size_t(rows/8)*(k/64));
            auto * raw = static_cast<block_q8_0 *>(w->data);
            for (int i=0; i<rows; ++i) for (int j=0; j<k/32; ++j) {
                auto * p = tiles[(i/8)*(k/64)+j/2].bytes;
                auto & b = raw[i*(k/32)+j];
                b.d = uint16_t((gen()&0x8000) | (0x1600+gen()%0x1100));
                std::memcpy(p+512+16*(j%2)+2*(i%8), &b.d, 2);
                for (int z=0; z<32; ++z) {
                    b.qs[z] = int8_t(gen());
                    const int stripe = diagonal ? (z/4&6)+((i^(z/4))&1) : z/4;
                    const int lane = diagonal ? (i&6)+(z/4&1) : i%8;
                    p[(j%2)*256+32*stripe+4*lane+z%4] = uint8_t(b.qs[z])^128;
                }
            }
        }
        const void * input = bf ? static_cast<void *>(floats.data()) : static_cast<void *>(x.data());
        llmcpu::DenseData data{w, w->data, bf ? records.data() : tiles[0].bytes, bf ? tables.data() : nullptr, diagonal};
        w->extra = &data;
        std::vector<float> ref(rows+2, 551.f), actual=ref;
        auto * src = static_cast<const char *>(w->data);
        for (int i=0; i<rows; ++i) dot(k, ref.data()+1+i, 0, src+i*w->nb[1], 0, input, 0, 1);
        ggml_compute_params params = {};
        auto run = [&] {
            for (params.ith=0; params.ith<params.nth; ++params.ith)
                if (!llmcpu_dense_one(&params, w, input, actual.data()+1)) std::exit(2);
        };
        params.nth=7;
        run();
        compare(name, k, ref, actual);
        if (bf) {
            const auto * packed=llmcpu_dense_tiles(w);
            GGML_ASSERT(packed==&data);
            // Exercise interleaved records and 2/3-column tails at
            // nonadjacent input and output strides. Compare with the
            // ordered single-column upstream dot before timing.
            const int pitch=rows+7, step=k+3;
            for (int tokens : {2,3,4,5,6,7,8,13}) {
                std::vector<ggml_bf16_t> inputs(tokens*step);
                for (auto & v : inputs) v=ggml_fp32_to_bf16(float(int(gen()%8193)-4096)/2048.f);
                std::vector<float> baseline(pitch*tokens+2,551.f), result=baseline;
                for (int j=0; j<tokens; ++j)
                    for (int i=0; i<rows; ++i)
                        dot(k,baseline.data()+1+j*pitch+i,0,src+i*w->nb[1],0,inputs.data()+j*step,0,1);
                auto product=[&](const void * view) {
                    for (params.ith=0; params.ith<params.nth; ++params.ith)
                        GGML_ASSERT(llmcpu_dense_packed(&params,rows,tokens,k,src,k,inputs.data(),step,
                                                       result.data()+1,pitch,type,type,GGML_TYPE_F32,view));
                };
                llmcpu_set_verify({32,tokens,15});
                params.nth=7;
                product(packed);
                compare("BF16 verification lookup",k,baseline,result);
                if (bench && tokens<=3) {
                    params.nth=1;
                    const int reps=12000000/(k*rows*tokens)+1;
                    const auto original=time_it([&] { product(nullptr); },reps);
                    const auto lookup=time_it([&] { product(packed); },reps);
                    std::printf("BF16 K=%d rows=%d n=%d %.3f -> %.3f ms (%.3fx)\n",
                                k,rows,tokens,original,lookup,original/lookup);
                    compare("BF16 verification lookup",k,baseline,result);
                }
                llmcpu_set_verify({});
            }
            params.nth=7;
        }
        if (!bf) {
            const auto * packed = llmcpu_dense_tiles(w);
            if (packed != &data || data.packed != tiles[0].bytes) std::exit(2);
            const int pitch=rows+7, blocks=k/32;
            // One panel, the exact boundary and two panels with an
            // exceptional activation in the second. Guard pitch padding.
            for (int tokens : {2, 7, 16, 32, 35}) {
                std::vector<block_q8_0> inputs(tokens*blocks);
                for (auto & b : inputs) {
                    b.d = uint16_t(0x1200+gen()%0x1500);
                    for (auto & v : b.qs) v = int8_t(int(gen()%255)-127);
                }
                if (tokens == 35) inputs.back().qs[31]=-128;
                std::vector<float> baseline(pitch*tokens+2, 551.f), result=baseline;
                for (int j=0; j<tokens; ++j)
                    for (int i=0; i<rows; ++i)
                        dot(k, baseline.data()+1+j*pitch+i, 0, src+i*w->nb[1], 0, inputs.data()+j*blocks, 0, 1);
                for (params.ith=0; params.ith<params.nth; ++params.ith)
                    if (!llmcpu_dense_packed(&params, rows, tokens, blocks, src, blocks, inputs.data(), blocks,
                                      result.data()+1, pitch, type, type, GGML_TYPE_F32, packed)) std::exit(2);
                compare("Tiled Q8_0 prompt", k, baseline, result);
            }
        }
        if (bench) {
            params.nth=1;
            auto original = [&] {
                params.ith=0;
                const int blocks = bf ? k : k/32;
                if (!llmcpu_dense(&params, rows, 1, blocks, src, blocks, input, blocks, actual.data()+1,
                                  rows, type, type, GGML_TYPE_F32)) std::exit(2);
            };
            original();
            compare(name, k, ref, actual);
            const int reps=16000000/(k*rows)+1;
            const double a=time_it(original,reps), b=time_it(run,reps);
            std::printf("K=%d %s %d rows %.3f -> %.3f ms (%.2fx)\n", k,name,rows,a,b,a/b);
        }
        params.ith=0;
        std::fill(actual.begin(), actual.end(), 551.f);
        if (bf) data.original=nullptr;
        else x.back().qs[31]=-128;
        if ((bf && llmcpu_dense_tiles(w)) || llmcpu_dense_one(&params, w, input, actual.data()+1) ||
                std::any_of(actual.begin(), actual.end(), [](float f){ return f != 551.f; })) std::exit(2);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    std::printf("%s matches stock, including split row ranges and guards.\n",name);
}

static void check_upper(bool bench) {
    std::vector<uint32_t> all(65536);
    std::vector<uint16_t> words(all.size()+2,0xbeef);
    for (unsigned i=0; i<all.size(); ++i) all[i] = i << 16;
    if (!llmcpu_pack_upper(int(all.size()/16),words.data()+1,all.data()) ||
        words.front()!=0xbeef || words.back()!=0xbeef) std::exit(2);
    for (unsigned i=0; i<all.size(); ++i) {
        unsigned j=(i & ~12u) | ((i&4u)<<1) | ((i&8u)>>1);
        if ((uint32_t(words[1+j])<<16) != all[i]) std::exit(2);
    }
    for (unsigned bit=0; bit<16; ++bit) {
        all[all.size()-16+bit] |= 1u<<bit;
        if (llmcpu_pack_upper(int(all.size()/16),words.data()+1,all.data())) std::exit(2);
        all[all.size()-16+bit] &= 0xffff0000u;
    }
    std::mt19937 gen(51091);
    for (int k : {32, 64, 2048, 2304, 4608}) {
        const int rows = k == 64 ? 2304 : k == 2048 ? 256 : k == 2304 ? 128 : 64;
        auto ctx = ggml_init({ggml_tensor_overhead()*2, nullptr, true});
        auto w = ggml_new_tensor_2d(ctx,GGML_TYPE_F32,k,rows);
        auto buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx,ggml_backend_cpu_buffer_type());
        auto data = static_cast<float *>(w->data);
        for (int i=0; i<k*rows; ++i)
            data[i] = ggml_bf16_to_fp32(ggml_fp32_to_bf16(float(int(gen()%8001)-4000)/11419.f));
        llmcpu::UpperBank bank;
        float saved = data[k*rows-1];
        data[k*rows-1] = 1.00000011920928955078125f;
        if (bank.add(w) || w->extra) std::exit(2);
        data[k*rows-1] = saved;
        if (!bank.add(w) || bank.add(w)) std::exit(2);
        std::vector<float> x(k+1), ref(rows+2,54.f), observed=ref;
        for (auto & v : x) v = float(int(gen()%50001)-25000)/9517.f;
        const auto dot = ggml_get_type_traits_cpu(GGML_TYPE_F32)->vec_dot;
        for (int i=0; i<rows; ++i) dot(k,ref.data()+i+1,0,data+i*k,0,x.data()+1,0,1);
        ggml_compute_params params = {};
        auto packed = [&] {
            for (params.ith=0;params.ith<params.nth;++params.ith)
                if (!llmcpu_upper_decode(&params,w,x.data()+1,observed.data()+1)) std::exit(2);
        };
        params.nth=7;
        packed();
        compare("Reversible FP32",k,ref,observed);
        if (bench) {
            params.nth=1;
            auto original = [&] {
                params.ith=0;
                if (!llmcpu_dense(&params,rows,1,k,data,k,x.data()+1,k,observed.data()+1,rows,
                                  GGML_TYPE_F32,GGML_TYPE_F32,GGML_TYPE_F32)) std::exit(2);
            };
            original();
            compare("Original FP32",k,ref,observed);
            const int reps=16000000/(k*rows)+1;
            const auto a=time_it(original,reps), b=time_it(packed,reps);
            std::printf("K=%d reversible FP32 %d rows %.3f -> %.3f ms (%.2fx)\n",k,rows,a,b,a/b);
        }
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    std::puts("Reversible FP32 matches every high word and stock dot. Nonzero low bits reject the entire matrix.");
}

static void check_pack(int blocks, int tiles, int experts, bool bench, ggml_type type = GGML_TYPE_Q4_K) {
    const size_t stride = blocks * ggml_type_size(type);
    const int width = int(ggml_blck_size(type)) * blocks;
    const auto pack = type == GGML_TYPE_MXFP4 ? llmcpu_pack_mxfp4 : llmcpu_pack;
    const size_t bytes = stride * tiles * 8 * experts;
    std::vector<unsigned char> src(bytes + 3), dst(bytes + 2, 0xcd);
    randomize(src.data(), src.size());
    ggml_context * ctx = ggml_init({ggml_tensor_overhead()*2, nullptr, true});
    auto t = ggml_new_tensor_3d(ctx, type, width, 8*tiles, experts);
    auto buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_cpu_repack_buffer_type());
    auto old = [&] { ggml_backend_tensor_set(t, src.data()+3, 0, bytes); };
    auto run = [&] { pack(blocks, dst.data()+1, src.data()+3, stride, tiles*experts); };
    old();
    run();
    if (dst.front() != 0xcd || dst.back() != 0xcd || std::memcmp(t->data, dst.data()+1, bytes)) {
        auto ref = static_cast<unsigned char *>(t->data);
        size_t i = 0;
        while (i < bytes && ref[i] == dst[i+1]) ++i;
        std::fprintf(stderr, "%s packing mismatch at %zu of %zu bytes\n", ggml_type_name(type), i, bytes);
        std::exit(1);
    }
    if (bench) {
        const int reps = int(32*1024*1024/bytes)+1;
        double t1 = time_it(old, reps), t2 = time_it(run, reps);
        std::printf("%s K=%d repack %.3f -> %.3f ms (%.2fx, %.2f GB/s)\n",
                    ggml_type_name(type), width, t1, t2, t1/t2, bytes*reps/t2/1e6);
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

static void check_residual(bool bench) {
    std::mt19937 gen(708);
    for (int width : {32, 2016, 2048}) {
        ggml_context * ctx = ggml_init({8u << 20, nullptr, false});
        constexpr int nt = 19, hc = 4;
        auto x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, nt);
        auto res = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, width, hc, nt);
        auto post = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hc, nt);
        for (auto t : {x, res, post})
            for (int64_t i=0; i<ggml_nelements(t); ++i)
                static_cast<float *>(t->data)[i] = float(int(gen()%1000001)-500000)/177777.0f;
        auto dst = ggml_dsv4_hc_post(ctx, x, res, post, nullptr);
        ggml_compute_params params{};
        params.nth = 1;
        auto stock = [&] { ggml_compute_forward_dsv4_hc_post(&params, dst); };
        auto ptr = static_cast<const float *>(dst->data);
        const size_t count = ggml_nelements(dst);
        std::vector<float> out(count+4, -500.f);
        auto expected = out;
        stock();
        std::copy(ptr, ptr+count, expected.begin()+2);
        auto run = [&] {
            for (int i = 0; i < nt*hc; ++i) {
                llmcpu_hc_row(width/32, out.data()+2+width*i, static_cast<float *>(x->data)+width*(i/hc),
                              static_cast<float *>(res->data)+width*i, static_cast<float *>(post->data)+i);
            }
        };
        run();
        compare("Residual injection", width, expected, out);
        if (bench && width == 2048) {
            auto old_ms = time_it(stock, 32), new_ms = time_it(run, 32);
            std::printf("Residual injection %.3f -> %.3f ms (%.2fx)\n", old_ms, new_ms, old_ms/new_ms);
        }
        ggml_free(ctx);
    }
    std::puts("Residual injection matches ggml including output guards.");
}

static void check_delta(bool bench) {
    // Four groups of eight floats, reduced in ggml's AVX2 order.
    auto dot = [](const float * row, const float * x) {
        float s[32] = {};
        for (int i = 0; i < 128; ++i) s[i%32] = std::fma(row[i], x[i], s[i%32]);
        for (int step : {16, 8, 4})
            for (int i = 0; i < step; ++i) s[i] += s[i+step];
        return (s[0]+s[1]) + (s[2]+s[3]);
    };
    std::mt19937 gen(432);
    auto fill = [&](std::vector<float> & values) {
        for (auto & value : values) value = float(int(gen()%257)-128)/1024.0f;
    };
    for (int rows : {2, 16, 32, 64, 128}) {
        std::vector<float> k(130), q(130), v(rows+2), state(128*rows+2), out(rows+2);
        fill(state);
        fill(out);
        auto actual = state, attention = out;
        for (int t = 0; t < 20; ++t) {
            fill(k);
            fill(q);
            fill(v);
            auto prev = actual;
            llmcpu_delta_step p = {k.data()+1, q.data()+1, v.data()+1, float(70+t)/91, float(t)/22,
                                   1.0f/std::sqrt(128.0f), t%2 ? actual.data()+1 : prev.data()+1};
            if (!(t%2)) std::fill(actual.begin()+1, actual.end()-1, -777.0f);
            for (int j = 0; j < rows; ++j) {
                auto row = state.data()+1+128*j;
                for (int i = 0; i < 128; ++i) row[i] *= p.decay;
                const float d = (p.v[j] - dot(row, p.k))*p.beta;
                for (int i = 0; i < 128; ++i) row[i] = std::fma(p.k[i], d, row[i]);
                out[1+j] = dot(row, p.q)*p.scale;
            }
            llmcpu_delta128(rows/2, attention.data()+1, actual.data()+1, &p);
            compare("Gated delta state", rows, state, actual);
            compare("Gated delta output", rows, out, attention);
        }
        if (bench && rows >= 16) {
            const llmcpu_delta_step p = {k.data()+1, q.data()+1, v.data()+1, 0.94f, 0.5f, 1.0f/std::sqrt(128.0f), actual.data()+1};
            const auto elapsed = time_it([&] { llmcpu_delta128(rows/2, attention.data()+1, actual.data()+1, &p); },
                                         128000/rows);
            std::printf("Gated delta %d rows, %.3f us per head\n", rows, elapsed);
        }
    }
    std::puts("Gated delta state and attention match 20 sequential updates with output guards.");
}

static void check_delta_replay() {
    // Exercise the actual ggml graph layout for both committed and
    // tentative batches, including head broadcasting and empty replay.
    constexpr int width = 128, heads = 4, bank = 12;
    auto options = ggml_threadpool_params_default(1);
    auto pool = ggml_threadpool_new(&options);
    std::mt19937 gen(91);
    for (int tokens : {1, 2, 3, 4, 5, 13, 32, 129}) {
        auto ctx = ggml_init({16u << 20, nullptr, false});
        auto graph = ggml_new_graph_custom(ctx, 8, false);
        auto plan = ggml_graph_plan(graph, 1, pool);
        if (ggml_graph_compute(graph, &plan) != GGML_STATUS_SUCCESS) std::exit(2);
        auto tensor = [&](int a, int b, int c) {
            auto t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, a, b, c);
            for (int64_t j = 0; j < ggml_nelements(t); ++j)
                static_cast<float *>(t->data)[j] = float(int(gen()%601)-300)/2401.f;
            return t;
        };
        auto q = tensor(width, 1, tokens), k = tensor(width, 2, tokens), v = tensor(width, heads, tokens);
        auto g = tensor(1, heads, tokens), beta = tensor(1, heads, tokens);
        auto state = tensor(width, width, heads);
        auto pk = tensor(width, 2, bank), pv = tensor(width, heads, bank), gb = tensor(1, heads, 2*bank);
        auto n_rep = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
        std::vector<float> work(width*(width+2));
        ggml_compute_params params{};
        params.threadpool = pool;
        params.wdata = work.data();
        params.wsize = work.size()*sizeof(float);
        params.nth = 1;
        for (bool keep : {false, true}) {
            for (int n : {-1, 0, 1, 4, bank}) {
                if (keep && n < 0) continue;
                *static_cast<int32_t *>(n_rep->data) = n;
                auto dst = ggml_gated_delta_net_ext(ctx, q, k, v, g, beta, state, n<0 ? nullptr : pk,
                                                   n<0 ? nullptr : pv, n<0 ? nullptr : gb,
                                                   n<0 ? nullptr : n_rep, keep);
                auto out = static_cast<float *>(dst->data);
                const auto count = ggml_nelements(dst);
                ggml_compute_forward_gated_delta_net(&params, dst);
                std::vector<float> ref(out, out+count);
                for (bool pipeline : {false,true}) {
                    std::fill(out, out+count, -734.5f);
                    std::fill(work.begin(), work.end(), -412.5f);
                    if (!llmcpu_delta_run(&params, dst, pipeline)) {
                        std::fprintf(stderr, "Missing gated delta dispatch, replay=%d, keep=%d\n", n, keep);
                        std::exit(2);
                    }
                    compare("Gated delta replay", n, ref, std::vector<float>(out, out+count));
                }
            }
        }
        ggml_free(ctx);
    }
    ggml_threadpool_free(pool);
    std::puts("Both delta kernels match ggml across 72 committed and speculative replay cases each.");
}

static void check_argmax(bool bench) {
    std::mt19937 gen(67);
    auto test = [](int n, const float * a, int expected) {
        int last=-1;
        for (int i=0; i<n; ++i) {
            if (std::isnan(a[i])) { last=-1; break; }
            if (last<0 || a[i]>=a[last]) last=i;
        }
        const int actual=llmcpu_last_max(n,a);
        if (actual!=last) {
            std::fprintf(stderr,"Last maximum mismatch n=%d wanted=%d got=%d\n",n,last,actual);
            std::exit(1);
        }
        int got = llmcpu_unique_max(n, a);
        if (got != expected) {
            std::fprintf(stderr, "Greedy scan mismatch, n=%d expected=%d got=%d\n", n, expected, got);
            std::exit(1);
        }
    };
    test(0, nullptr, -1);
    for (int n = 1; n < 1200; ++n) {
        std::vector<float> buf(n+1);
        float * a = buf.data()+1;
        for (int first : {0, n/2, n-1, int(gen()%n)}) {
            for (int i = 0; i < n; ++i) a[i] = -1.0f-float(gen()%5000);
            a[first] = -0.0f;
            test(n, a, first);
            if (n > 1) {
                const int other = (first+std::max(1,n/3))%n;
                a[other] = 0.0f;
                test(n, a, -1);
                a[other] = std::numeric_limits<float>::quiet_NaN();
                test(n, a, -1);
            }
            a[first] = std::numeric_limits<float>::infinity();
            test(n, a, -1);
        }
    }
    for (int n : {200058, 248320}) {
        std::vector<float> buf(n);
        for (auto & a : buf) a = float(gen()%50000);
        buf[0]=60000.0f;
        test(n,buf.data(),0);
        buf[n/2]=60000.0f;
        test(n,buf.data(),-1);
        buf[n-1]=60000.0f;
        test(n,buf.data(),-1);
        buf[n-1] = 70000.0f;
        test(n, buf.data(), n-1);
        if (bench) {
            auto scalar = [&] { return int(std::max_element(buf.begin(), buf.end())-buf.begin()); };
            auto avx2 = [&] { return llmcpu_unique_max(n, buf.data()); };
            volatile int value;
            const double a = time_it([&] { value = scalar(); }, 50);
            const double b = time_it([&] { value = avx2(); }, 50);
            if (value != n-1) std::exit(1);
            std::printf("V=%d scalar max -> AVX2 unique max %.3f -> %.3f ms (%.2fx)\n", n, a, b, a/b);
        }
    }
    std::puts("Last-index scan matched scalar selection with ties, partial vectors and exceptional inputs.");
    std::puts("Greedy scan found the unique maximum or requested fallback for ties and exceptional inputs.");
}

static void check_masked_pages() {
    if (llmcpu_masked_pages(0,nullptr) || llmcpu_masked_pages(-1,nullptr) ||
        llmcpu_masked_pages(3,nullptr)) std::exit(1);
    for (int pages : {1,2}) for (int shift : {1,7,16,31}) {
        const int n=pages*256;
        std::vector<uint16_t> data(n+shift+1,0xfc00);
        auto * mask=data.data()+shift;
        mask[-1]=mask[n]=0;
        if (!llmcpu_masked_pages(pages,mask)) std::exit(1);
        for (int i=0; i<n; ++i) {
            // Include every possible one-bit error, both signed zeros,
            // both NaN signs, positive infinity, and a large finite bias.
            for (int bit=0; bit<16; ++bit) {
                mask[i]=uint16_t(0xfc00^(1u<<bit));
                if (llmcpu_masked_pages(pages,mask)) std::exit(1);
            }
            for (int word : {0,0x8000,0x7fff,0xffff,0x7c00,0xfbff}) {
                mask[i]=uint16_t(word);
                if (llmcpu_masked_pages(pages,mask)) std::exit(1);
            }
            mask[i]=0xfc00;
        }
    }
    std::printf("AVX2 attention masks, 67,584 single-word perturbations passed.\n");
}

static void check_periods() {
    std::mt19937 rng(928371);
    if (llmcpu_period(0,nullptr)) std::exit(1);
    unsigned tests = 0;
    for (int p=1; p<=128; ++p) {
        // Deliberately end at the allocation boundary. The masked loads
        // must not touch the next row when p is smaller than a vector.
        std::vector<int32_t> rows(4*p);
        auto check=[&] {
            bool same=true,linear=true,valid=true;
            for (int i=0; i<p; ++i) {
                const auto a=rows[i],b=rows[i+p],c=rows[i+2*p],d=rows[i+3*p];
                if (std::min({a,b,c,d})<0) {
                    valid &= a==b && b==c && c==d;
                    continue;
                }
                const int u=b-a, v=c-b, w=d-c;
                valid &= w-v==v-u;
                same &= !(u||v||w);
                linear &= w==v;
            }
            const int expected = !valid || same ? 0 : linear ? 1 : 2;
            if (llmcpu_period(p,rows.data())!=expected) {
                std::fprintf(stderr,"Invalid period classification at width %d, expected %d\n",p,expected);
                std::exit(1);
            }
            ++tests;
        };
        for (int rep=0; rep<32; ++rep) {
            for (int i=0; i<p; ++i) {
                const bool number = rng()%3!=0;
                const int a = number ? 500000 : -1-int(rng()%250000);
                const int b = number && rep%3 ? int(rng()%2001)-1000 : 0;
                const int c = number && rep%3==2 ? int(rng()%2001)-1000 : 0;
                for (int t=0; t<4; ++t) rows[i+p*t]=a+b*t+c*t*t;
            }
            check();
            int32_t & at=rows[rng()%rows.size()];
            at+=1;
            check();
            at=~at;
            check();
            for (int j=0; j<4; ++j) rows[j*p]=j<2 ? -1 : 999999;
            check();
        }
    }
    std::printf("%u AVX2 finite difference checks passed\n",tests);
}

#include "range_forecast.inc"

static void check_series() {
    check_periods();
    check_range_forecast();
    using Tokens = std::vector<int32_t>;
    // Test against two synthetic vocabularies, one with separate digits
    // and one with an atomic encoding for each number up to three digits.
    for (bool split : {true, false}) {
        llmcpu::DecimalTokens table(4000);
        for (int i = 0; i < 10; ++i) table.add(i, i, 1);
        if (!split) {
            for (int i = 0; i < 100; ++i) table.add(100+i, i, 2);
            for (int i = 0; i < 1000; ++i) table.add(1000+i, i, 3);
        }
        auto number = [&](Tokens & ids, int x, int pad) {
            if (split) {
                if (pad == 3 || x >= 100) ids.push_back(x/100);
                if (pad >= 2 || x >= 10) ids.push_back((x/10)%10);
                ids.push_back(x%10);
            } else {
                ids.push_back((pad == 3 || x >= 100 ? 1000 : (pad >= 2 || x >= 10 ? 100 : 0))+x);
            }
        };
        auto row = [&](Tokens & ids, int i) {
            ids.push_back(2222);
            number(ids, i, 1);
            ids.insert(ids.end(), {2223, 2224, 2225});
            number(ids, 40-3*i, 3);
            ids.insert(ids.end(), {2226, 2227});
            number(ids, 33, 1);
            ids.push_back(2228);
        };
        auto make = [&](Tokens & ids,int i) {
            ids.push_back(2400);
            number(ids,i,1);
            ids.push_back(2401);
            number(ids,i*i,1);
            ids.push_back(2402);
            number(ids,80-2*i,3);
            ids.push_back(2403);
        };
        Tokens square,continued;
        for (int i=6; i<10; ++i) make(square,i);
        for (int i=10; i<24; ++i) make(continued,i);
        for (size_t cap=1; cap<=continued.size(); ++cap) {
            const auto draft=table.propose(square.data(),square.size()-1,square.back(),6,cap,true);
            if (draft!=Tokens(continued.begin(),continued.begin()+cap)) {
                std::fprintf(stderr,"Quadratic draft mismatch at %zu tokens (split %d)\n",cap,split);
                std::exit(1);
            }
        }
        Tokens counters,expected_counters;
        for (int i=1; i<=18; ++i) {
            auto & ids=i<=4 ? counters : expected_counters;
            number(ids,i,1);
            ids.push_back(2521);
        }
        if (table.propose(counters.data(),counters.size()-1,counters.back(),6,
                          expected_counters.size(),true)!=expected_counters) std::exit(1);
        // A negative future value stops the guess before the invalid field.
        Tokens descending;
        for (int i=3; i>=0; --i) {
            number(descending,i,1);
            descending.push_back(2490);
        }
        if (!table.propose(descending.data(),descending.size()-1,descending.back(),6,127,true).empty()) std::exit(1);
        Tokens prefix{2229}, expected;
        for (int i = 7; i <= 9; ++i) row(prefix, i);
        row(expected, 10);
        row(expected, 11);
        for (size_t cap = 0; cap <= 64; ++cap) {
            auto result = table.propose(prefix.data(), prefix.size()-1, prefix.back(), 6, cap);
            if (result != Tokens(expected.begin(), expected.begin()+std::min(cap, expected.size()))) {
                std::fprintf(stderr, "Series proposal mismatch, split=%d cap=%zu\n", split, cap);
                std::exit(1);
            }
        }
        // A chat template can separate the source and answer. Only
        // continue after the new row itself confirms the progression.
        Tokens separated{2229};
        for (int i = 6; i <= 9; ++i) row(separated, i);
        separated.insert(separated.end(), {3001, 3002, 3003, 3004, 3005});
        Tokens row10;
        row(row10, 10);
        // first four fields are row marker, 10, 2223, 2224
        const size_t first = split ? 5 : 4;
        separated.insert(separated.end(), row10.begin(), row10.begin()+first);
        auto resumed = table.propose(separated.data(), separated.size()-1, separated.back(), 6, 6);
        if (resumed != Tokens(row10.begin()+first, row10.begin()+first+6)) {
            std::fprintf(stderr, "Series continuation across a boundary failed, split=%d\n", split);
            std::exit(1);
        }
        auto none = [&](const Tokens & t) {
            if (!table.propose(t.data(), t.size()-1, t.back(), 6, 31).empty()) std::exit(1);
        };
        const int32_t token = prefix[3];
        for (int bad : {-1, 4000, 5000}) {
            prefix[3] = bad;
            none(prefix);
        }
        prefix[3] = token+1; // ordinary token changes
        none(prefix);
        prefix[3] = token;
        prefix[2] = 4; // non-constant numeric delta
        none(prefix);
        Tokens invalid;
        for (int i = 0; i < 3; ++i) row(invalid, 8);
        none(invalid);
        invalid.clear();
        for (int i = 0; i < 3; ++i) {
            row(invalid, 7+i);
            invalid.insert(invalid.end(), 12, 1);
        }
        none(invalid);
        Tokens noise(1024, 1);
        none(noise);
        for (int i = 7; i <= 9; ++i) row(noise, i);
        if (table.propose(noise.data(), noise.size()-1, noise.back(), 6, 63) != expected) std::exit(1);
    }
    std::puts("Numeric proposals match split and grouped vocabularies, including 9 to 10 and zero padding.");
}

static void check_splice() {
    using Plan = llmcpu::Splice;
    const std::string lines = "a_values[a] = data[a] + a1 + a\nreturn a_values[a]\n";
    if (Plan::edit("Rename the variable a to node in this function.\n\n"+lines) !=
        "a_values[node] = data[node] + a1 + node\nreturn a_values[node]\n") std::exit(1);
    const std::string text = "the old road ran past the fence and the old road led west.";
    if (Plan::edit("Replace all instances of 'old road' with 'new way'. Change \"west\" to \"east\".\r\n\r\n"+text) !=
        "the new way ran past the fence and the new way led east.") std::exit(1);
    if (Plan::edit("Use only this file\n\n<document>\n"+text+
                   "\n</document>\n\nSubstitute 'old ' with '' and replace 'road' with 'old road'") != text)
        std::exit(1);
    if (Plan::edit("Replace every occurrence of 'old' with 'older'\n\n"+text) !=
        "the older road ran past the fence and the older road led west.") std::exit(1);
    for (std::string cmd : {"Summarize", "Replace 'x' with 'y'", "Change '' to 'a'", "Change 'a' to",
                            "Rename 'a' to 'x' and replace 'a' with 'y'", "replace 'old with 'new'"}) {
        if (!Plan::edit(cmd+"\n\n"+text).empty()) std::exit(1);
    }
    Plan plan;
    plan.prefix = 13;
    for (int i=0; i<500; ++i) plan.candidate.push_back(i);
    Plan::Tokens committed(plan.prefix, 7);
    if (!plan.propose(committed,0,6,255).empty()) std::exit(1);
    if (plan.fallback_limit(plan.prefix+499,511)!=511) std::exit(1);
    auto bounded=plan;
    bounded.instruction="Continue items 5 through 100, but skip item 37.";
    for (size_t limit : {0,1,7,15,31,127,511}) {
        if (bounded.fallback_limit(0,limit)!=limit) std::exit(1);
        for (size_t offset=0; offset<1024; ++offset) {
            const size_t allowed=offset<499 ? std::min<size_t>(31,499-offset) : offset<503 ? 7 : 31;
            if (bounded.fallback_limit(bounded.prefix+offset,limit)!=std::min(limit,allowed))
                std::exit(1);
        }
    }
    // A newly aligned continuation can still receive the full budget.
    bounded.candidate.resize(900,23);
    auto past=committed;
    past.insert(past.end(),bounded.candidate.begin(),bounded.candidate.begin()+32);
    const auto resumed=bounded.propose(past,32,6,511);
    if (resumed.size()!=511 || resumed.front()!=33 || resumed.back()!=23) std::exit(1);
    for (size_t i=0; i<500; ++i) {
        if (i) {
            const auto proposal = plan.propose(committed,int(i),6,255);
            const size_t len = std::min<size_t>(499-i, i >= 15 ? 255 : 31);
            if (proposal.size() != len || !std::equal(proposal.begin(),proposal.end(),plan.candidate.begin()+i+1))
                std::exit(1);
        }
        committed.push_back(int(i));
    }
    // Check a complete two-page proposal at several offsets in the source.
    auto longer=plan;
    for (int i=500; i<1400; ++i) longer.candidate.push_back(i);
    for (int end : {16,63,488}) {
        const auto cut=committed.begin()+plan.prefix+end;
        const auto full=longer.propose({committed.begin(),cut},end,6,511);
        if (full.size()!=511 || full.front()!=end+1 || full.back()!=end+511) std::exit(1);
    }
    // Resynchronize after unexpected text only on an unambiguous suffix.
    committed.resize(plan.prefix);
    committed.push_back(-100);
    for (int i=60; i<65; ++i) committed.push_back(i);
    if (plan.propose(committed,65,6,255).size() != 24 || !plan.propose(committed,65,7,255).empty())
        std::exit(1);
    for (int i=60; i<67; ++i) plan.candidate.push_back(i);
    if (!plan.propose(committed,65,6,255).empty()) std::exit(1);
    std::puts("Bounded, nonrecursive splice candidates and suffix realignment passed.");
}

#include "consensus.inc"
#include "proposals.inc"
#include "lookup_budget.inc"
#include "simple_kv.inc"
#include "expert_reads.inc"
#include "read_router.inc"
#include "raw_demand.inc"

static void check_suffix() {
    // A brute-force, oldest-to-newest oracle, including matches at index
    // zero, overlapping runs, ties, no match, and incomplete SIMD vectors.
    std::mt19937 random(41);
    for (size_t n = 0; n < 150; ++n) {
        for (unsigned alphabet : {1, 2, 5, 19, 256}) {
            std::vector<int32_t> ids(n);
            for (auto & id : ids) id = int32_t(random() % alphabet) - 1;
            for (int last = -2; last < 6; ++last) {
                size_t end = 0;
                for (size_t j = 0; j < n; ++j) if (ids[j] == last) end = j + 1;
                if (llmcpu_previous(ids.data(), n, last) != end) {
                    std::fprintf(stderr, "Reverse search mismatch, n=%zu\n", n);
                    std::exit(1);
                }
                for (size_t minimum : {1, 4, 8, 36}) {
                    const size_t limit = random() % (n%2 ? 512 : 32);
                    size_t best = 0, start = 0, count = 0;
                    for (size_t j = 0; limit && j+1 < n; ++j) {
                        if (ids[j] != last) continue;
                        size_t length = 1;
                        const size_t cap = std::max<size_t>(minimum+(limit>31 ? limit/2 : 0),32);
                        while (length <= j && length < cap
                               && ids[j-length] == ids[n-length])
                            ++length;
                        if (length >= minimum && length >= best) {
                            start = j+1;
                            best = length;
                            count = std::min({limit, 1+2*(best-minimum), n-start});
                        }
                    }
                    auto match = llmcpu::continuation(ids.data(), n, last, minimum, limit);
                    if (match.start != start || match.count != count) {
                        std::fprintf(stderr, "Suffix mismatch, n=%zu, alphabet=%u\n", n, alphabet);
                        std::exit(1);
                    }
                    const auto resumed = llmcpu::resume_after_edit(ids.data(), n, last, match, minimum, limit);
                    if (resumed.start > n || resumed.count > std::min(limit,n-resumed.start) ||
                        (match.count >= 3 && (match.start != resumed.start || match.count != resumed.count)))
                        std::exit(1);
                    const auto edit = llmcpu::edit_proposals(ids.data(), n, match, limit);
                    if (edit.size() > limit || (!match.count && !edit.empty())) std::exit(1);
                    for (auto id : edit)
                        if (std::find(ids.begin(), ids.end(), id) == ids.end()) std::exit(1);
                }
            }
        }
    }
    // The previous 32-token cap made all longer limits equivalent for
    // exact copies. Check the whole proposal and the short-match ramp.
    for (size_t limit : {31u,63u,127u,255u,511u}) {
        std::vector<int32_t> ids(640);
        for (size_t i=0; i<ids.size(); ++i) ids[i] = int32_t(i);
        for (int i=0; i<5; ++i) ids.push_back(i);
        for (int last=5; last<=300; ++last) {
            const auto match = llmcpu::continuation(ids.data(),ids.size(),last,6,limit);
            const size_t expected = std::min(limit,size_t(1+2*(last-5)));
            if (match.start != size_t(last+1) || match.count != expected) std::exit(1);
            ids.push_back(last);
        }
    }
    // Resume immediately after a change as well as one to five tokens
    // later. A longer change needs a verified two-token tail.
    for (int tail=0; tail<6; ++tail) {
        std::vector<int32_t> ids;
        for (int i=0; i<80; ++i) ids.push_back(i);
        const int base = int(ids.size());
        for (int i=8; i<18+tail; ++i) ids.push_back(i == 18 ? -47 : i);
        const int sample = tail ? 18+tail : -47;
        auto match = llmcpu::resume_after_edit(ids.data(), ids.size(), sample, {}, 6, 31);
        if (match.start != size_t(19+tail) || match.count != 12) std::exit(1);
        if (tail >= 2) {
            ids[base+11] = -33;
            auto wider = llmcpu::resume_after_edit(ids.data(), ids.size(), sample, {}, 6, 31);
            if (tail == 2 ? wider.count != 0 : (wider.start != size_t(19+tail) || wider.count != 12))
                std::exit(1);
        }
    }
    // Two consistent edits can inform later proposals in the same
    // request. A lone edit or a conflicting example cannot.
    for (int test=0; test<4; ++test) {
        std::vector<int32_t> source(64);
        for (int i=0; i<64; ++i) source[i] = i+100;
        for (int i : {4, 14, 24, 35, 46}) source[i] = 5;
        auto ids = source;
        ids.push_back(-20);
        const size_t base = ids.size();
        ids.insert(ids.end(), source.begin(), source.begin()+31);
        ids[base+4] = 77;
        if (test > 0) ids[base+14] = 77;
        if (test == 2) ids[base+24] = 78;
        if (test == 3) ids[base+24] = 77;
        auto proposal = llmcpu::edit_proposals(ids.data(), ids.size(), {32, 6}, 20);
        const int32_t expected = test == 3 ? 77 : 5;
        if (proposal.size() != size_t(test == 3 ? 20 : 6) || proposal[3] != expected ||
            (test == 3 && proposal[14] != expected)) {
            std::fprintf(stderr, "Edit proposal mismatch for case %d\n", test);
            std::exit(1);
        }
    }
    // Repeated phrase edits with different source and target lengths.
    // The trailing match ends at a separate, just-sampled token.
    for (size_t source_len : {1, 2, 5}) {
        for (size_t dest_len : {0, 1, 2, 5}) {
            using Tokens = std::vector<int32_t>;
            Tokens before, after;
            for (int row = 0; row < 5; ++row) {
                for (int i = 0; i < 9; ++i) {
                    before.push_back(500 + row*10 + i);
                    after.push_back(500 + row*10 + i);
                }
                for (size_t i=0; i<source_len; ++i) before.push_back(10+int(i));
                for (size_t i=0; i<dest_len; ++i) after.push_back(20+int(i));
            }
            Tokens ids = before;
            ids.push_back(-100);
            size_t src = 3*(9+source_len)+6, dst = 3*(9+dest_len)+6;
            ids.insert(ids.end(), after.begin(), after.begin()+dst-1);
            auto draft = llmcpu::edit_proposals(ids.data(), ids.size(), {src, 4}, 11);
            if (draft != Tokens(after.begin()+dst, after.begin()+dst+11)) {
                std::fprintf(stderr, "Span edit mismatch for %zu -> %zu tokens\n", source_len, dest_len);
                std::exit(1);
            }
        }
    }
    std::puts("AVX2 reverse search, suffix proposals and variable-length edits passed.");
}

int bandwidth(int argc, char ** argv);
int cache_latency(int argc, char ** argv);
int kernel_cache(int argc, char ** argv);
int transport();
int features();

extern "C" void llmcpu_barrier(volatile void *, volatile void *, volatile void *, unsigned);

static int check_barrier() {
    // Start near wraparound. Mask off a nonzero graph number and reuse
    // the same counters for different participant counts.
    alignas(64) uint32_t arrivals = 0;
    alignas(64) uint32_t generation = UINT32_MAX - 500;
    alignas(64) uint32_t graph = 0;
    constexpr unsigned rounds = 4000;
    std::atomic<int> data[24]{};
    std::atomic<bool> failed{false};
    for (unsigned n : {1u, 2u, 3u, 8u, 12u, 24u, 4u, 1u}) {
        if (n > std::max(2u, std::thread::hardware_concurrency())) continue;
        const auto start = generation;
        graph = (0x9721u << 16) | n;
        std::vector<std::thread> threads;
        auto worker = [&](unsigned rank) {
            for (unsigned round=0; round<rounds; ++round) {
                data[rank].store(int(100*round + rank), std::memory_order_relaxed);
                llmcpu_barrier(&graph, &arrivals, &generation, 0xffff);
                for (unsigned id=0; id<n; ++id) {
                    if (data[id].load(std::memory_order_relaxed) != int(100*round + id)) failed.store(true);
                }
                llmcpu_barrier(&graph, &arrivals, &generation, 0xffff);
            }
        };
        for (unsigned i=1; i<n; ++i) threads.emplace_back(worker, i);
        worker(0);
        for (auto & t : threads) t.join();
        if (failed.load() || arrivals || generation != start+(n == 1 ? 0 : 2*rounds)) {
            std::fprintf(stderr, "Barrier failed with %u participants\n", n);
            return 1;
        }
        std::printf("Verified %u shared-data rounds with %u workers\n", rounds, n);
    }
    return 0;
}

static void check_screen_scores() {
    std::mt19937 random(82631);
    for (int k : {256, 2048, 2304, 5120, 8192}) for (int trial=0; trial<50; ++trial) {
        std::vector<uint8_t> packed(k/8 + 3);
        std::vector<int8_t> t(k + 1);
        for (auto & b : packed) b = trial == 0 ? 0 : trial <= 2 ? 255 : uint8_t(random());
        int reference = 0;
        for (int j=0; j<k; ++j) {
            t[1+j] = trial == 1 ? -128 : trial == 2 ? 127 : int8_t(random());
            if (packed[3+32*(j/256)+j%32] & (1 << (j/32%8))) reference += t[1+j];
        }
        if (llmcpu_sign_dot(k/256,packed.data()+3,t.data()+1) != reference)
            { std::fprintf(stderr,"Residual sign dot mismatch at %d\n",k); std::exit(1); }
    }
    for (int format : {0,2,3,4,5}) for (int blocks : {1, 2, 7, 64, 72, 160, 256}) {
        const bool lattice=format==5;
        const int bits = format && !lattice ? format : 2;
        constexpr int tiles = 5;
        const bool mixed = format==0, affine=format==2 || lattice;
        const int bias=bits==4 ? 8 : affine ? 2 : 4, bytes=mixed ? 72 : bits*32;
        struct alignas(64) Input { int8_t q[32]; int32_t bias; float d; int16_t table[8]; };
        std::vector<Input> x(blocks);
        std::vector<uint8_t> w(3+tiles*blocks*(bytes+16), 0);
        std::vector<float> ref(tiles*8+2, 19.25f), y = ref;
        for (int b=0; b<blocks; ++b) {
            x[b].bias = 0;
            x[b].d = (int(random()%500)-250)/4217.f;
            for (int i=0; i<32; ++i) {
                x[b].q[i] = int8_t(i == 0 ? -128 : i == 16 ? 127 : random());
                if (lattice && b<2) x[b].q[i]=int8_t(b ? 127 : -128);
                x[b].bias -= int(x[b].q[i])*(affine ? 1 : bias);
            }
            if (lattice) llmcpu::lattice_corrections(x[b].q,x[b].table);
        }
        for (int t=0; t<tiles; ++t) {
            auto * p = w.data()+3+t*blocks*(bytes+16);
            for (int row=0; row<8; ++row) {
                float score = 0;
                for (int b=0; b<blocks; ++b) {
                    int dot = 0;
                    const ggml_fp16_t scale = (ggml_fp16_t)((random()&0x8000) | (0x2100+random()%0x1800));
                    std::memcpy(p+blocks*bytes+16*b+2*row, &scale, 2);
                    for (int k=0; k<32; ++k) {
                        int code = row == 0 ? 0 : row == 1 ? 2*bias-1 : int(random()%(2*bias));
                        auto * stripe=p+bytes*b+4*row+k%4;
                        if (affine) stripe[k/16*32] |= uint8_t(code<<(2*(k/4%4)));
                        else if (mixed && k>=8) {
                            code &= ~1;
                            if (k<12) stripe[0] |= uint8_t((code/2)<<6);
                            else if (k<28) stripe[32] |= uint8_t((code/2)<<(2*(k/4-3)));
                            else p[bytes*b+64+row] |= uint8_t((code/2)<<(2*(k%4)));
                        } else if (bits==4) stripe[(k%16)/4*32] |= uint8_t(code << (k < 16 ? 0 : 4));
                        else if (k<24) stripe[k/8*32] |= uint8_t(code << (k/4%2 ? 3 : 0));
                        else {
                            stripe[(k/4-6)*32] |= uint8_t((code&6)<<5);
                            stripe[64] |= uint8_t((code&1)<<(k/4));
                        }
                        const int parity = ((int(scale)&7)>>(k/8))&1;
                        dot += (lattice ? 4*code+2*parity-7 :
                                affine ? 16*code-16-(int(scale)&15) : code-bias)*x[b].q[k];
                    }
                    const float d = ggml_fp16_to_fp32(scale)*x[b].d;
                    score = std::fma(d, float(dot), score);
                }
                ref[1+t*8+row] = score;
            }
        }
        (bits==4 ? llmcpu_screen8 : mixed ? llmcpu_screen_mixed : lattice ? llmcpu_lattice2 : affine ? llmcpu_screen2 : llmcpu_screen3)(blocks, y.data()+1, w.data()+3, x.data(), tiles);
        compare("bounded vocabulary screen", blocks, ref, y);
        if (affine) {
            std::vector<float> axis(32*blocks+1);
            std::vector<ggml_fp16_t> factors(tiles*8+1);
            double dot=0, total=0;
            for (int j=0; j<32*blocks; ++j) {
                axis[j+1]=(int(random()%65536)-32768)/32768.f;
                const double v=double(x[j/32].d)*x[j/32].q[j%32]*axis[j+1];
                dot+=v;
                total+=std::abs(v);
            }
            const float projection=llmcpu_axis_dot(blocks,x.data(),axis.data()+1);
            if (!(std::abs(projection-dot) <= 0x1p-23*total)) std::exit(2);
            for (int i=1;i<=8*tiles;++i) {
                factors[i]=ggml_fp16_t((random()&0x8000)|(random()%0x7c00));
                ref[i]=std::fma(projection,ggml_fp16_to_fp32(factors[i]),ref[i]);
            }
            llmcpu_axis_add(tiles,y.data()+1,factors.data()+1,&projection);
            compare("rank-one vocabulary correction",blocks,ref,y);
        }
        if (bits == 3) {
            // Two independently scaled inputs, an odd pitch, unaligned
            // outputs and untouched sentinels between score columns.
            constexpr int pitch = 8*tiles+5;
            std::vector<float> paired(2*pitch, -3.625f), both = paired;
            std::vector<Input> pair(256+blocks);
            for (int b=0; b<blocks; ++b) {
                pair[b] = x[b];
                auto & z = pair[b+256];
                z.d = (int(random()%500)-250)/3218.f;
                z.bias = 0;
                for (auto & q : z.q) {
                    q = int8_t(random());
                    z.bias -= int(q)*4;
                }
            }
            std::copy(ref.begin()+1,ref.end()-1,both.begin()+1);
            llmcpu_screen3(blocks,both.data()+1+pitch,w.data()+3,pair.data()+256,tiles);
            llmcpu_screen3_pair(blocks,paired.data()+1,w.data()+3,pair.data(),tiles,pitch*sizeof(float));
            compare("paired vocabulary screen",blocks,both,paired);
            pair.resize(3*256+blocks);
            both.resize(4*pitch, -3.625f);
            for (int col=2;col<4;++col) {
                auto * in=pair.data()+256*col;
                for (int b=0;b<blocks;++b) {
                    in[b].d=(int(random()%4096)-2048)/22041.f;
                    in[b].bias=0;
                    for (auto & q : in[b].q) {
                        q=int8_t(random());
                        in[b].bias-=4*int(q);
                    }
                }
                llmcpu_screen3(blocks,both.data()+1+col*pitch,w.data()+3,in,tiles);
            }
            std::vector<float> four(4*pitch,-3.625f);
            llmcpu_screen3_quad(blocks,four.data()+1,w.data()+3,pair.data(),tiles,pitch*sizeof(float));
            compare("four-column vocabulary screen",blocks,both,four);

            if (blocks>=64) {
                // Cross strip boundaries and leave unaligned sentinels
                // between columns. Compare all tails to separate dots.
                const int groups=1+262144/(112*blocks);
                const int stride=groups*8+9;
                std::vector<uint8_t> codes(3+groups*112*blocks);
                for (int j=0; j<groups; ++j)
                    std::memcpy(codes.data()+3+j*112*blocks,w.data()+3+(j%tiles)*112*blocks,112*blocks);
                pair.resize(16*256);
                for (int col=4; col<16; ++col) for (int b=0; b<blocks; ++b) {
                    auto & z=pair[col*256+b];
                    z.d=(int(random()%4096)-2048)/41092.f;
                    z.bias=0;
                    for (auto & q : z.q) {
                        q=int8_t(random());
                        z.bias-=4*int(q);
                    }
                }
                for (int count=1; count<=16; ++count) {
                    std::vector<float> target(stride*count,-7.125f), measured=target;
                    for (int j=0; j<count; ++j)
                        llmcpu_screen3(blocks,&target[1+j*stride],codes.data()+3,&pair[j*256],groups);
                    int visited=0;
                    llmcpu::ScreenRows::strips<16>(8,8+groups*8,blocks,count,[&](int lo,int hi,int start,int width) {
                        if (lo<8 || lo>=hi || hi>8+groups*8 || (hi-lo)*14*blocks>262144 ||
                            start+width>count || lo%8 || hi%8) std::exit(1);
                        visited+=(hi-lo)*width;
                        auto * out=&measured[1+start*stride+lo-8];
                        const auto * src=&codes[3+(lo-8)*14*blocks];
                        const auto * in=&pair[start*256];
                        const int length=(hi-lo)/8;
                        if (width==4) llmcpu_screen3_quad(blocks,out,src,in,length,stride*sizeof(float));
                        else if (width==2) llmcpu_screen3_pair(blocks,out,src,in,length,stride*sizeof(float));
                        else if (width==1) llmcpu_screen3(blocks,out,src,in,length);
                        else std::exit(1);
                    });
                    if (visited!=groups*8*count) std::exit(1);
                    compare("blocked vocabulary screen",blocks,target,measured);
                }
            }
        }
    }
    std::puts("VNNI vocabulary scores match scalar sign, mixed, two-, three- and four-bit dots, rank-one corrections and two or four columns through width 8192.");
}

static void check_draft_scores() {
    std::mt19937 random(271828);
    for (int rank : {32, 64, 128, 256, 384, 512, 768, 1024}) {
        // The unaligned pointers and sentinels exercise the public ABI.
        constexpr int groups = 7;
        std::vector<unsigned char> input(rank+2), rows(3+groups*(rank*8+64));
        std::vector<float> out(2+groups*8, -1.5f), expected = out;
        for (int i=0; i<rank; ++i) input[1+i] = (unsigned char) random();
        input[1] = 0;
        input[rank] = 255;
        for (int g=0; g<groups; ++g) {
            auto * p = rows.data()+3+g*(rank*8+64);
            for (int j=0; j<8; ++j) {
                int32_t sum=0, bias=0;
                for (int k=0; k<rank; ++k) {
                    const int w = j == 0 ? -127 : j == 1 ? 127 : int(random()%255)-127;
                    p[k/32*256+j*32+k%32] = (unsigned char) w;
                    sum += (int(input[1+k])-128)*w;
                    bias -= 128*w;
                }
                const float factor = float(1+random()%120) / 129.f;
                std::memcpy(p+rank*8+4*j, &bias, 4);
                std::memcpy(p+rank*8+32+4*j, &factor, 4);
                expected[1+g*8+j] = float(sum)*factor;
            }
        }
        llmcpu_sketch8(rank, out.data()+1, rows.data()+3, input.data()+1, groups);
        compare("int8 shortlist", rank, expected, out);
    }
    std::puts("Draft search scores match the centered scalar dot product for ranks 32 to 1024.");
}

static void check_matrix_plans() {
    std::mt19937 gen(123978);
    for (int workers=1; workers<=64; ++workers) {
        for (int splits=1; splits<=workers; ++splits) {
            for (int heads : {1,3,8,16,31,40,128}) {
                std::vector<int> covered(splits);
                for (int i=0; i<workers; ++i) {
                    const auto v = llmcpu_kv_partition(heads, splits, workers, i);
                    if (v.chunk < 0 || v.chunk >= splits || v.first_head != covered[v.chunk]
                            || v.end_head < v.first_head || v.end_head > heads) std::exit(2);
                    covered[v.chunk] = int(v.end_head);
                }
                for (int end : covered) if (end != heads) std::exit(2);
            }
        }
    }
    std::puts("Verification workers cover every head in the original KV partitions.");
    for (int n : {8,31,32,63,127,128,129,256,511,512}) {
        for (int w : {256,512,2048,4096,8192}) {
            const int rows=w == 8192 ? 260 : 2048;
            const auto * s=llmcpu::q8_by_shape(w,rows,n);
            const bool enabled = w != 256 && n >= ((w == 512 || w == 8192) ? 32 : 128);
            if (bool(s) != enabled) std::exit(2);
            if (!s) continue;
            if (s->rows != (w == 8192 ? (n <= 128 ? 32 : 64) : w == 512 ? 64 : 128))
                std::exit(2);
            llmcpu::MatrixPlan plan(rows,n,8,s->rows,s->tokens,24,s->tail);
            std::vector<int> next((rows+7)/8);
            for (int j=0; j<plan.jobs; ++j) {
                auto r=plan[j];
                if (r.row%8 || r.rows%4 || r.row+r.rows > rows || r.col+r.cols > n ||
                    r.cols <= 0 || r.rows <= 0 || r.cols > s->tokens || r.rows > s->rows)
                    std::exit(2);
                for (int row=r.row; row<r.row+r.rows; row+=8) {
                    if (next[row/8] != r.col) std::exit(2);
                    next[row/8]+=r.cols;
                }
            }
            for (int end : next) if (end != n) std::exit(2);
        }
    }
    for (int trial=0; trial<1200; ++trial) {
        const int m=64*(2+int(gen()%61)), n=1+int(gen()%2100);
        const int step=16<<(trial%3), workers=1+int(gen()%32);
        llmcpu::InputPlan plan(m,n,step);
        std::vector<int> last(m/step);
        auto visit=[&](int row,int rows,int first,int end) {
            if (row<0 || row%step || rows<step || rows>64 || rows%step || row+rows>m ||
                    first%32 || end!=std::min(n,first+32) || first>=end) std::exit(2);
            for (int i=row; i<row+rows; i+=step) {
                if (last[i/step]!=first) std::exit(2);
                last[i/step]=end;
            }
        };
        for (int i=0; i<workers; ++i) plan.visit(i,1,visit);
        for (int j=workers; j<plan.jobs;) {
            const int take=gen()%2 ? 1 : 64/step;
            plan.visit(j,take,visit);
            j+=take;
        }
        for (int end:last) if (end!=n) std::exit(2);
    }
    std::puts("Input panel queues cover 1200 randomized shapes with unequal worker claims.");
    for (int trial=0; trial<2400; ++trial) {
        const int unit=trial%2 ? 8 : 24;
        const int m=8*(1+int(gen()%370)), n=1+int(gen()%600);
        const int limit=unit*(1+int(gen()%8)), band=4*(1+int(gen()%64));
        const int workers=1+int(gen()%32), tail=int(gen()%17);
        llmcpu::MatrixPlan p(m,n,unit,limit,band,workers,tail);
        std::vector<int> next((m+unit-1)/unit);
        for (int j=0; j<p.jobs; ++j) {
            auto r=p[j];
            if (r.row%unit || r.col%4 || r.rows < 1 || r.cols < 1 || r.rows > limit || r.cols > band ||
                r.row+r.rows > m || r.col+r.cols > n || (r.row+r.rows < m && r.rows%unit) ||
                (r.col+r.cols < n && r.cols%4)) std::exit(2);
            for (int i=r.row; i<r.row+r.rows; i+=unit) {
                if (next[i/unit]!=r.col) std::exit(2);
                next[i/unit]+=r.cols;
            }
        }
        for (int end : next) if (end!=n) std::exit(2);
    }
    std::puts("Two-dimensional tiles cover all rows and tokens exactly once in 2400 randomized plans.");
}

#include "q8_avx2.inc"
#include "matrix_probe.inc"
#include "depth.inc"
#include "controller.inc"
#include "structured_rows.inc"
#include "legal.inc"
#include "conv.inc"
#include "rms.inc"
#include "grouped_attention.inc"
#include "paired_attention.inc"
#include "cache_attention.inc"
#include "hyper.inc"
#include "recent.inc"
#include "q40raw.inc"
#include "q40.inc"
#include "avx2q4.inc"
#include "q4raw.inc"
#include "quant_q8k.inc"
#include "rows_512.inc"
#include "mxfp4.inc"
#include "mxgraph.inc"
#include "mxrows.inc"
#include "topk.inc"
#include "qsa.inc"
#include "expert_pipe.inc"
#include "screen_rows.inc"

extern "C" bool llmcpu_use_bf16();

int main(int argc, char ** argv) {
    if (argc == 2 && !std::strcmp(argv[1], "--q8-one")) {
        ggml_cpu_init();
        check_q8_one();
        return 0;
    }
    if (argc == 2 && !std::strcmp(argv[1], "--q8-avx2")) {
        ggml_cpu_init();
        check_q8_avx2();
        return 0;
    }
    if (argc == 2 && !std::strcmp(argv[1], "--q8k-quant")) {
        ggml_cpu_init();
        check_q8k_quant();
        bench_q8k_quant();
        return 0;
    }
    if (argc == 2 && !std::strcmp(argv[1], "--raw-q5")) {
        ggml_cpu_init();
        check_raw_q5();
        return 0;
    }
    if (argc == 2 && !std::strcmp(argv[1], "--raw-q4")) {
        ggml_cpu_init();
        check_raw_q4();
        check_fold4();
        return 0;
    }
    if (argc == 2 && !std::strcmp(argv[1], "--fold5")) {
        ggml_cpu_init();
        check_fold5();
        if (!llmcpu_use_fold5()) std::puts("Q5_K tiled dispatch disabled.");
        return 0;
    }
    if (argc == 2 && !std::strcmp(argv[1], "--fold6")) {
        ggml_cpu_init();
        check_fold6();
        return 0;
    }
    if (argc == 2 && !std::strcmp(argv[1], "--mxgraph")) {
        ggml_cpu_init();
        check_mxgraph();
        return 0;
    }
    // The main suite exercises opt-in kernels directly and expects
    // optimized layout and model dispatch to be available.
    const char * stock = std::getenv("LLMCPU_STOCK");
    if (argc == 2 && !std::strcmp(argv[1], "--stock")) {
        if (!stock || std::strcmp(stock, "1")) {
            std::fprintf(stderr,"Set LLMCPU_STOCK=1 before using --stock.\n");
            return 2;
        }
        ggml_cpu_init();
        if (llmcpu_use_f32() || llmcpu_use_bf16() || llmcpu_use_routed() ||
            llmcpu_use_route3() || llmcpu_use_route4() || llmcpu_use_fold6() || llmcpu_use_fold4() || llmcpu_use_fold5() ||
            llmcpu_use_pairs(GGML_TYPE_Q4_K,256,144,16,4) ||
            llmcpu_use_pairs(GGML_TYPE_Q5_K,256,176,16,4) ||
            llmcpu_use_pairs(GGML_TYPE_Q6_K,256,210,16,4) ||
            llmcpu_use_pairs(GGML_TYPE_Q8_0,64,68,16,4) ||
            llmcpu_use_pairs(GGML_TYPE_Q5_0,64,44,16,4) ||
            llmcpu_use_pairs(GGML_TYPE_MXFP4,64,34,16,4) || llmcpu_mx_route_kernel(2)) return 2;
        if (!llmcpu_vnni()) check_q8_avx2();
        check_q8k_quant();
        check_avx2_q4();
        check_mxfp4();
        check_mxgraph();
        check_controller(false);
        std::puts("Stock dispatch and single-column replay references passed.");
        return 0;
    }
    if (argc == 1 && stock && !std::strcmp(stock, "1")) {
        std::fprintf(stderr,"Use --stock to check stock dispatch, or unset LLMCPU_STOCK for the full kernel suite.\n");
        return 2;
    }
    // Keep the last completed check visible when a kernel faults in CI.
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc == 2 && !std::strcmp(argv[1], "--expert-pipe")) {
        if (!llmcpu_vnni()) return 2;
        ggml_cpu_init();
        check_expert_pipe();
        return 0;
    }
    if (argc == 2 && !std::strcmp(argv[1], "--draft")) {
        check_consensus();
        check_series();
        check_draft_window();
        return 0;
    }
    if (argc == 2 && !std::strcmp(argv[1], "--q8-inputs")) {
        ggml_cpu_init();
        check_q8_inputs();
        return 0;
    }
    if (argc == 2 && !std::strcmp(argv[1], "--raw-q50")) {
        ggml_cpu_init();
        check_q50raw();
        return 0;
    }
#ifdef LLMCPU_SGEMM
    if (argc == 2 && !std::strcmp(argv[1], "--q50-prompt256")) {
        ggml_cpu_init();
        check_q50_prompt256();
        return 0;
    }
    if (argc == 2 && !std::strcmp(argv[1], "--q40-prompt256")) {
        ggml_cpu_init();
        check_q40_prompt256();
        return 0;
    }
#endif
    if (argc == 2 && !std::strcmp(argv[1], "--raw-q40")) {
        ggml_cpu_init();
        check_q40raw();
        return 0;
    }
    if (argc == 2 && !std::strcmp(argv[1], "--q40")) {
        if (!llmcpu_vnni()) return 2;
        ggml_cpu_init();
        check_q40(true);
        return 0;
    }
    if (argc == 2 && !std::strcmp(argv[1], "--lists")) {
        check_screen_lists(true);
        return 0;
    }
    if (argc == 2 && !std::strcmp(argv[1], "--qsa")) {
        ggml_cpu_init();
        check_qsa(true);
        return 0;
    }
    if (argc == 2 && !std::strcmp(argv[1], "--top-k")) {
        ggml_cpu_init();
        check_top_rows(true);
        check_top_graphs();
        return 0;
    }
    if (argc == 2 && !std::strcmp(argv[1], "--argmax")) {
        check_argmax(false);
        return 0;
    }
    if (argc == 2 && !std::strcmp(argv[1], "--recent")) {
        check_recent_pages();
        return 0;
    }
    if (argc == 2 && !std::strcmp(argv[1], "--sigmoid")) {
        ggml_cpu_init();
        check_hyper(true);
        return 0;
    }
    if (argc == 2 && !std::strcmp(argv[1], "--qsa-cache")) {
        ggml_cpu_init();
        check_cache_attention(true);
        return 0;
    }
    if (argc == 2 && !std::strcmp(argv[1], "--kv")) {
        ggml_cpu_init();
        check_masked_pages();
        check_grouped_graphs();
        check_grouped_kv(true);
        return 0;
    }
    if (argc == 2 && !std::strcmp(argv[1], "--gate")) {
        ggml_cpu_init();
        check_gate(true);
        return 0;
    }
    if (argc == 2 && !std::strcmp(argv[1], "--delta")) {
        ggml_cpu_init();
        check_delta_replay();
        return 0;
    }
    if (argc > 1 && !std::strcmp(argv[1], "--panel-worker")) return check_panel_worker(argc,argv);
    if (argc > 1 && !std::strcmp(argv[1], "--bench-panels")) return bench_panel_cost(argc,argv);
    if (argc > 1 && !std::strcmp(argv[1], "--bench-records")) return bench_record_layouts(argc,argv);
    if (argc == 2 && !std::strcmp(argv[1], "--bf12")) {
        ggml_cpu_init();
        check_dense_layout(true,true);
        return 0;
    }
    if (argc == 2 && !std::strcmp(argv[1], "--transpose")) {
        if (!llmcpu_vnni()) return 2;
        ggml_cpu_init();
        for (int blocks : {1,2,3,8,16,36,64,72,128,160,256})
            for (int rows : {4,16,36,128})
                for (int tokens=2; tokens<=8; ++tokens) check_rows<block_q8_0>(blocks,rows,tokens,false);
        for (int blocks : {36,64,128,256})
            for (int rows : {12,20,28,68}) check_rows<block_q8_0>(blocks,rows,4,false);
        for (int blocks : {48,49,60,61,72,73,95,96,97,108,109,127,129,192,255})
            for (int count=3; count<=8; ++count)
                check_rows<block_q8_0>(blocks,36,count,false);
        std::puts("Q8 transposes, including two rows and K slices, match stock dots and row guards.");
        return 0;
    }
    if (argc == 2 && !std::strcmp(argv[1], "--records")) {
        if (!llmcpu_vnni()) return 2;
        ggml_cpu_init();
        for (int blocks : {1, 2, 3, 9, 12, 20, 24, 68, 129})
            for (int tiles : {1, 2, 7, 16})
                for (int pattern = 0; pattern < 3; ++pattern)
                    exercise(blocks,tiles,pattern,false);
        check_screen_scores();
        std::puts("Q4_K record bytes, source, guards and 108 matrix products match.");
        return 0;
    }
    if (argc == 2 && !std::strcmp(argv[1], "--grammar")) {
        ggml_cpu_init();
        if (!llmcpu_vnni()) return 2;
        check_legal_choices();
        check_structured_rows();
        return 0;
    }
    if (argc == 2 && !std::strcmp(argv[1], "--depth")) {
        ggml_cpu_init();
        check_depth(true);
        check_controller(true);
        check_conv(true);
        check_rms(true);
        return 0;
    }
    if (argc > 1 && (!std::strcmp(argv[1], "--matrix-probe") || !std::strcmp(argv[1], "--expert-probe")))
        return matrix_probe(argc,argv);
    if (argc == 2 && !std::strcmp(argv[1], "--panels")) {
        if (!llmcpu_vnni()) return 2;
        ggml_cpu_init();
        for (int k : {36, 64, 72, 128, 160}) for (int n : {4, 8, 16, 32})
            check_prompt_panel(k, 64, n, true);
        for (int k : {36, 72}) for (int n : {4, 8, 12, 16, 24, 32}) {
            check_prompt_routes<block_q5_0>(k, 64, n, true);
            check_prompt_routes<block_q8_0>(k, 64, n, true);
        }
        return 0;
    }
    if (argc == 2 && !std::strcmp(argv[1], "--features")) return features();
    if (argc == 2 && !std::strcmp(argv[1], "--transport")) return transport();
    if (argc == 2 && !std::strcmp(argv[1], "--sync")) return check_barrier();
    if (argc > 1 && !std::strcmp(argv[1], "--bandwidth")) return bandwidth(argc, argv);
    if (argc > 1 && !std::strcmp(argv[1], "--kernel-cache")) return kernel_cache(argc, argv);
    if (argc > 1 && !std::strcmp(argv[1], "--cache")) return cache_latency(argc, argv);
    if (argc > 2 || (argc == 2 && std::strcmp(argv[1], "--bench"))) return 2;
    ggml_log_set([](ggml_log_level level, const char * text, void *) {
        if (level >= GGML_LOG_LEVEL_WARN) std::fputs(text, stderr);
    }, nullptr);
    for (size_t stride : {1, 17, 4096, 65536}) {
        std::vector<unsigned char> pages(7*stride+1);
        for (int i=0; i<8; ++i) pages[i*stride] = static_cast<unsigned char>(73+i);
        for (unsigned i=1; i<=8; ++i)
            if (llmcpu_touch(i, pages.data(), stride) != 72+i) return 1;
    }
    check_consensus();
    check_suffix();
    check_splice();
    check_proposals();
    check_lookup_budget();
    check_simple_kv();
    check_expert_reads();
    check_read_router();
    check_series();
    check_matrix_plans();
    check_scale_fields();
    ggml_cpu_init(); // populate the stock kernel's half-to-float lookup table
    if (!llmcpu_vnni()) check_q8_avx2();
    check_q8_one();
    check_raw_demand();
    check_q40raw();
#ifdef LLMCPU_SGEMM
    check_q40_prompt256();
    check_q50_prompt256();
#endif
    check_q50raw();
    check_q8_inputs();
    check_raw_q4();
    check_raw_q5();
    check_q8k_quant();
    check_avx2_q4();
    check_mxfp4();
    check_mxgraph();
#ifndef LLMCPU_TEST_AVX2_ONLY
    if (llmcpu_avx512()) check_mxrows();
#endif
    check_depth(false);
    check_controller(false);
    check_gate(false);
    check_hyper(false);
    check_recent_pages();
    check_top_rows(false);
    check_qsa(false);
    check_screen_lists(false);
    check_masked_pages();
    check_grouped_graphs();
    check_grouped_kv(false);
    check_paired_attention();
    check_cache_attention(false);
    check_legal_choices();
    if (llmcpu_vnni()) check_structured_rows();
    check_conv(false);
    check_rms(argc == 2);
    if (llmcpu_vnni()) check_mantissa();
    check_bound_split();
    check_upper(argc == 2);
    check_dense_layout(argc == 2, true);
    check_fold4();
    check_fold5();
    check_fold6();
    if (llmcpu_vnni()) {
        check_q40(false);
        check_row_zeros<block_q8_0>();
        check_row_zeros<block_q5_0>();
        if (llmcpu_avx512()) {
            check_q8_prompt512();
            check_q8_prompt512<block_q5_0>();
            if (llmcpu_use_q40raw() && !std::getenv("LLMCPU_NO_GROUPS") && !std::getenv("LLMCPU_NO_OFFSETS")) {
                check_q8_prompt512<block_q4_0>();
                check_row_zeros<block_q4_0>();
            }
            check_streamed_rows<block_q8_0>();
            check_streamed_rows<block_q5_0>();
        }
        check_dense_layout(argc == 2, false);
        check_dense_layout(argc == 2, false, true);
        check_palette(argc == 2,false);
        check_palette(argc == 2,true);
        check_draft_scores();
        check_screen_scores();
        for (int k : {1, 3, 36, 64, 72, 160, 256}) for (int n : {4, 8, 16, 32})
            check_prompt_panel(k, 16, n, false);
        for (int k : {1, 36, 64, 72, 256}) for (int n : {1, 4, 8, 9, 12, 16, 19, 31, 32, 33, 48, 61, 64}) {
            check_prompt_routes<block_q5_0>(k, 16, n, false);
            check_prompt_routes<block_q8_0>(k, 16, n, false);
        }
        std::puts("Regrouped Q5/Q8 panels match scalar block sums including indirect routes and padded strides.");
        std::puts("Ordered, diagonal and carried Q5/Q8 panels match upstream bit for bit including odd token counts.");
    }
    check_argmax(argc == 2);
    check_residual(argc == 2);
    check_delta(argc == 2);
    check_delta_replay();
    for (int blocks : {1, 2, 3, 4, 9, 12, 20, 24, 68, 129})
        for (int experts : {1, 3, 8})
            check_pack(blocks, experts == 1 ? 1 : 7, experts, false);
    std::puts("Q4_Kx8 packing matches upstream byte for byte, including multi-expert tensors.");
    if (ggml_cpu_has_avx2()) {
        for (int blocks : {1, 2, 3, 7, 32, 89, 90, 91, 180})
            for (int experts : {1, 3, 32})
                check_pack(blocks, experts == 1 ? 1 : 7, experts, false, GGML_TYPE_MXFP4);
        std::puts("MXFP4x8 packing matches upstream byte for byte, including multi-expert tensors.");
        if (argc > 1) check_pack(90, 360, 4, true, GGML_TYPE_MXFP4);
    }
    if (argc > 1) for (int blocks : {9, 12, 20}) check_pack(blocks, 256, 4, true);
#ifdef LLMCPU_SGEMM
    llmcpu_set_verify({509,LLMCPU_VERIFY_LIMIT+1,15});
    if (llmcpu_stable(LLMCPU_VERIFY_LIMIT+1,1)) std::exit(2);
    llmcpu_set_verify({});
    for (int n : {2, 3, 4, 5, 8, 31, 32, 64, 65, 128, 255, LLMCPU_VERIFY_LIMIT})
        for (int k : {32, 64, 256, 2048}) {
            check_ordered<float>(GGML_TYPE_F32, 36, n, k, 3, false);
            check_ordered<ggml_bf16_t>(GGML_TYPE_BF16, 36, n, k, 3, false);
        }
    if (argc > 1) for (int n : {2, 3, 4}) {
        check_ordered<float>(GGML_TYPE_F32, 128, n, 2048, 1, true);
        for (int k : {256, 8192}) check_ordered<ggml_bf16_t>(GGML_TYPE_BF16, 128, n, k, 1, true);
    }
    std::puts("Batched F32 and BF16 verifier scores match one-token decoding.");
    check_draft_window();
    for (int n : {1, 2, 3, 4, 7, 8, 9, 17, 32})
        for (int threads : {1, 2, 5})
            for (int k : {32, 256, 512}) check_bf16(68, n, k, threads, false);
    // Exercise staged BF16 with full triples, a pair-only tail, the
    // largest width and more columns than one private panel can hold.
    for (int k : {256, 2048, 8192}) for (int n : {15, 16, 18, 35, 46, 65}) check_bf16(20,n,k,3,false);
    for (int threads : {1, 3, 8})
        for (int k : {32, 64, 96, 512, 2304, 4608}) check_f32(68, k, threads, false);
    if (argc > 1) for (int k : {64, 2048, 2304, 4608})
        check_f32(k == 64 ? 2304 : k == 4608 ? 64 : 128, k, 1, true);
    if (argc > 1) for (int k : {256, 2048, 8192}) for (int n : {1, 3, 32})
        check_bf16(k == 8192 ? 64 : 256, n, k, 1, true);
    std::puts("F32 and BF16 assembly matches the upstream vector and matrix kernels bit for bit.");
#endif
    if (!llmcpu_vnni()) {
        std::puts("Skipped VNNI kernels. AVX2 dispatch checks passed.");
        return 0;
    }
#ifdef LLMCPU_SGEMM
    for (int n : {1, 2, 3, 4, 7, 8, 9, 17, 32})
        for (int threads : {1, 2, 5}) {
            check_matrix<block_q5_0>(76, n, 9, threads, false);
            check_matrix<block_q8_0>(68, n, 36, threads, false);
            if (n > 1) check_matrix6(68, n, 20, threads);
        }
    if (llmcpu_avx512()) {
        // Full 64-token groups, partial output strips, prompt tails and
        // widths spanning one through four groups in the worker panel.
        check_matrix<block_q8_0>(128,65,32,1,false);
        check_matrix<block_q8_0>(128,49,90,3,false);
        check_matrix<block_q8_0>(64,32,128,1,false);
        check_matrix<block_q8_0>(64,16,129,1,false);
        if (llmcpu_use_q50_prompt()) {
            // SmolLM2 projections and larger widths spanning one to four groups.
            for (int n : {5,6,7,8,11,12,13,14,15,16,17,28,31,32,33,60,64,65})
                check_matrix<block_q5_0>(192,n,18,3,false);
            for (int k : {1,3,18,48,90,128,129,280,512})
                check_matrix<block_q5_0>(20,21,k,1,false);
            for (int n : {8,12,16,31,60,64}) check_matrix<block_q5_0>(20,n,18,1,false,true);
        }
        if (llmcpu_use_q40raw() && !std::getenv("LLMCPU_NO_GROUPS") && !std::getenv("LLMCPU_NO_OFFSETS")) {
            for (int n : {2,3,4,5,6,7,8,9,15,16,17,31,32,33,65})
                check_matrix<block_q4_0>(68,n,32,3,false);
            for (int k : {1,3,90,128,129,280,512})
                check_matrix<block_q4_0>(20,19,k,1,false);
            for (int n : {8,16,64}) check_matrix<block_q4_0>(20,n,32,1,false,true);
        }
    }
    if (argc > 1) for (int k : {36, 64, 160}) for (int n : {4, 32, 128}) {
        check_matrix<block_q5_0>(64, n, k, 1, true);
        check_matrix<block_q8_0>(64, n, k, 1, true);
    }
#endif
    for (int k : {1, 3, 16, 36, 64, 128, 256, 257}) for (int rows : {4, 16, 64})
        for (int n : {1, 2, 3, 4, 5, 6, 7, 8}) {
            bool bench = argc > 1 && rows == 64 && (k == 36 || k == 64 || k == 128 || k == 256)
                         && (n <= 3 || n == 8);
            check_rows<block_q5_0>(k, rows, n, bench);
            check_rows<block_q8_0>(k, rows, n, bench);
        }
    for (int blocks : {1, 2, 3, 9, 12, 20, 24, 68, 129})
        for (int tiles : {1, 2, 7, 16})
            for (int pattern = 0; pattern < 3; ++pattern)
                exercise(blocks, tiles, pattern, false);
    for (int blocks : {1, 2, 3, 4, 5, 6, 7, 8, 33, 36, 64, 72, 96, 160, 544})
        for (int pattern = 0; pattern < 3; ++pattern) {
            bool bench = argc > 1 && blocks >= 36 && !pattern;
            check32<block_q5_0>("Q5_0", blocks, pattern, bench, stock_q5, llmcpu_q5);
            check32<block_q8_0>("Q8_0", blocks, pattern, bench, stock_q8, llmcpu_q8);
        }
    check_panel(5120, 132, 104, false);
    check_panel(17408, 44, 56, false);
    if (argc > 1) {
        check_panel(5120, 512, 184, true);
        check_panel(17408, 512, 56, true);
        check_panel(2304, 512, 32, true);
    }
    std::puts("Q4_K, Q5_K, Q6_K, Q5_0 and Q8_0 match upstream bit for bit, including signed extremes and output guards.");
    if (argc > 1) for (int blocks : {9, 12, 20, 24, 68}) exercise(blocks, 16, 0, true);
}
