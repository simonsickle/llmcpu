// Linux-only synthetic GGML graph. The two link wraps live in this executable.
// Nothing modifies the GGML archive, a model, a cache or a server.
#include "candidate.hpp"
#include "ggml-alloc.h"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <vector>
#include <random>
#include <sched.h>

constexpr int K=2880, blocks=K/32, height=2880, fan=4, total=height*fan;
constexpr int order[fan]={3,1,0,2};
enum Arm { mapped, packed, candidate };
constexpr const char *names[]={"mapped","packed","candidate"};
static std::atomic<Arm> active{mapped};
static std::atomic<bool> audit{false};
static std::atomic<int> seen{0};
[[noreturn]] static void fail(const char *msg) {
    std::fprintf(stderr,"ERROR %s\n",msg);
    std::exit(2);
}

extern "C" void stock_mxfp4(int,float *,size_t,const void *,const void *,int,int);
extern "C" void __real_ggml_gemv_mxfp4_8x8_q8_0(int,float *,size_t,const void *,const void *,int,int);
extern "C" void __real_llmcpu_pairs(ggml_type,int64_t,const char *,size_t,int64_t,const llmcpu_row *,int);

extern "C" void __wrap_llmcpu_pairs(ggml_type type,int64_t width,const char *w,size_t stride,
                                    int64_t rows,const llmcpu_row *v,int count) {
    if (audit.load(std::memory_order_relaxed)) {
        if (type!=GGML_TYPE_MXFP4 || active!=mapped || width!=K || count!=1) fail("raw dispatch");
        seen.fetch_add(int(rows),std::memory_order_relaxed);
    }
    __real_llmcpu_pairs(type,width,w,stride,rows,v,count);
}

extern "C" void __wrap_ggml_gemv_mxfp4_8x8_q8_0(int n,float *out,size_t bs,
                                                const void *w,const void *q,int nr,int nc) {
    const auto arm=active.load(std::memory_order_relaxed);
    if (n!=K || nr!=1 || nc<=0 || nc%8 || arm==mapped) fail("packed dispatch");
    if (audit.load(std::memory_order_relaxed)) seen.fetch_add(nc,std::memory_order_relaxed);
    if (arm==packed) {
        __real_ggml_gemv_mxfp4_8x8_q8_0(n,out,bs,w,q,nr,nc);
        return;
    }
    if (oss47::product(n,nc,w,size_t(nc)*blocks*17,q,blocks*34,out,nc)!=oss47::Path::vector)
        fail("unexpected candidate fallback");
}

struct Weights {
    ggml_context *ctx;
    ggml_tensor *w;
    ggml_backend_buffer_t buffer;
    Weights(bool x8,int banks) {
        ctx=ggml_init({2*ggml_tensor_overhead(),nullptr,true});
        w=ggml_new_tensor_3d(ctx,GGML_TYPE_MXFP4,K,height,fan*banks);
        auto type=x8 ? ggml_backend_cpu_repack_buffer_type() : ggml_backend_cpu_buffer_type();
        buffer=ggml_backend_alloc_ctx_tensors_from_buft(ctx,type);
        if (!buffer || (x8 && !w->extra) || ggml_nbytes(w)!=size_t(banks)*total*blocks*17)
            fail("MXFP4x8 allocation");
    }
    ~Weights() { ggml_backend_buffer_free(buffer); ggml_free(ctx); }
};

struct Graph {
    ggml_context *ctx;
    ggml_tensor *x,*ids,*out;
    ggml_cgraph *graph;
    ggml_cplan plan;
    std::vector<uint8_t> work;

    Graph(Weights &data,const std::vector<float> &input,int slots,ggml_threadpool_t pool) {
        ctx=ggml_init({1u<<20,nullptr,false});
        x=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,K,slots);
        ids=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,fan,1);
        std::memcpy(x->data,input.data(),input.size()*sizeof(float));
        select(0);
        out=ggml_mul_mat_id(ctx,data.w,x,ids);
        graph=ggml_new_graph_custom(ctx,16,false);
        ggml_build_forward_expand(graph,out);
        plan=ggml_graph_plan(graph,3,pool);
        work.resize(plan.work_size);
        plan.work_data=work.data();
        if (plan.n_threads!=3 || ggml_nbytes(out)!=total*sizeof(float)) fail("worker or result shape");
    }
    void select(int bank) {
        auto p=static_cast<int32_t *>(ids->data);
        for (int i=0;i<fan;++i) p[i]=order[i]+fan*bank;
    }
    void run() {
        if (ggml_graph_compute(graph,&plan)!=GGML_STATUS_SUCCESS) fail("graph");
    }
    ~Graph() { ggml_free(ctx); }
};

static void run(int banks,int rounds,int reps,int slots,Weights &raw,Weights &x8,ggml_threadpool_t pool) {
    std::mt19937 g(13171+slots);
    std::vector<float> input(slots*K);
    for (float &v:input) v=float(int(g()%8193)-4096)/4096.f;
    Graph a(raw,input,slots,pool), b(x8,input,slots,pool);
    std::vector<float> expected(total*banks), native(total*banks);
    const auto quantize=ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
    const auto dot=ggml_get_type_traits_cpu(GGML_TYPE_MXFP4)->vec_dot;
    int different=0;
    for (int bank=0;bank<banks;++bank) for (int s=0;s<fan;++s) {
        alignas(64) block_q8_0 q[blocks];
        quantize(input.data()+(s%slots)*K,q,K);
        const int offset=bank*total+s*height;
        const int e=bank*fan+order[s];
        auto rp=static_cast<const char *>(raw.w->data)+e*raw.w->nb[2];
        auto pp=static_cast<const char *>(x8.w->data)+e*x8.w->nb[2];
        stock_mxfp4(K,native.data()+offset,height,pp,q,1,height);
        for (int r=0;r<height;++r) {
            dot(K,expected.data()+offset+r,0,rp+r*raw.w->nb[1],0,q,0,1);
            different+=std::memcmp(&expected[offset+r],&native[offset+r],4)!=0;
        }
    }
    if (!different) fail("synthetic inputs do not distinguish the two arithmetic orders");
    Arm seq[]={mapped,packed,candidate};
    for (int round=0;round<rounds;++round) {
        for (int pos=0;pos<3;++pos) {
            const Arm arm=seq[pos];
            active.store(arm);
            auto &graph=arm==mapped ? a : b;
            const auto &ref=arm==packed ? native : expected;
            auto check=[&](int bank) {
                if (std::memcmp(graph.out->data,ref.data()+bank*total,total*sizeof(float)))
                    fail("output differs from independent row reference");
            };
            seen.store(0);
            audit.store(true);
            for (int bank=0;bank<banks;++bank) {
                graph.select(bank);
                std::memset(graph.out->data,0xff,total*sizeof(float));
                graph.run();
                check(bank);
            }
            audit.store(false);
            const int hit=seen.load();
            if (hit!=total*banks) fail("all scheduled rows must reach the expected dispatch");
            // One extra full sweep before starting the timer in every arm.
            for (int bank=0;bank<banks;++bank) {
                graph.select(bank);
                graph.run();
                check(bank);
            }
            using clock=std::chrono::steady_clock;
            std::vector<double> ms(reps);
            for (int i=0;i<reps;++i) {
                const int bank=i%banks;
                graph.select(bank);
                const auto t=clock::now();
                graph.run();
                ms[i]=std::chrono::duration<double,std::milli>(clock::now()-t).count();
                check(bank); // outside the timer
            }
            std::printf("{\"banks\":%d,\"workers\":3,\"slots\":%d,\"round\":%d,\"position\":%d,"
                        "\"arm\":\"%s\",\"reference\":\"%s\",\"checked_rows\":%d,"
                        "\"coverage\":%d,\"layout_delta\":%d,\"ms\":[",
                        banks,slots,round,pos,names[arm],arm==packed?"packed":"mapped",
                        total*(2*banks+reps),hit,different);
            for (int i=0;i<reps;++i) std::printf("%s%.7f",i?",":"",ms[i]);
            std::puts("]}");
            std::fflush(stdout);
        }
        std::next_permutation(seq,seq+3);
    }
}

int main(int argc,char **argv) {
    if (argc!=4) fail("usage: bench banks rounds reps");
    const int banks=std::atoi(argv[1]), rounds=std::atoi(argv[2]), reps=std::atoi(argv[3]);
    if ((banks!=1 && banks!=8) || rounds<6 || rounds>120 || rounds%6 ||
            reps<1 || reps>1000 || reps%banks) fail("banks 1 or 8, rotate all six orders, reps divisible by banks");
    cpu_set_t set;
    if (sched_getaffinity(0,sizeof(set),&set) || CPU_COUNT(&set)!=3 ||
            !CPU_ISSET(0,&set) || !CPU_ISSET(2,&set) || !CPU_ISSET(4,&set))
        fail("use taskset -c 0,2,4");
    ggml_cpu_init();
    if (!oss47::enabled()) fail("AVX-512 VNNI unavailable or disabled");
    Weights raw(false,banks), x8(true,banks);
    auto *w=static_cast<block_mxfp4 *>(raw.w->data);
    std::mt19937 g(94731);
    for (int i=0;i<total*banks*blocks;++i) {
        w[i].e=uint8_t(115+g()%12);
        for (int j=0;j<16;j+=4) {
            const uint32_t v=g();
            std::memcpy(w[i].qs+j,&v,4);
        }
    }
    ggml_backend_tensor_set(x8.w,raw.w->data,0,ggml_nbytes(raw.w));
    auto cfg=ggml_threadpool_params_default(3);
    cfg.cpumask[0]=cfg.cpumask[2]=cfg.cpumask[4]=true;
    cfg.strict_cpu=true;
    auto pool=ggml_threadpool_new(&cfg);
    if (!pool) fail("threadpool");
    for (int slots:{1,4}) run(banks,rounds,reps,slots,raw,x8,pool);
    ggml_threadpool_free(pool);
}
