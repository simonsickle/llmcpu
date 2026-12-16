// Native graph and observer for the private, test-instrumented dispatch.
#include <cstddef>
#include "repack.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cpu-impl.h"
#include "vec.h"
#include "rows.h"
#include "routes.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {
bool llmcpu_granite_pipe(const ggml_cgraph *, int, const ggml_compute_params *);
void stock_q8k_quant(const float *,void *,int64_t);
void stock_q4raw(int,float *,size_t,const void *,size_t,const void *,size_t,int);
void stock_q6k(int,float *,size_t,const void *,size_t,const void *,size_t,int);
void llmcpu_test_granite_hidden(int,int,int,const void *,const float *,const float *,
                                const float *,const void *,const float *);
}

namespace {
constexpr int k=1024, h=512, fan=8, experts=32;
using Route=std::array<int32_t,fan>;
constexpr Route routes[]={
    {31,0,12,26,5,1,14,8}, {15,14,13,12,11,10,9,8}, {0,1,2,3,4,5,6,7},
    {24,25,26,27,28,29,30,31}, {19,23,21,22,18,16,20,17}, {5,20,31,19,6,18,0,9}
};
constexpr float blank=-0x1.23fap+80f;
uint32_t state=0x13bcdde5u;
uint32_t next() {
    state^=state<<13; state^=state>>17; state^=state<<5; return state;
}
void require(bool ok,const char *what) {
    if (!ok) {
        std::fprintf(stderr,"FAIL Granite pipeline %s\n",what);
        std::exit(2);
    }
}
struct Trial {
    int workers=0;
    Route ids{}, owner{};
    alignas(64) block_q8_K input[4]{};
    alignas(64) block_q8_K mid[fan][2]{};
    float g[fan][h],u[fan][h],act[fan][h],down[fan][k],weighted[fan][k],sum[k];
    std::atomic<int> seen[fan]{};
};
Trial *active=nullptr;
int graphs=0, rejects=0, fused=0, observed=0;
long long checked=0;
size_t peak_work=0, peak_arena=0;
void equal(const float *actual,const float *expected,int n,const char *label) {
    require(!std::memcmp(actual,expected,n*4),label);
    checked+=n;
}
void dummy_hint(const ggml_tensor *,const int64_t *,int,const ggml_tensor *) {}

void fill_weight(ggml_tensor *w) {
    require(w && w->data && w->nb[0]==ggml_type_size(w->type) &&
            w->nb[1]==ggml_row_size(w->type,w->ne[0]) &&
            w->nb[2]==size_t(w->ne[1])*w->nb[1] &&
            ggml_nbytes(w)==experts*w->nb[2] && !(ggml_nbytes(w)%4),"raw tensor span");
    auto *bytes=static_cast<unsigned char *>(w->data);
    for (size_t i=0;i<ggml_nbytes(w);i+=4) {
        const auto v=next();
        std::memcpy(bytes+i,&v,4);
    }
    for (size_t i=0;i<ggml_nbytes(w);i+=ggml_type_size(w->type)) {
        const uint16_t d=uint16_t(0x0800+next()%0x0c00);
        if (w->type==GGML_TYPE_Q4_K) {
            const uint16_t m=uint16_t(0x0600+next()%0x0c00);
            std::memcpy(bytes+i,&d,2);
            std::memcpy(bytes+i+2,&m,2);
        } else {
            std::memcpy(bytes+i+offsetof(block_q6_K,d),&d,2);
            bytes[i+offsetof(block_q6_K,scales)]=0x80;
            bytes[i+offsetof(block_q6_K,scales)+1]=0x7f;
        }
    }
}
struct Weights {
    ggml_context *ctx;
    ggml_tensor *gate,*up,*down;
    ggml_backend_buffer_t allocated, mapped[3]{};
    explicit Weights(ggml_type type) {
        const size_t capacity=4*ggml_tensor_overhead();
        ctx=ggml_init({capacity,nullptr,true});
        require(ctx,"weight metadata arena");
        gate=ggml_new_tensor_3d(ctx,GGML_TYPE_Q4_K,k,h,experts);
        up=ggml_new_tensor_3d(ctx,GGML_TYPE_Q4_K,k,h,experts);
        down=ggml_new_tensor_3d(ctx,type,h,k,experts);
        require(gate && up && down && ggml_used_mem(ctx)<=capacity,"weight descriptors");
        allocated=ggml_backend_alloc_ctx_tensors_from_buft(ctx,ggml_backend_cpu_buffer_type());
        require(allocated,"CPU allocation");
        int i=0;
        const auto begin=reinterpret_cast<uintptr_t>(ggml_backend_buffer_get_base(allocated));
        const auto bytes=ggml_backend_buffer_get_size(allocated);
        require(begin && bytes,"weight backing buffer");
        for (auto *w:{gate,up,down}) {
            const auto p=reinterpret_cast<uintptr_t>(w->data);
            require(p>=begin && p-begin<=bytes && ggml_nbytes(w)<=bytes-(p-begin),"weight backing bounds");
            fill_weight(w);
            w->buffer=mapped[i++]=ggml_backend_cpu_buffer_from_ptr(w->data,ggml_nbytes(w));
            require(w->buffer && !std::strcmp(ggml_backend_buffer_name(w->buffer),"CPU_Mapped"),"mapped pointer");
        }
        // Force one partially zero hidden vector at a noninitial physical ID.
        std::memset(static_cast<char *>(up->data)+14*up->nb[2],0,up->nb[2]/2);
        ggml_set_name(down,"blk.0.ffn_down_exps.weight");
    }
    ~Weights() {
        for (auto *w:{gate,up,down}) w->buffer=allocated;
        for (auto buf:mapped) ggml_backend_buffer_free(buf);
        ggml_backend_buffer_free(allocated);
        ggml_free(ctx);
    }
};
void stock(const ggml_tensor *w,int id,const block_q8_K *x,float *dst) {
    const auto dot=w->type==GGML_TYPE_Q4_K ? stock_q4raw : stock_q6k;
    const auto *rows=static_cast<const char *>(w->data)+id*w->nb[2];
    for (int i=0;i<w->ne[1];++i)
        dot(int(w->ne[0]),dst+i,0,rows+i*w->nb[1],0,x,0,1);
}
struct Graph {
    ggml_context *ctx;
    ggml_cgraph *graph;
    ggml_tensor *x,*ids,*g,*u,*act,*out,*router,*weighted,*sum;
    int first=-1;
    explicit Graph(const Weights &w,bool reverse) {
        // One fixed graph, fewer than 64 tensors, each at most k*fan FP32
        // values. The compute workspace is independently owned below.
        constexpr size_t bytes=16u<<20;
        const size_t worst=ggml_graph_overhead_custom(64,false)+
                           64*(ggml_tensor_overhead()+k*fan*sizeof(float)+64);
        require(worst<=bytes,"graph arena upper bound");
        ctx=ggml_init({bytes,nullptr,false});
        require(ctx,"graph arena allocation");
        auto tensor=[](ggml_tensor *t) {
            require(t && t->data && ggml_nbytes(t)>0 && ggml_nbytes(t)<=k*fan*sizeof(float),
                    "graph tensor allocation");
            return t;
        };
        auto *original=tensor(ggml_new_tensor_1d(ctx,GGML_TYPE_F32,k+3));
        x=tensor(ggml_view_3d(ctx,original,k,1,1,k*4,k*4,4));
        auto *table=tensor(ggml_new_tensor_1d(ctx,GGML_TYPE_I32,13));
        ids=tensor(ggml_view_2d(ctx,table,fan,1,13*4,4));
        router=tensor(ggml_new_tensor_2d(ctx,GGML_TYPE_F32,1,fan));
        u=tensor(ggml_mul_mat_id(ctx,w.up,x,ids));
        g=tensor(ggml_mul_mat_id(ctx,w.gate,x,ids));
        act=tensor(ggml_swiglu_split(ctx,g,u));
        out=tensor(ggml_mul_mat_id(ctx,w.down,act,ids));
        weighted=tensor(ggml_mul(ctx,out,router));
        graph=ggml_new_graph_custom(ctx,64,false);
        require(graph && graph->nodes && graph->size==64,"graph descriptor");
        require(ggml_nbytes(x)==k*4 && ggml_nbytes(ids)==fan*4 &&
                ggml_nbytes(x)+4<=ggml_nbytes(original) && ggml_nbytes(ids)+4<=ggml_nbytes(table) &&
                ggml_nbytes(router)==fan*4 && ggml_nbytes(g)==h*fan*4 && ggml_nbytes(u)==h*fan*4 &&
                ggml_nbytes(act)==h*fan*4 && ggml_nbytes(out)==k*fan*4 &&
                ggml_nbytes(weighted)==k*fan*4,"input and hidden spans");
        if (reverse) ggml_build_forward_expand(graph,u);
        ggml_build_forward_expand(graph,weighted);
        ggml_tensor *views[fan];
        for (int j=0;j<fan;++j) {
            views[j]=tensor(ggml_view_2d(ctx,weighted,k,1,weighted->nb[2],j*weighted->nb[1]));
            ggml_build_forward_expand(graph,views[j]);
        }
        sum=views[0];
        for (int j=1;j<fan;++j) {
            sum=tensor(ggml_add(ctx,sum,views[j]));
            ggml_build_forward_expand(graph,sum);
        }
        for (int i=0;i<graph->n_nodes;++i) if (graph->nodes[i]->op==GGML_OP_MUL_MAT_ID) {
            first=i;break;
        }
        require(first>=0 && first<=graph->n_nodes-4 && graph->nodes[first+2]==act &&
                graph->nodes[first+3]==out,"adjacent graph");
        require(ggml_nbytes(sum)==k*4 && ggml_used_mem(ctx)<=worst,"graph arena use");
        peak_arena=std::max(peak_arena,ggml_used_mem(ctx));
    }
    ~Graph() { ggml_free(ctx); }
    void execute(int nth) {
        const size_t used=ggml_used_mem(ctx);
        auto config=ggml_threadpool_params_default(nth);
        auto *pool=ggml_threadpool_new(&config);
        require(pool && config.n_threads==nth,"threadpool setup");
        auto plan=ggml_graph_plan(graph,nth,pool);
        const size_t size=plan.work_size;
        require(plan.threadpool==pool && plan.n_threads==nth && size<=SIZE_MAX-191,"workspace plan");
        const size_t bytes=((size+63)&~size_t(63))+128;
        auto *base=static_cast<unsigned char *>(std::aligned_alloc(64,bytes));
        require(base,"workspace allocation");
        std::memset(base,0xa5,bytes);
        plan.work_data=base+64;
        std::memset(plan.work_data,0,size);
        const auto result=ggml_graph_compute(graph,&plan);
        ggml_threadpool_free(pool);
        const auto intact=[](unsigned char b){return b==0xa5;};
        const bool guards=std::all_of(base,base+64,intact) &&
                          std::all_of(base+64+size,base+bytes,intact);
        std::free(base);
        require(result==GGML_STATUS_SUCCESS && guards && ggml_used_mem(ctx)==used,
                "graph execution, workspace guards or arena growth");
        peak_work=std::max(peak_work,size);
        ++graphs;
    }
    void fill(int route) {
        std::memcpy(ids->data,routes[route].data(),4*fan);
        auto *values=static_cast<float *>(x->data);
        for (int j=0;j<k;++j) values[j]=float(int(next()%4097)-2048)/2048.f;
        if (route==1) { values[0]=5.f;values[13]=-5.f; }
        if (route==2) std::fill_n(values,k,0.f);
        if (route==3) std::fill_n(values+256,256,-0.f);
        for (int j=0;j<fan;++j) static_cast<float *>(router->data)[j]=float((j*5+3)%8+1)/36.f;
    }
    void controls(Weights &weights);
    void run(const Weights &weights,int nth,int route,bool on);
};

void Graph::controls(Weights &weights) {
    fill(0);
    ggml_compute_params p{};
    p.nth=2;
    auto *saved=out->data;
    std::fill_n(static_cast<float *>(saved),k*fan,blank);
    auto reject=[&](const char *why) {
        for (int ith=0;ith<p.nth;++ith) {
            p.ith=ith;
            require(!llmcpu_granite_pipe(graph,first,&p),why);
        }
        auto *v=static_cast<float *>(saved);
        require(std::all_of(v,v+k*fan,[](float z){return z==blank;}),"declined graph wrote output");
        ++rejects;
    };
    p.nth=3; reject("three workers"); p.nth=2;
    p.use_ref=true; reject("reference"); p.use_ref=false;
    auto mode=llmcpu_get_verify();mode.flags=1;
    llmcpu_set_verify(mode);reject("ordered check");llmcpu_set_verify({});
    llmcpu_set_hint(dummy_hint);reject("streamed hints");llmcpu_set_hint(nullptr);
    auto *selection=static_cast<int32_t *>(ids->data);
    for (int id : {-1,32,selection[1]}) {
        selection[0]=id;reject("invalid selection");selection[0]=routes[0][0];
    }
    const int flags=g->flags;
    g->flags|=GGML_TENSOR_FLAG_OUTPUT;reject("external observation");g->flags=flags;
    const size_t slot=ggml_hash_find(&graph->visited_hash_set,act);
    require(slot<graph->visited_hash_set.size &&
            ggml_bitset_get(graph->visited_hash_set.used,slot),"activation graph index");
    ++graph->use_counts[slot];reject("extra reader");--graph->use_counts[slot];
    auto *buf=weights.gate->buffer;
    weights.gate->buffer=weights.allocated;reject("plain CPU buffer");weights.gate->buffer=buf;
    weights.down->extra=g;reject("additional representation");weights.down->extra=nullptr;
    ++weights.up->nb[1];reject("padded weight");--weights.up->nb[1];
    out->data=x->data;reject("aliased activation");out->data=saved;
    u->src[1]=act;reject("different input");u->src[1]=x;
    u->src[2]=router;reject("different IDs");u->src[2]=ids;
    out->src[3]=router;reject("weight scale");out->src[3]=nullptr;
    out->src[4]=router;reject("activation scale");out->src[4]=nullptr;
    out->op_params[0]=1;reject("nondefault precision");out->op_params[0]=0;
    act->op_params[1]=1;reject("swapped");act->op_params[1]=0;
    act->op_params[0]=GGML_GLU_OP_GEGLU;reject("other GLU");act->op_params[0]=GGML_GLU_OP_SWIGLU;
    ++x->ne[2];reject("not singleton");--x->ne[2];
}

void Graph::run(const Weights &weights,int nth,int route,bool on) {
    fill(route);
    Trial t{};
    t.ids=routes[route];
    t.workers=nth;
    for (auto &slot:t.seen) slot.store(0);
    // Request a visible gate output. GGML must now execute all four original
    // nodes even when the new switch is enabled in this very process.
    const int flags=g->flags;
    g->flags|=GGML_TENSOR_FLAG_OUTPUT;
    execute(nth);
    g->flags=flags;
    stock_q8k_quant(static_cast<const float *>(x->data),t.input,k);
    std::memcpy(t.weighted,weighted->data,sizeof(t.weighted));
    std::memcpy(t.sum,sum->data,sizeof(t.sum));
    for (float value:t.sum) require(std::isfinite(value),"nonfinite graph");
    // Check every intermediate with the stock row dots and quantizer.
    // Preserve each worker's physical order for untouched zero-block bsums.
    alignas(64) block_q8_K scratch[4][2]{};
    for (int id=0;id<experts;++id) {
        auto it=std::find(t.ids.begin(),t.ids.end(),id);
        if (it==t.ids.end()) continue;
        const int rank=int(it-t.ids.begin());
        const int before=int(std::count_if(t.ids.begin(),t.ids.end(),[&](int n){return n<id;}));
        const int owner=before*nth/fan;
        t.owner[rank]=owner;
        stock(weights.gate,id,t.input,t.g[rank]);
        stock(weights.up,id,t.input,t.u[rank]);
        ggml_vec_swiglu_f32(h,t.act[rank],t.g[rank],t.u[rank]);
        stock_q8k_quant(t.act[rank],scratch[owner],h);
        std::memcpy(t.mid[rank],scratch[owner],sizeof(t.mid[rank]));
        stock(weights.down,id,t.mid[rank],t.down[rank]);
        equal(static_cast<float *>(g->data)+rank*h,t.g[rank],h,"stock gate");
        equal(static_cast<float *>(u->data)+rank*h,t.u[rank],h,"stock up");
        equal(static_cast<float *>(act->data)+rank*h,t.act[rank],h,"stock activation");
        equal(static_cast<float *>(out->data)+rank*k,t.down[rank],k,"stock down");
    }
    for (auto *node:{g,u,act,out,weighted,sum})
        std::fill_n(static_cast<float *>(node->data),ggml_nelements(node),blank);
    active=on ? &t : nullptr;
    execute(nth);
    active=nullptr;
    require(!std::memcmp(ids->data,t.ids.data(),4*fan),"router IDs changed");
    for (int j=0;j<fan;++j) {
        require(t.seen[j].load()==int(on),"unexpected visit count");
        equal(static_cast<float *>(out->data)+j*k,t.down[j],k,"physical output order");
        equal(static_cast<float *>(weighted->data)+j*k,t.weighted[j],k,"weighted output");
    }
    equal(static_cast<float *>(sum->data),t.sum,k,"rank-ordered sum");
    if (on) {
        ++fused;
        observed+=fan;
        checked+=fan*(3*h+k);
        for (auto *node:{g,u,act}) {
            const auto *values=static_cast<const float *>(node->data);
            require(std::all_of(values,values+fan*h,[](float z){return z==blank;}),"materialized hidden output");
        }
    }
}
} // namespace

extern "C" void llmcpu_test_granite_hidden(int worker,int rank,int expert,const void *input,
        const float *g,const float *u,const float *act,const void *mid,const float *down) {
    auto *t=active;
    require(t && rank>=0 && rank<fan && worker==t->owner[rank] && expert==t->ids[rank] &&
            t->seen[rank].fetch_add(1)==0,"wrong worker or expert");
    require(!std::memcmp(input,t->input,sizeof(t->input)),"shared quantization bytes");
    require(!std::memcmp(g,t->g[rank],h*4),"fused gate");
    require(!std::memcmp(u,t->u[rank],h*4),"fused up");
    require(!std::memcmp(act,t->act[rank],h*4),"fused activation");
    require(!std::memcmp(mid,t->mid[rank],sizeof(t->mid[rank])),"hidden quantization bytes");
    require(!std::memcmp(down,t->down[rank],k*4),"fused down");
}

int main(int argc,char **argv) {
    const bool on=argc==1;
    require(on || (argc==2 && !std::strcmp(argv[1],"off")),"arguments");
    ggml_cpu_init();
    if (!on) {
        Weights w(GGML_TYPE_Q4_K);
        Graph test(w,false);
        test.fill(0);
        ggml_compute_params p{};
        p.nth=2;
        require(!llmcpu_granite_pipe(test.graph,test.first,&p),"disabled control");
        std::puts("PASS Granite pipeline disabled");
        return 0;
    }
    for (auto type:{GGML_TYPE_Q4_K,GGML_TYPE_Q6_K}) {
        Weights w(type);
        for (bool reverse:{false,true}) {
            Graph test(w,reverse);
            if (!reverse) test.controls(w);
            for (int n:{2,4}) for (int i=0;i<6;++i) test.run(w,n,i,true);
            for (int n:{1,3}) test.run(w,n,0,false);
        }
    }
    require(graphs==112 && fused==48 && observed==384 && rejects==42 && checked==3104768,
            "incomplete totals");
    std::printf("Graph peak arena=%zu work=%zu\n",peak_arena,peak_work);
    std::printf("PASS Granite pipeline graphs=%d fused=%d experts=%d rejects=%d fp32=%lld q8k_bytes=%zu\n",
                graphs,fused,observed,rejects,checked,observed*6*sizeof(block_q8_K));
}
