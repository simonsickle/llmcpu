// Track real preparation and ticket counts on the generated raw GGML loop.
#include "repack.h"
#include "ggml-cpu.h"
#include "rows.h"
#include "mx_panel.h"
#include <array>
#include <atomic>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <sys/mman.h>

constexpr int k=2880, blocks=90, fan=4, experts=32;
constexpr size_t stride=17*blocks, bytes=k*stride, storage=experts*bytes;
static_assert(sizeof(block_mxfp4)==17 && sizeof(block_q8_0)==34);
using IDs=std::array<int,4>;

void check(bool ok,const char * why) {
    if (ok) return;
    std::fprintf(stderr,"FAIL %s\n",why);
    std::exit(1);
}
uint32_t word() {
    static uint32_t x=0x195624u;
    x^=x<<13; x^=x>>17; x^=x<<5;
    return x;
}

static std::atomic<int> all{0},attempted{0},begun{0},tickets{0};
static thread_local bool inside;
static thread_local const void * current;
static int graphs,checked,admitted,mixed;
extern "C" {
const void * __real_llmcpu_mx_panel_begin(const char *,int,int);
void __real_llmcpu_mx_panel_64(const void *,const char *,float *);
uint32_t __real_llmcpu_mxprepare512(int,void *,const llmcpu_row *,int);
uint32_t __wrap_llmcpu_mxprepare512(int pairs,void * scratch,const llmcpu_row * v,int n) {
    ++all;
    if (inside) {
        check(pairs==45 && n==1 && current==nullptr,"panel shape");
        ++attempted;
    } else current=nullptr;
    return __real_llmcpu_mxprepare512(pairs,scratch,v,n);
}
const void * __wrap_llmcpu_mx_panel_begin(const char * q,int slots,int worker) {
    inside=true;
    current=nullptr;
    current=__real_llmcpu_mx_panel_begin(q,slots,worker);
    inside=false;
    if (current) ++begun;
    return current;
}
void __wrap_llmcpu_mx_panel_64(const void * p,const char * raw,float * out) {
    check(p && p==current,"worker panel lifetime");
    ++tickets;
    __real_llmcpu_mx_panel_64(p,raw,out);
}
}

struct Model {
    ggml_context * ctx;
    ggml_backend_buffer_t buffer;
    ggml_tensor * w;
    char * base;
    Model() {
        base=static_cast<char *>(mmap(nullptr,storage,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0));
        check(base!=MAP_FAILED,"mapping");
        for (int e:{0,1,2,31}) {
            auto * raw=reinterpret_cast<block_mxfp4 *>(base+e*bytes);
            for (int i=0;i<k*blocks;++i) {
                raw[i].e=112+word()%15;
                for (int j=0;j<16;j+=4) {
                    const auto v=word();
                    std::memcpy(raw[i].qs+j,&v,4);
                }
            }
        }
        check(!mprotect(base,storage,PROT_READ),"protect");
        ctx=ggml_init({2*ggml_tensor_overhead(),nullptr,true});
        w=ggml_new_tensor_3d(ctx,GGML_TYPE_MXFP4,k,k,experts);
        buffer=ggml_backend_cpu_buffer_from_ptr(base,storage);
        check(buffer && ggml_backend_tensor_alloc(buffer,w,base)==GGML_STATUS_SUCCESS &&
              w->extra==nullptr && w->nb[1]==stride,"raw weight tensor");
        ggml_backend_buffer_set_usage(buffer,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    }
    ~Model() {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        munmap(base,storage);
    }
};

enum Case { plain, quantized, poison, duplicate, masked, blank, scale, reference, prompt };
void exercise(const Model & model,ggml_threadpool_t pool,int workers,int slots,Case spec,bool enabled) {
    const int n=spec==prompt ? 3 : 1;
    const bool direct=spec==quantized || spec==poison;
    auto * ctx=ggml_init({3u<<20,nullptr,false});
    auto * src=ggml_new_tensor_3d(ctx,direct ? GGML_TYPE_Q8_0 : GGML_TYPE_F32,k+(direct?64:4),slots,n);
    auto * x=ggml_view_3d(ctx,src,k,slots,n,src->nb[1],src->nb[2],src->nb[0]);
    auto * table=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,fan+3,n);
    auto * ids=ggml_view_2d(ctx,table,fan,n,table->nb[1],4);
    auto * factors=spec==scale ? ggml_new_tensor_1d(ctx,GGML_TYPE_F32,experts) : nullptr;
    if (factors) for (int i=0;i<experts;++i) static_cast<float *>(factors->data)[i]=float(17+i)/39;
    auto * out=ggml_mul_mat_id_ext(ctx,model.w,x,ids,factors,nullptr);
    auto * graph=ggml_new_graph_custom(ctx,16,false);
    ggml_build_forward_expand(graph,out);
    auto plan=ggml_graph_plan(graph,workers,pool);
    check(plan.n_threads==workers,"worker count");
    std::vector<unsigned char> work(plan.work_size);
    plan.work_data=work.data();
    plan.use_ref=spec==reference;
    const auto quant=ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
    const auto dot=ggml_get_type_traits_cpu(GGML_TYPE_MXFP4)->vec_dot;
    const bool paired=llmcpu_use_pairs(GGML_TYPE_MXFP4,k,stride,64,1);
    std::vector<block_q8_0> q(n*slots*blocks);
    std::vector<float> expected(n*fan*k);
    // Keep all pointers fixed while changing the input bytes and routing.
    for (int rep=0;rep<(enabled ? 2 : 1);++rep) {
        std::memset(src->data,0x55,ggml_nbytes(src));
        std::memset(table->data,0xff,ggml_nbytes(table));
        std::fill(expected.begin(),expected.end(),0);
        for (int t=0;t<n;++t) {
            IDs order{0,2,31,1};
            if (spec==duplicate) order[0]=order[1];
            if (spec==masked) order[2]=-1;
            if (spec==blank) order.fill(-1);
            std::rotate(order.begin(),order.begin()+((rep+t)%fan),order.end());
            std::memcpy(static_cast<char *>(ids->data)+t*ids->nb[1],order.data(),fan*sizeof(int));
            for (int s=0;s<slots;++s) {
                auto * p=static_cast<char *>(x->data)+t*x->nb[2]+s*x->nb[1];
                auto * a=q.data()+(t*slots+s)*blocks;
                if (direct) {
                    for (int b=0;b<blocks;++b) {
                        a[b].d=uint16_t(0x1800+word()%0x1000);
                        for (auto & val:a[b].qs) val=int8_t(int(word()%255)-127);
                    }
                    if (spec==poison && s==(slots==1 ? 0 : 1+rep))
                        a[rep ? 0 : blocks-1].qs[rep ? 0 : 31]=-128;
                    std::memcpy(p,a,blocks*sizeof(*a));
                } else {
                    auto * f=reinterpret_cast<float *>(p);
                    for (int i=0;i<k;++i) f[i]=float(int(word()%8193)-4096)/4096.f;
                    quant(f,a,k);
                }
            }
            for (int s=0;s<fan;++s) {
                int e=order[s];
                if (e<0) continue;
                auto * a=q.data()+(t*slots+s%slots)*blocks;
                auto * y=expected.data()+(t*fan+s)*k;
                for (int r=0;r<k;++r) {
                    dot(k,y+r,0,model.base+e*bytes+r*stride,0,a,0,1);
                    if (factors) y[r]*=static_cast<const float *>(factors->data)[e];
                }
            }
        }
        all=0; attempted=0; begun=0; tickets=0;
        std::memset(out->data,0xa5,ggml_nbytes(out));
        check(ggml_graph_compute(graph,&plan)==GGML_STATUS_SUCCESS,"graph");
        ++graphs;
        const bool eligible=enabled && spec!=reference && spec!=scale && spec!=prompt;
        const int single=spec==blank ? 0 : spec==masked ? 3 : spec==duplicate ? 2 : 4;
        const int invalid=spec==poison ? (slots==1 ? 4 : 1) : 0;
        const int ready=eligible ? single-invalid : 0;
        check(attempted.load()==(eligible ? single*workers : 0),"preparation attempts");
        check(begun.load()==ready*workers && tickets.load()==ready*45,"selected worker or strips");
        if (spec==plain || spec==quantized || spec==poison) {
            int want=eligible ? single*workers+45*invalid : paired ? 180 : 0;
            if (all.load()!=want) {
                std::fprintf(stderr,"workers=%d slots=%d spec=%d enabled=%d got=%d want=%d\n",
                             workers,slots,int(spec),int(enabled),all.load(),want);
                check(false,"underlying assembly count");
            }
            if (spec==plain && rep==0)
                std::printf("workers=%d slots=%d prepares=%d tickets=%d\n",workers,slots,all.load(),tickets.load());
        }
        const auto * observed=static_cast<const float *>(out->data);
        for (size_t j=0;j<expected.size();++j) if (std::memcmp(&expected[j],observed+j,4)) {
            std::fprintf(stderr,"workers=%d slots=%d spec=%d rep=%d index=%zu want=%a got=%a\n",
                         workers,slots,int(spec),rep,j,expected[j],observed[j]);
            check(false,"FP32 outputs");
        }
        checked+=int(expected.size());
        admitted+=tickets.load();
        mixed+=int(eligible && slots==4 && spec==poison);
    }
    ggml_free(ctx);
}

int main(int argc,char ** argv) {
    check(argc==2 && (!std::strcmp(argv[1],"1") || !std::strcmp(argv[1],"0")),"expected 0 or 1");
    const bool enabled=argv[1][0]=='1';
    ggml_cpu_init();
    Model model;
    for (int n:{1,3}) {
        auto cfg=ggml_threadpool_params_default(n);
        cfg.cpumask[0]=true;
        if (n==3) cfg.cpumask[2]=cfg.cpumask[4]=true;
        cfg.strict_cpu=true;
        auto pool=ggml_threadpool_new(&cfg);
        check(pool,"pool");
        for (int slots:{1,4}) for (Case spec:{plain,quantized,poison,duplicate,masked,blank,scale,reference,prompt}) {
            if (!enabled && spec!=plain && spec!=poison) continue;
            exercise(model,pool,n,slots,spec,enabled);
        }
        ggml_threadpool_free(pool);
    }
    check(enabled ? mixed==4 && admitted>0 : !mixed && !admitted,"activation coverage");
    std::printf("PASS enabled=%d graphs=%d FP32=%d prepared_tickets=%d mixed=%d\n",
                int(enabled),graphs,checked,admitted,mixed);
}
