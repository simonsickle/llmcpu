// Linux linker instrumentation for a build of the actual GGML row ticket.
// Production code contains neither the counters nor the bypass.
#include "cpu.hpp"
#include "repack.h"
#include "ggml-cpu.h"
#include "ggml-cpu-impl.h"
#include "rows.h"
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <random>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

extern "C" {
void stock_q6k(int,float *,size_t,const void *,size_t,const void *,size_t,int);
bool __real_llmcpu_q6_gemv(int64_t,const char *,size_t,const void *,float *,int64_t);
void __real_llmcpu_q6_gemv_512(int,float *,const void *,const void *,int,size_t);
void __real_llmcpu_q6k_512(int,float *,const void *,const void *);
}

static void need(bool ok,const char *name,int a=0,int b=0) {
    if(ok)return;
    std::fprintf(stderr,"Failure %s (%d, %d)\n",name,a,b);
    std::exit(2);
}

static bool enabled;
static std::mt19937 bits(134);
static std::atomic<int> offered{0},eligible{0},grouped{0},single{0};
static std::atomic<bool> bypass{false};

static void reset_counts() {
    offered=0;
    eligible=0;
    grouped=0;
    single=0;
}

extern "C" bool __wrap_llmcpu_q6_gemv(int64_t width,const char *weights,size_t stride,
                                        const void *input,float *out,int64_t rows) {
    need(rows>0 && rows<INT32_MAX,"GGML ticket");
    offered+=int(rows);
    eligible+=int(rows)/4*4;
    if(bypass)return false;
    const bool taken=__real_llmcpu_q6_gemv(width,weights,stride,input,out,rows);
    need(taken==(enabled && rows>=4),"GGML gate",taken,int(rows));
    return taken;
}

extern "C" void __wrap_llmcpu_q6_gemv_512(int k,float *out,const void *weights,const void *input,
                                            int rows,size_t stride) {
    need(enabled && !bypass && k>0 && rows>=4 && rows%4==0 &&
         stride>=size_t(k)*sizeof(block_q6_K),"assembly entry",k,rows);
    grouped+=rows;
    __real_llmcpu_q6_gemv_512(k,out,weights,input,rows,stride);
}

extern "C" void __wrap_llmcpu_q6k_512(int k,float *out,const void *weights,const void *input) {
    ++single;
    __real_llmcpu_q6k_512(k,out,weights,input);
}

// Terminate each input and output immediately before a protected page.
template<class T>
struct Guard {
    char *base;
    size_t size;
    T *p;
    explicit Guard(size_t n) {
        const size_t page=size_t(sysconf(_SC_PAGESIZE)),bytes=n*sizeof(T);
        size=((bytes+page-1)/page+1)*page;
        base=static_cast<char *>(mmap(nullptr,size,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0));
        need(base!=MAP_FAILED && mprotect(base+size-page,page,PROT_NONE)==0,"guard pages");
        p=::new (base+size-page-bytes) T[n];
    }
    Guard(const Guard&)=delete;
    Guard& operator=(const Guard&)=delete;
    ~Guard(){munmap(base,size);}
};

static void fill(block_q6_K &b) {
    b.d=uint16_t((bits()&0x8000)|(0x1200+bits()%8192));
    for(auto &v:b.ql)v=uint8_t(bits());
    for(auto &v:b.qh)v=uint8_t(bits());
    for(auto &v:b.scales)v=int8_t(bits());
}

static void strips(int k,int m,int pitch,bool sweep=false) {
    const int count=(m-1)*pitch+k, width=k*256;
    const size_t stride=pitch*sizeof(block_q6_K);
    Guard<block_q6_K> w(count);
    Guard<block_q8_K> x(k);
    Guard<float> y(m+1);
    for(int i=0;i<count;i++) {
        auto &b=w.p[i];
        if(!sweep)fill(b);
        else {
            // Across the 65,536 blocks each corresponding byte pair
            // visits all 256 x 256 choices. Neighbors vary by position.
            b.d=0x3c00;
            for(int j=0;j<128;j++)b.ql[j]=uint8_t(i^(73*j));
            for(int j=0;j<64;j++)b.qh[j]=uint8_t((i>>8)^(149*j));
            for(int j=0;j<16;j++)b.scales[j]=int8_t(j*11-97);
        }
    }
    for(int i=0;i<k;i++) {
        auto &b=x.p[i];
        b.d=-0.0123f;
        for(auto &v:b.qs)v=int8_t(bits());
        for(auto &v:b.bsums)v=int16_t(bits());
        b.qs[0]=-128;
        b.qs[255]=127;
        b.bsums[0]=-32768;
        b.bsums[15]=32767;
    }
    std::vector<float> ref(m+1,-7.f);
    std::fill_n(y.p,m+1,-7.f);
    auto *a=reinterpret_cast<const char *>(w.p);
    auto run=__real_llmcpu_q6_gemv;
    reset_counts();
    need(!run(width,nullptr,stride,x.p,y.p+1,m) && !run(width,a,stride,nullptr,y.p+1,m) &&
         !run(width,a,stride,x.p,nullptr,m) && !run(width,a,0,x.p,y.p+1,m) &&
         !run(0,a,stride,x.p,y.p+1,m) && !run(-256,a,stride,x.p,y.p+1,m) &&
         !run(INT64_MAX,a,stride,x.p,y.p+1,m) && !run(width,a,stride,x.p,y.p+1,-1),
         "rejected arguments");
    need(!grouped && !single && !std::memcmp(ref.data(),y.p,ref.size()*sizeof(float)),
         "declined writes",k,m);
    const bool active=enabled && m>=4;
    need(run(width,a,stride,x.p,y.p+1,m)==active,"direct gate",k,m);
    need(grouped==(active ? m/4*4 : 0) && single==(active ? m%4 : 0),"direct counts",k,m);
    if(active)for(int i=0;i<m;i++)
        stock_q6k(width,ref.data()+i+1,0,w.p+i*pitch,0,x.p,0,1);
    need(!std::memcmp(ref.data(),y.p,ref.size()*sizeof(float)),"direct FP32 scores",k,m);
}

// In a pair, bypass only the optional gate for the first execution. The
// second uses the actual candidate. Separately calculate each singleton
// with stock_q6k after the normal b13171 activation conversion.
static void graph(ggml_threadpool *pool,int workers,int k,int m,bool prequant,bool padded,
                  int n=1,bool routed=false,bool use_ref=false) {
    const int width=k*256, slots=routed ? 2 : 1;
    const int pitch=k+(padded ? 1 : 0);
    auto *ctx=ggml_init({4u<<20,nullptr,true});
    auto *w=ggml_new_tensor_3d(ctx,GGML_TYPE_Q6_K,width,m,slots);
    Guard<block_q6_K> weights(pitch*m*slots);
    for(int i=0;i<pitch*m*slots;i++)fill(weights.p[i]);
    w->data=weights.p;
    w->nb[1]=pitch*sizeof(block_q6_K);
    w->nb[2]=m*w->nb[1];
    w->nb[3]=slots*w->nb[2];
    const auto xtype=prequant ? GGML_TYPE_Q8_K : GGML_TYPE_F32;
    auto *x=routed ? ggml_new_tensor_3d(ctx,xtype,width,slots,n) :
                    ggml_new_tensor_2d(ctx,xtype,width,n);
    Guard<float> floats(width*slots*n);
    Guard<block_q8_K> quant(k*slots*n);
    for(int t=0;t<n*slots;t++) {
        float *f=floats.p+width*t;
        for(int i=0;i<width;i++)f[i]=float(int(bits()%65537)-32768)/32768.f;
        ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(f,quant.p+k*t,width);
    }
    x->data=prequant ? static_cast<void *>(quant.p) : static_cast<void *>(floats.p);
    auto *scale=padded ? ggml_new_tensor_1d(ctx,GGML_TYPE_F32,m) : nullptr;
    std::vector<float> factors(m);
    for(int i=0;i<m;i++)factors[i]=(i%2 ? 0.5f : -0.25f);
    if(scale)scale->data=factors.data();
    auto *ids=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,slots,n);
    std::vector<int32_t> experts(n*slots);
    for(int i=0;i<n*slots;i++)experts[i]=i%slots;
    ids->data=experts.data();
    auto *out=routed ? ggml_mul_mat_id(ctx,w,x,ids) : ggml_mul_mat_ext(ctx,w,x,scale,nullptr);
    const int total=m*n*slots;
    Guard<float> output(total);
    out->data=output.p;
    need(ggml_nbytes(out)==total*sizeof(float),"output shape");
    auto *g=ggml_new_graph_custom(ctx,16,false);
    ggml_build_forward_expand(g,out);
    auto plan=ggml_graph_plan(g,workers,pool);
    plan.use_ref=use_ref;
    std::vector<uint8_t> work(plan.work_size+64);
    plan.work_data=reinterpret_cast<uint8_t *>((uintptr_t(work.data())+63)&~uintptr_t(63));
    std::vector<float> prior(total);
    const bool singleton=n==1 && !routed;
    for(bool skip:{true,false}) {
        std::fill_n(output.p,total,skip ? -11.f : -77.f);
        reset_counts();
        bypass=skip;
        need(ggml_graph_compute(g,&plan)==GGML_STATUS_SUCCESS,"graph execution");
        const int rows=singleton && !use_ref ? m : 0;
        need(offered==rows,"offered rows",offered,rows);
        need(!rows || eligible>0,"no complete group");
        const int expected=enabled && !skip ? eligible.load() : 0;
        need(grouped==expected,"accelerated graph rows",grouped,expected);
        if(skip)std::copy_n(output.p,total,prior.data());
        else need(!std::memcmp(output.p,prior.data(),total*sizeof(float)),"GGML pair",k,workers);
    }
    if(singleton)for(int i=0;i<m;i++) {
        float ref;
        stock_q6k(width,&ref,0,weights.p+i*pitch,0,quant.p,0,1);
        if(scale)ref*=factors[i];
        need(!std::memcmp(&ref,output.p+i,sizeof(float)),"GGML vs stock",k,i);
    }
    ggml_free(ctx);
}

int main(int argc,char **argv) {
    need(argc==4,"expected enabled, wide and VNNI");
    enabled=std::atoi(argv[1]);
    ggml_cpu_init();
    need(llmcpu_avx512()==bool(std::atoi(argv[2])) && llmcpu_vnni()==bool(std::atoi(argv[3])),
         "unexpected ISA");
    for(int k:{1,2,6,10,35,38,61,129})for(int pitch:{k,k+1})
        for(int m:{1,3,4,5,6,7,64,171})strips(k,m,pitch);
    if(enabled)strips(1,65536,1,true);
    int pairs=0;
    for(int nth:{1,3,4}) {
        auto options=ggml_threadpool_params_default(nth);
        options.poll=0;
        auto *pool=ggml_threadpool_new(&options);
        if(nth==1) {
            for(int k:{6,10,35,38})for(bool packed:{false,true})for(bool pad:{false,true}) {
                graph(pool,nth,k,67,packed,pad);
                ++pairs;
            }
        } else {
            for(int k:{6,10}) {
                graph(pool,nth,k,1027,true,false);
                graph(pool,nth,k,67,false,true);
                pairs+=2;
            }
        }
        if(nth!=4) {
            graph(pool,nth,6,67,false,false,1,false,true);
            graph(pool,nth,6,76,false,false,2);
            graph(pool,nth,6,76,false,false,9);
            graph(pool,nth,6,76,false,false,1,true);
            pairs+=4;
        }
        ggml_threadpool_free(pool);
    }
    need(pairs==32,"GGML pair count");
    std::printf("PASS 128 guarded strips, %d byte pairs, 32 GGML pairs\n",enabled ? 65536 : 0);
}
