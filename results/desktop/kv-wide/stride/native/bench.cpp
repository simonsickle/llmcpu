// Measures split partials only. It never opens weights or computes a token.
#include "ops.h"
#include "ggml-cpu.h"
#include "ggml-cpu-impl.h"
#include "vec.h"
#include "cpu.hpp"
#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>
#include <time.h>
#include <sched.h>
#include "helpers.inc"

namespace {
constexpr int H=16,G=8,D=128,cap=4096,workers=3,step=D+2,pitch=workers*step;
constexpr int layers=8;
using Part=std::array<float,16+H*pitch+16>;
using Parts=std::array<Part,layers>;
static void need(bool ok,const char * note) {
    if (!ok) {
        std::fprintf(stderr,"Failed %s\n",note);
        std::exit(1);
    }
}
static bool same(const Part & a,const Part & b) {
    return !std::memcmp(a.data(),b.data(),sizeof(float)*a.size());
}

struct alignas(4096) Layer {
    ggml_fp16_t key[cap*G*D],value[cap*G*D],mask[cap];
    alignas(64) float query[H*(D+7)];
    ggml_tensor q{},k{},v{},m{},dst{};

    void set(int padded,int visible,int seed,int kind) {
        need(padded<=cap && visible<=padded,"shape");
        const int qs=D+(kind==1 ? 7 : 0);
        uint32_t state=uint32_t(seed)+101;
        auto sample=[&]() -> ggml_fp16_t {
            state^=state<<13; state^=state>>17; state^=state<<5;
            // Signed finite FP16, absolute values from 1/8 through just below 2.
            return ggml_fp16_t((state&0x8fffU)|0x3000U);
        };
        for (int i=0;i<qs*H;++i)
            query[i]=kind==2 ? (i%2 ? -0.f : 0.f) :
                     kind==3 ? 0.5f : _cvtsh_ss(sample());
        for (int row=0;row<padded;++row) {
            mask[row]=row<visible ? 0 : 0xfc00;
            for (int i=row*G*D;i<(row+1)*G*D;++i) {
                key[i]=row>=visible ? 0x7e01 : kind==3 ? ggml_fp16_t(0x2000+row) : sample();
                value[i]=row>=visible ? 0x7e02 : i%67==0 ? 0x8000 : sample();
            }
        }
        auto shape=[](ggml_tensor & t,ggml_type ty,void * data,int a,int b,int c,
                      size_t s0,size_t s1,size_t s2,size_t s3) {
            t.data=data; t.type=ty;
            t.ne[0]=a; t.ne[1]=b; t.ne[2]=c; t.ne[3]=1;
            t.nb[0]=s0; t.nb[1]=s1; t.nb[2]=s2; t.nb[3]=s3;
        };
        shape(k,GGML_TYPE_F16,key,D,padded,G,2,D*G*2,D*2,D*G*cap*2);
        shape(v,GGML_TYPE_F16,value,D,padded,G,2,D*G*2,D*2,D*G*cap*2);
        shape(q,GGML_TYPE_F32,query,D,1,H,4,qs*4,qs*4,qs*H*4);
        shape(m,GGML_TYPE_F16,mask,padded,1,1,2,padded*2,padded*2,padded*2);
        shape(dst,GGML_TYPE_F32,nullptr,D,H,1,4,D*4,H*D*4,H*D*4);
        dst.src[0]=&q; dst.src[1]=&k; dst.src[2]=&v; dst.src[3]=&m;
        const float params[]={1.f/std::sqrt(float(D)),0.f,0.f};
        std::memcpy(dst.op_params,params,sizeof(params));
    }

    __attribute__((noinline,noclone)) bool split(int arm,int worker,Part & out) {
        ggml_compute_params p{};
        p.ith=worker; p.nth=workers;
        if (!kv512::eligible(&p,&dst)) return false;
        const int group=kv_group_width(&dst,1);
        if (group!=2) return false;
        const int count=int(k.ne[1]);
        const int chunk=(count+workers-1)/workers;
        const int begin=worker*chunk,end=std::min(begin+chunk,count);
        return kv_grouped(arm,&dst,begin,end,out.data()+16+worker*step,pitch,0,1,group,true);
    }

    void run(int arm,Part & out) {
        for (int i=0;i<workers;++i) need(split(arm,i,out),"unexpected fallback");
    }
};

void guards() {
    auto layer=std::make_unique<Layer>();
    constexpr int shapes[][3]={
        {2304,2049,0},{2304,2050,1},{2304,2304,2},{2560,2465,3},
        {3328,3295,1},{3584,3584,2},{3840,3585,0},{4096,2049,3},
        {4096,4096,0},{4096,4095,1},{4096,2732,3},{4096,2733,0}
    };
    int records=0;
    for (auto & c:shapes) {
        layer->set(c[0],c[1],records,c[2]);
        Part ref,b,a;
        ref.fill(-33.5f); a=ref; b=ref;
        for (int worker=0;worker<workers;++worker) {
            need(layer->split(0,worker,ref),"reference");
            need(layer->split(1,worker,a) && same(a,ref),"head-major values");
            need(layer->split(2,worker,b) && same(b,ref),"block-major values");
            const int chunk=(c[0]+workers-1)/workers;
            for (int head=0;head<H;++head) {
                const auto * r=ref.data()+16+head*pitch+worker*step;
                if (worker*chunk>=c[1]) {
                    need(r[0]==-INFINITY && r[1]==0.f,"empty chunk");
                    for (int d=0;d<D;++d) need(r[2+d]==0.f,"empty sum");
                } else {
                    need(std::isfinite(r[0]) && r[1]>=1.f,"visible sum");
                    for (int d=0;d<D;++d) need(std::isfinite(r[2+d]),"visible coordinate");
                }
            }
            ++records;
        }
    }
    layer->set(2304,2049,17,0);
    int declined=0;
    auto rejects=[&](bool original_ok) {
        for (int arm:{1,2}) {
            Part x,y;
            x.fill(9.25f); y=x;
            need(!layer->split(arm,0,y) && same(x,y),"unexpected store");
            need(layer->split(0,0,x)==original_ok,"control disposition");
            if (original_ok)
                need(layer->split(0,0,y) && same(x,y),"fallback result");
            ++declined;
        }
    };
    for (auto m:{0xfc00,0x8000,0x3000,0xbc00}) {
        layer->mask[211]=ggml_fp16_t(m);
        rejects(true);
    }
    layer->mask[211]=0;
    layer->mask[2048]=0xfc00;
    rejects(false);
    layer->mask[2048]=0;
    const float cap_value=5.f;
    std::memcpy(layer->dst.op_params+2,&cap_value,sizeof(cap_value));
    rejects(false);
    layer->set(2304,2049,17,0);
    layer->key[128*7]=0x7e05;
    rejects(false);
    std::printf("PASS %d worker chunks, %d FP32 per arm, %d explicit declines\n",records,records*H*step,declined);
}

static long long stamp(clockid_t clock) {
    struct timespec t;
    need(clock_gettime(clock,&t)==0,"clock");
    return 1000000000LL*t.tv_sec+t.tv_nsec;
}
static void timed(int padded,int visible) {
    int cpu=sched_getcpu();
    cpu_set_t affinity;
    CPU_ZERO(&affinity);
    need(cpu>=0 && sched_getaffinity(0,sizeof(affinity),&affinity)==0 &&
         CPU_COUNT(&affinity)==1 && CPU_ISSET(cpu,&affinity),"pin exactly one CPU");
    std::array<std::unique_ptr<Layer>,layers> inputs;
    Parts base{},work;
    for (int i=0;i<layers;++i) {
        inputs[i]=std::make_unique<Layer>();
        inputs[i]->set(padded,visible,i+539,0);
        base[i].fill(-8.f);
        inputs[i]->run(0,base[i]);
    }
    auto one=[&](int arm,int round,int place) {
        for (auto & a:work) a.fill(-8.f);
        const auto a=stamp(CLOCK_THREAD_CPUTIME_ID),b=stamp(CLOCK_MONOTONIC_RAW);
        for (int i=0;i<layers;++i) inputs[i]->run(arm,work[i]);
        const auto c=stamp(CLOCK_MONOTONIC_RAW),d=stamp(CLOCK_THREAD_CPUTIME_ID);
        need(c>b && d>a && sched_getcpu()==cpu,"timing");
        for (int i=0;i<layers;++i) need(same(base[i],work[i]),"timing output");
        std::printf("interval %d %d %d %d %d %d %lld %lld\n",cpu,padded,visible,round,place,arm,c-b,d-a);
    };
    for (int i=0;i<3;++i) one(i,-1,i);
    // Every pair appears in both orders. Reverse all six rotations on repeat.
    constexpr int orders[6][3]={{0,1,2},{1,2,0},{2,0,1},{0,2,1},{2,1,0},{1,0,2}};
    for (int r=0;r<12;++r)
        for (int p=0;p<3;++p) one(orders[r%6][r<6 ? p : 2-p],r,p);
    std::printf("PASS %d visible rows, %d layers, 12 rotations, all partials exact\n",visible,layers);
}
}

int main(int argc,char ** argv) {
    need(argc==2,"--guard, --off or --time");
    ggml_cpu_init();
    if (std::strcmp(argv[1],"--off")==0) {
        auto x=std::make_unique<Layer>();
        x->set(2304,2049,7,0);
        for (int arm=0;arm<3;++arm) {
            Part out,ref;
            ref.fill(-1.f); out=ref;
            need(!x->split(arm,0,out) && same(out,ref),"disabled");
        }
        std::puts("PASS unavailable");
        return 0;
    }
    need(llmcpu_avx512() && llmcpu_use_f32(),"CPU dispatch");
    guards();
    if (std::strcmp(argv[1],"--time")==0) {
        timed(2304,2049);
        timed(3840,3585);
    } else need(std::strcmp(argv[1],"--guard")==0,"--guard, --off or --time");
    return 0;
}
