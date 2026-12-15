#include <cstddef>
#include "repack.h"
#include "q8single.hpp"
#include <algorithm>
#include <cstdio>
#include <immintrin.h>
#include <new>
#include <random>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

extern "C" void stock_q8(int,float *,size_t,const void *,size_t,const void *,size_t,int);
using namespace single62;
static_assert(sizeof(block_q8_0)==34 && sizeof(Panel)==12288);

static void require(bool ok,const char *why) {
    if (!ok) {
        std::fprintf(stderr,"guard failed: %s\n",why);
        std::exit(2);
    }
}
template<typename T> struct Guarded {
    size_t total;
    unsigned char *mem;
    T *v;
    explicit Guarded(size_t n) {
        const auto page=size_t(sysconf(_SC_PAGESIZE));
        total=((n*sizeof(T)+page-1)/page+2)*page;
        mem=static_cast<unsigned char *>(mmap(nullptr,total,PROT_NONE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0));
        require(mem!=MAP_FAILED && !mprotect(mem+page,total-2*page,PROT_READ|PROT_WRITE),"guard page");
        v=reinterpret_cast<T *>(mem+total-page-n*sizeof(T));
        for (size_t i=0;i<n;++i) ::new (v+i) T{};
    }
    ~Guarded() { munmap(mem,total); }
};

int main(int argc,char **argv) {
    ggml_cpu_init();
    require(argc==2 && (!std::strcmp(argv[1],"on") || !std::strcmp(argv[1],"off")),"on|off");
    const bool enabled=!std::strcmp(argv[1],"on");
    require(available()==enabled,"CPU/environment gate");
    auto opts=ggml_threadpool_params_default(1);
    auto *pool=ggml_threadpool_new(&opts);
    require(pool,"pool");
    constexpr float sentinel=-3.125f;
    const unsigned saved=_mm_getcsr();
    size_t scores=0,declines=0,replacements=0;
    auto no_ticket=[](int) { require(false,"declined but claimed work"); };
    std::mt19937 gen(621904);
    struct Shape {int m,k;};
    for (Shape s:{Shape{768,16},Shape{772,32},Shape{3072,90},Shape{3076,128}}) {
        const int m=s.m,k=s.k;
        Guarded<block_q8_0> w(size_t(k)*m),x(k);
        Guarded<float> dst(m+1);
        Guarded<Panel> scratch(1);
        for (int i=0;i<k*m;++i) {
            auto &b=w.v[i];
            b.d=uint16_t((gen()&0x8000)|(0x1400+gen()%0x1800));
            for (auto &a:b.qs) a=int8_t(gen());
            b.qs[0]=-128;
        }
        w.v[0].d=0x8000;
        w.v[1].d=0;
        w.v[k-1].qs[31]=-127;
        for (int i=0;i<k;++i) {
            x.v[i].d=uint16_t(0x1800+gen()%0x1400);
            for (auto &a:x.v[i].qs) a=int8_t(int(gen()%255)-127);
        }
        ggml_compute_params p{};
        p.nth=3;
        p.threadpool=pool;
        const Inputs z{&p,m,1,k,w.v,k,x.v,k,dst.v+1,m,GGML_TYPE_Q8_0,GGML_TYPE_Q8_0,GGML_TYPE_F32,nullptr};
        std::vector<float> ref(m+1,sentinel);
        auto refuse=[&](Inputs q,Panel *buf,int grain,bool prepare=true) {
            ggml_threadpool_chunk_set(pool,3);
            std::fill_n(dst.v,m+1,sentinel);
            require(!attempt(q,buf,prepare,grain,no_ticket),"unexpected acceptance");
            require(ggml_threadpool_chunk_add(pool,0)==3,"ticket changed before decline");
            require(std::all_of(dst.v,dst.v+m+1,[](float v){return v==-3.125f;}),"output touched on decline");
            ++declines;
        };
        if (!enabled) {
            refuse(z,scratch.v,normal);
            break;
        }
        refuse(z,nullptr,normal);
        refuse(z,scratch.v,0);
        auto invalid=[&](auto change) { auto q=z; change(q); refuse(q,scratch.v,normal); };
        invalid([](auto &q){q.x=nullptr;});
        invalid([](auto &q){q.y=nullptr;});
        invalid([](auto &q){q.a=nullptr;});
        invalid([](auto &q){q.p=nullptr;});
        invalid([](auto &q){q.extra=q.x;});
        invalid([](auto &q){q.n=2;});
        invalid([](auto &q){q.at=GGML_TYPE_Q4_0;});
        invalid([](auto &q){q.bt=GGML_TYPE_F32;});
        invalid([](auto &q){q.ct=GGML_TYPE_F16;});
        invalid([](auto &q){++q.lda;});
        invalid([](auto &q){--q.ldb;});
        invalid([](auto &q){--q.ldc;});
        invalid([](auto &q){q.m=764;});
        invalid([](auto &q){q.k=q.lda=129;});
        p.use_ref=true; refuse(z,scratch.v,normal); p.use_ref=false;
        p.ith=3; refuse(z,scratch.v,normal); p.ith=0;
        p.nth=1; refuse(z,scratch.v,normal); p.nth=3;
        p.threadpool=nullptr; refuse(z,scratch.v,normal); p.threadpool=pool;
        llmcpu_set_verify({1,1,15,0,nullptr,nullptr});
        refuse(z,scratch.v,normal);
        llmcpu_set_verify({});
        auto reference=[&] {
            for (int i=0;i<m;++i)
                stock_q8(32*k,ref.data()+1+i,0,w.v+size_t(i)*k,0,x.v,0,1);
        };
        auto check=[&](int grain,bool prepare,bool reuse_ok,Panel *buf) {
            std::fill_n(dst.v,m+1,sentinel);
            ggml_threadpool_chunk_set(pool,3);
            // One worker drains all extra tickets before the other two start.
            for (p.ith=2;p.ith>=0;--p.ith) {
                const bool used=attempt(z,buf,prepare,grain,[](int){});
                require(used==reuse_ok,"admission changed");
                if (!used)
                    require(llmcpu_dense(&p,m,1,k,w.v,k,x.v,k,dst.v+1,m,
                            GGML_TYPE_Q8_0,GGML_TYPE_Q8_0,GGML_TYPE_F32),"linked fallback");
            }
            p.ith=0;
            const llmcpu::Q8RowPlan plan(m,3,8,reuse_ok?grain:normal);
            const int final_count=3+(p.threadpool ? plan.jobs : 0);
            require(ggml_threadpool_chunk_add(pool,0)==final_count,"wrong final ticket counter");
            require(!std::memcmp(ref.data(),dst.v,(m+1)*sizeof(float)),"wrong scores or prefix sentinel");
            scores+=m;
        };
        for (unsigned rounding:{0u,0x2000u,0x4000u,0x6000u}) {
            _mm_setcsr((saved&~0x603fu)|rounding);
            reference();
            check(normal,true,true,scratch.v);
            const auto old=ref;
            // Preserve the activation pointer and scratch, replace its bytes.
            x.v[0].d^=0x8000;
            x.v[0].qs[0]=x.v[0].qs[0]==127 ? -127 : 127;
            reference();
            require(std::memcmp(ref.data(),old.data(),(m+1)*sizeof(float))!=0,"ineffective replacement");
            check(normal,true,true,scratch.v);
            ++replacements;
            check(normal,true,false,nullptr);
            p.threadpool=nullptr; check(normal,true,false,scratch.v); p.threadpool=pool;
            if (m>=3*2*wide) {
                check(wide,true,true,scratch.v);
                check(wide,false,true,nullptr);
            }
            auto &last=x.v[k-1].qs[31];
            const auto prior=last;
            last=-128;
            for (p.ith=0;p.ith<3;++p.ith) {
                refuse(z,scratch.v,normal);
                if (m>=3*2*wide) {
                    refuse(z,scratch.v,wide);
                    refuse(z,nullptr,wide,false);
                }
            }
            p.ith=0;
            reference();
            check(normal,true,false,scratch.v);
            last=prior;
            reference();
            check(normal,true,true,scratch.v);
            require((_mm_getcsr()&~0x3fu)==((saved&~0x603fu)|rounding),"rounding changed");
        }
    }
    _mm_setcsr(saved);
    ggml_threadpool_free(pool);
    std::printf("PASS q8-single enabled=%d scores=%zu declines=%zu replacements=%zu\n",
                int(enabled),scores,declines,replacements);
}
