// Standalone Linux end-of-buffer tests for the opt-in Q4_0 tail entry.
#include <cstddef>
#include "repack.h"
#include "ggml-cpu.h"
#include "rows.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <new>
#include <random>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

static_assert(sizeof(block_q4_0)==18 && sizeof(block_q8_0)==34 && sizeof(llmcpu_row)==16);
[[noreturn]] static void fail(const char * what,int k=0,int m=0,int n=0) {
    std::fprintf(stderr,"guard failure %s k=%d m=%d n=%d\n",what,k,m,n);
    std::exit(1);
}
template<class T>
struct Guard {
    size_t bytes;
    unsigned char *base;
    T *data;
    explicit Guard(size_t count) {
        const size_t page=size_t(sysconf(_SC_PAGESIZE));
        bytes=((count*sizeof(T)+page-1)/page+2)*page;
        base=static_cast<unsigned char *>(mmap(nullptr,bytes,PROT_NONE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0));
        if (base==MAP_FAILED || mprotect(base+page,bytes-2*page,PROT_READ|PROT_WRITE)) fail("mmap");
        data=reinterpret_cast<T *>(base+bytes-page-count*sizeof(T));
        for (size_t i=0;i<count;++i) ::new (data+i) T{};
    }
    ~Guard() { munmap(base,bytes); }
    Guard(const Guard &)=delete;
    Guard &operator=(const Guard &)=delete;
};

int main(int argc,char **argv) {
    ggml_cpu_init();
    const int mode=llmcpu_q40_tail_mode();
    if (argc!=2 || std::atoi(argv[1])!=mode) fail("unexpected admission");
    const auto stock=ggml_get_type_traits_cpu(GGML_TYPE_Q4_0)->vec_dot;
    const unsigned saved=_mm_getcsr();
    std::mt19937 g(540311);
    size_t scores=0, accepted=0, declines=0;
    struct Shape { int k,m; };
    for (auto shape : {Shape{1,16},Shape{32,17},Shape{48,128},Shape{128,31},
                       Shape{280,32},Shape{280,60},Shape{280,96},Shape{280,97},Shape{280,128}}) {
        const int k=shape.k,m=shape.m,pitch=m+1;
        if (!mode && !(k==1 || (k==280 && m==32))) continue;
        Guard<block_q4_0> weights(k*m);
        for (int i=0;i<k*m;++i) {
            auto &a=weights.data[i];
            a.d=uint16_t((g()&0x8000)|(g()%0x4900));
            for (auto &v:a.qs) v=uint8_t(g());
        }
        for (int n:{11,12,13,14,15,16,27,28,29,30,31,32,44,45,46,47,60,61,62,63,64}) {
            if (!mode && n!=15) continue;
            Guard<block_q8_0> x(k*n);
            Guard<llmcpu_row> v(n);
            Guard<float> output(pitch*n);
            std::vector<float> empty(pitch*n,-912.f),ref=empty;
            for (int i=0;i<k*n;++i) {
                auto &b=x.data[i];
                b.d=uint16_t((g()&0x8000)|(g()%0x4900));
                for (auto &q:b.qs) q=int8_t(int(g()%255)-127);
            }
            for (int j=0;j<n;++j)
                v.data[j]={reinterpret_cast<const char *>(x.data+j*k),output.data+1+pitch*(n-1-j)};
            auto call=[&]() {
                std::copy(empty.begin(),empty.end(),output.data);
                return llmcpu_q40_tail512(k,reinterpret_cast<const char *>(weights.data),
                                          k*18,m,v.data,n);
            };
            auto decline=[&]() {
                if (call() || std::memcmp(empty.data(),output.data,empty.size()*4))
                    fail("decline wrote a score",k,m,n);
                ++declines;
            };
            const int groups=(n+15)/16;
            const bool fits=k==280 ? (groups==1 || (groups==2 && m<=96))
                                    : k*208+groups*(576*k+64*m)<=147456;
            if (!(mode&(k==280 ? 2 : 1)) || n%16<12 || !fits) {
                decline();
                continue;
            }
            for (unsigned round=0;round<4;++round) {
                _mm_setcsr(0x1f80|(round<<13));
                for (int j=0;j<n;++j) for (int i=0;i<m;++i)
                    stock(32*k,ref.data()+1+pitch*(n-1-j)+i,0,weights.data+i*k,0,x.data+j*k,0,1);
                if (call()!=n || std::memcmp(ref.data(),output.data,ref.size()*4))
                    fail("FP32 or output padding",k,m,n);
                scores+=size_t(m)*n;
                ++accepted;
                auto &last=x.data[n*k-1].qs[31];
                const auto old=last;
                last=-128;
                decline();
                last=old;
            }
        }
    }
    _mm_setcsr(saved);
    std::printf("PASS protected Q4_0 mode=%d scores=%zu accepted=%zu declines=%zu\n",
                mode,scores,accepted,declines);
}
