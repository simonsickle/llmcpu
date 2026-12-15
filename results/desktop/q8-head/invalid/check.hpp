#pragma once
#include "head.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

extern "C" void stock_q8(int,float *,size_t,const void *,size_t,const void *,size_t,int);
using h50::byte;
[[noreturn]] static void fail(const char *msg,int k=-1,int m=-1,int n=-1,int i=-1) {
    std::fprintf(stderr,"FAIL %s width=%d rows=%d inputs=%d at=%d\n",msg,k,m,n,i);
    std::exit(1);
}
static void compare(const float *out,const float *ref,int k,int m,int n,const char *name) {
    if (!std::memcmp(out,ref,size_t(m)*n*4)) return;
    for (int i=0;i<m*n;++i) if (std::memcmp(out+i,ref+i,4)) {
        std::fprintf(stderr,"%s received %a expected %a\n",name,out[i],ref[i]);
        fail("different FP32 bits",k,m,n,i);
    }
    fail("memcmp");
}
static void reference(const byte *weights,const byte *x,float *out,int k,int m,int n) {
    const size_t stride=k/32*34;
    for (int j=0;j<n;++j)
        for (int i=0;i<m;++i)
            stock_q8(k,out+j*m+i,0,weights+i*stride,0,x+j*stride,0,1);
}
struct Guard {
    byte *base,*end;
    size_t bytes;
    explicit Guard(size_t n) {
        const size_t page=size_t(sysconf(_SC_PAGESIZE));
        bytes=((n+page-1)/page+2)*page;
        base=static_cast<byte *>(mmap(nullptr,bytes,PROT_NONE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0));
        if (base==MAP_FAILED || mprotect(base+page,bytes-2*page,PROT_READ|PROT_WRITE)) fail("mmap");
        end=base+bytes-page;
    }
    ~Guard() { munmap(base,bytes); }
};
static void fill_guard(byte *base,int count,std::mt19937 &g,int kind,bool input) {
    const uint16_t half[]={0,0x8000,1,0x8001,0x3c00,0xbc00,0x7bff,0xfbff};
    for (int b=0;b<count;++b) {
        byte *q=base+b*34;
        const auto d=kind==0 ? uint16_t((g()&0x8000)|(g()%0x7c00)) :
                     kind==1 ? half[g()%8] : kind==2 ? half[6] :
                     kind==3 ? half[4+(g()&1)] : half[g()&1];
        std::memcpy(q,&d,2);
        for (int i=0;i<32;++i) {
            const int v=kind==2 ? (input ? -127 : -128) :
                        kind==3 ? ((b+i)&1 ? 127 : (input ? -127 : -128)) :
                        input ? int(g()%255)-127 : int(g()%256)-128;
            q[2+i]=byte(v);
        }
    }
}

static void guards() {
    constexpr int rows=32*5;
    constexpr size_t max=rows*34*256;
    Guard weights(max),scratch(max),inputs(4*34*256),outputs(4*(rows+7)*4+4);
    std::mt19937 g(515431);
    const unsigned old=_mm_getcsr();
    ggml_compute_params p{};
    p.nth=1;
    uint64_t count=0,scores=0,declines=0;
    for (int k:{16,17,32,90,255,256})
    for (int n:{1,2,4})
    for (int kind=0;kind<5;++kind) {
        const int m=kind%2 ? 32 : rows;
        const int ld=m+(kind%2 ? 7 : 0);
        const size_t bytes=m*34*k;
        auto *a=weights.end-bytes;
        auto *x=inputs.end-n*k*34;
        auto *y=reinterpret_cast<float *>(outputs.end)-ld*n;
        fill_guard(a,k*m,g,kind,false);
        fill_guard(x,k*n,g,kind,true);
        h50::Panel v{a,scratch.end-bytes,bytes,bytes,m,k,false};
        if (!h50::pack(v)) fail("pack");
        v.valid=true;
        auto run=[&]() {
            return h50::execute(v,&p,m,n,k,a,k,x,k,y,ld,
                    GGML_TYPE_Q8_0,GGML_TYPE_Q8_0,GGML_TYPE_F32,nullptr);
        };
        std::vector<float> ref(m*n);
        for (int r:{_MM_ROUND_NEAREST,_MM_ROUND_DOWN,_MM_ROUND_UP,_MM_ROUND_TOWARD_ZERO}) {
            _MM_SET_ROUNDING_MODE(r);
            std::fill_n(y-1,ld*n+1,-456.f);
            reference(a,x,ref.data(),k*32,m,n);
            if (!run()) fail("guarded execute");
            for (int j=0;j<n;++j) {
                compare(y+j*ld,ref.data()+j*m,k*32,m,1,n==1?"one":"pair");
                for (int i=m;i<ld;++i) if (y[j*ld+i]!=-456.f) fail("output padding");
            }
            if (y[-1]!=-456.f) fail("output prefix");
            ++count;
            scores+=m*n;
        }
        _mm_setcsr(old);
        std::fill_n(y-1,ld*n+1,-456.f);
        auto reject=[&]() {
            if (run() || !std::all_of(y-1,y+ld*n,[](float f){return f==-456.f;}))
                fail("decline without stores");
            ++declines;
        };
        for (int j=0;j<n;++j) {
            byte &last=x[(j+1)*k*34-1];
            const auto saved=last;
            last=128;
            reject();
            last=saved;
        }
        x[(n*k-1)*34+1]=0x7c;
        reject();
        x[(n*k-1)*34+1]=0x3c;
        p.use_ref=true; reject(); p.use_ref=false;
        v.source=a+1; reject(); v.source=a;
        --v.bytes; reject(); ++v.bytes;
        --v.rows; reject(); ++v.rows;
        ++v.data; reject(); --v.data;
        v.valid=false; reject();
        a[bytes-33]=0xfc;
        if (h50::pack(v)) fail("nonfinite weight");
    }
    std::printf("PASS guarded comparisons=%llu FP32=%llu declines=%llu\n",
        (unsigned long long) count,(unsigned long long) scores,(unsigned long long) declines);
}
