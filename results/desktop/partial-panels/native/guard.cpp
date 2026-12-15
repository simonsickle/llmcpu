// Compare production tail calls with the linked CPU's original row dot.
// Guard every real column, each weight row, and the final descriptor.
#include <cstddef>
#include "repack.h"
#include "ggml-cpu.h"
#include "ggml-cpu-impl.h"
#include "ggml-backend.h"
#include "rows.h"
#include "dense_layout.hpp"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <immintrin.h>
#include <random>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

extern "C" void stock_q8(int,float *,size_t,const void *,size_t,const void *,size_t,int);
extern "C" int __real_llmcpu_q8_tail512(int,const char *,size_t,int,const llmcpu_row *,int);
static unsigned calls=0, accepted=0, exact=0, refused=0, matrices=0;
extern "C" int __wrap_llmcpu_q8_tail512(int k,const char *w,size_t s,int m,const llmcpu_row *v,int n) {
    ++calls;
    const int result=__real_llmcpu_q8_tail512(k,w,s,m,v,n);
    accepted+=result!=0;
    return result;
}

namespace {
using byte=unsigned char;
static_assert(sizeof(block_q8_0)==34 && offsetof(block_q8_0,qs)==2);
static int blocks,rows,count;
static constexpr float sentinel=-571.25f;

void require(bool ok,const char *what) {
    if (!ok) {
        std::fprintf(stderr,"FAIL %s k=%d rows=%d n=%d csr=%x calls=%u accepted=%u\n",
                     what,blocks,rows,count,_mm_getcsr(),calls,accepted);
        std::exit(1);
    }
}

struct Guard {
    byte *base;
    size_t stride, page, used, bytes;
    Guard(int count,size_t payload,int offset=0) : used(payload+offset) {
#ifdef _WIN32
        SYSTEM_INFO info{};
        GetSystemInfo(&info);
        page=info.dwPageSize;
#else
        page=size_t(sysconf(_SC_PAGESIZE));
#endif
        stride=((used+page-1)/page+1)*page;
        bytes=page+count*stride;
#ifdef _WIN32
        base=static_cast<byte *>(VirtualAlloc(nullptr,bytes,MEM_RESERVE,PAGE_NOACCESS));
        require(base!=nullptr,"guard reserve");
#else
        base=static_cast<byte *>(mmap(nullptr,bytes,PROT_NONE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0));
        require(base!=MAP_FAILED,"guard reserve");
#endif
        for (int i=0;i<count;++i) {
            auto *p=base+page+i*stride;
#ifdef _WIN32
            require(VirtualAlloc(p,stride-page,MEM_COMMIT,PAGE_READWRITE)==p,"guard commit");
#else
            require(!mprotect(p,stride-page,PROT_READ|PROT_WRITE),"guard commit");
#endif
        }
    }
    byte *at(int i=0) const { return base+(i+1)*stride-used; }
    ~Guard() {
#ifdef _WIN32
        VirtualFree(base,0,MEM_RELEASE);
#else
        munmap(base,bytes);
#endif
    }
};

void guarded(int k,int m,int n,bool enabled,int variant) {
    blocks=k; rows=m; count=n;
    Guard w(m,34*k),x(n,34*k),y(n,4*(m+1)),list(1,n*sizeof(llmcpu_row));
    auto *v=reinterpret_cast<llmcpu_row *>(list.at());
    auto *weights=reinterpret_cast<const char *>(w.at());
    std::mt19937 gen(19*k+27*m+5*n+variant);
    const bool cancellation=variant==1;
    const bool extreme=variant==2;
    std::vector<float> expected(n*m);
    for (int r=0;r<m;++r) for (int b=0;b<k;++b) {
        block_q8_0 t;
        t.d=uint16_t((r%2 ? 0x8000 : 0) | (cancellation ? 0x3c00 :
                     extreme ? (r%3 ? 0x7bff : 1) : 0x1300+gen()%0x1800));
        for (int j=0;j<32;++j) t.qs[j]=cancellation ? (j%2 ? -1 : 1) :
            r%4==0 ? -128 : r%4==1 ? 127 : int8_t(gen());
        std::memcpy(w.at(r)+34*b,&t,34);
    }
    for (int j=0;j<n;++j) {
        auto *p=x.at(n-1-j);
        for (int b=0;b<k;++b) {
            block_q8_0 t;
            t.d=uint16_t((j%2 ? 0x8000 : 0) | (cancellation ? 0x3c00 :
                         extreme ? (j%3 ? 0x7bff : 0) : 0x1300+gen()%0x1800));
            for (auto &code:t.qs) code=cancellation || extreme ? 127 : int8_t(int(gen()%255)-127);
            std::memcpy(p+34*b,&t,34);
        }
        auto *z=reinterpret_cast<float *>(y.at(j))+1;
        std::fill_n(z-1,m+1,sentinel);
        v[j]={reinterpret_cast<const char *>(p),z};
        for (int r=0;r<m;++r) stock_q8(k*32,&expected[j*m+r],0,w.at(r),0,p,0,1);
    }
    auto clean=[&] {
        for (int j=0;j<n;++j)
            require(std::all_of(v[j].output-1,v[j].output+m,[](float z){return z==sentinel;}),"decline store");
        ++refused;
    };
    auto run=[&] { return llmcpu_q8_tail512(k,weights,w.stride,m,v,n); };
    require(run()==(enabled ? n : 0),"eligibility");
    if (!enabled) { clean(); return; }
    for (int j=0;j<n;++j) {
        require(v[j].output[-1]==sentinel,"prefix");
        require(!std::memcmp(v[j].output,&expected[j*m],4*m),"row bits");
        exact+=m;
        std::fill_n(v[j].output,m,sentinel);
    }
    for (int offset:{0,34*k-1}) {
        auto *bad=offset ? x.at()+offset : x.at(n-1)+2;
        const auto saved=*bad;
        *bad=128;
        require(!run(),"signed -128");
        clean();
        *bad=saved;
    }
    if (variant || n!=12) return;
    for (int cols:{-1,0,1,11,16,27,32,43,48,59,64,65,INT32_MAX})
        require(!llmcpu_q8_tail512(k,weights,w.stride,m,v,cols),"bad column count");
    for (int b:{-1,0,129,INT32_MAX})
        require(!llmcpu_q8_tail512(b,weights,w.stride,m,v,n),"bad K");
    for (int r:{-1,0,15,129,INT32_MAX})
        require(!llmcpu_q8_tail512(k,weights,w.stride,r,v,n),"bad M");
    for (size_t pitch:{size_t(0),size_t(34*k-1),size_t(SIZE_MAX)})
        require(!llmcpu_q8_tail512(k,weights,pitch,m,v,n),"bad stride");
    require(!llmcpu_q8_tail512(k,nullptr,w.stride,m,v,n),"null weights");
    require(!llmcpu_q8_tail512(k,weights,w.stride,m,nullptr,n),"null vector");
    const auto last=v[n-1];
    v[n-1].input=nullptr;
    require(!run(),"null input");
    v[n-1]=last;
    v[n-1].output=nullptr;
    require(!run(),"null output");
    v[n-1]=last;
    llmcpu_set_verify({0,n,1,0,nullptr,nullptr});
    require(!llmcpu_use_q8_tail() && !run(),"stable");
    llmcpu_set_verify({});
    require(llmcpu_use_q8_tail(),"stable reset");
    clean();
}

void matrix(int k,int m,int n,int workers) {
    blocks=k; rows=m; count=n;
    constexpr auto type=GGML_TYPE_Q8_0;
    const int ldb=k+1,ldc=m+3;
    const size_t bytes=m*k*sizeof(block_q8_0);
    auto *cpu=ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(),bytes);
    auto *repack=ggml_backend_buft_alloc_buffer(ggml_backend_cpu_repack_buffer_type(),bytes);
    require(cpu && repack,"host buffers");
    auto *weights=static_cast<block_q8_0 *>(ggml_backend_buffer_get_base(cpu));
    auto *mapped=ggml_backend_cpu_buffer_from_ptr(weights,bytes);
    require(mapped && !std::strcmp(ggml_backend_buffer_name(mapped),"CPU_Mapped") &&
            !std::strcmp(ggml_backend_buffer_name(repack),"CPU_REPACK"),"buffer tags");
    ggml_tensor w{};
    w.type=type; w.data=weights; w.buffer=mapped;
    w.ne[0]=k*32; w.ne[1]=m; w.ne[2]=1; w.ne[3]=1;
    w.nb[0]=34; w.nb[1]=34*k; w.nb[2]=bytes; w.nb[3]=bytes;
    std::mt19937 gen(31*k+3*m+n);
    for (int i=0;i<m*k;++i) {
        weights[i].d=uint16_t(0x1a00+gen()%0x1700);
        for (auto &code:weights[i].qs) code=int8_t(gen());
    }
    std::vector<block_q8_0> x(n*ldb);
    for (auto &b:x) {
        b.d=uint16_t(0x1a00+gen()%0x1700);
        for (auto &code:b.qs) code=int8_t(int(gen()%255)-127);
    }
    std::vector<float> ref(n*ldc+2,sentinel),out=ref;
    auto reference=[&] {
        for (int j=0;j<n;++j) for (int r=0;r<m;++r)
            stock_q8(32*k,&ref[1+j*ldc+r],0,weights+r*k,0,x.data()+ldb*j,0,1);
    };
    reference();
    ggml_compute_params p{};
    p.nth=workers;
    auto run=[&](bool hit,bool attempt) {
        std::fill(out.begin(),out.end(),sentinel);
        const unsigned before=accepted,attempts=calls;
        for (p.ith=0;p.ith<p.nth;++p.ith)
            require(llmcpu_dense_tensor(&p,m,n,k,w.data,k,x.data(),ldb,out.data()+1,ldc,type,type,GGML_TYPE_F32,&w),"dense");
        require((accepted!=before)==hit && (calls!=attempts)==attempt,"dense route");
        require(!std::memcmp(out.data(),ref.data(),ref.size()*4),"matrix bits");
        exact+=n*m;
        ++matrices;
        p.ith=0;
    };
    const bool ragged=n>=28 && n<=31 && n%16>=12;
    run(ragged,ragged);
    if (ragged) {
        llmcpu_set_verify({0,n,15,0,nullptr,nullptr});
        run(false,false);
        llmcpu_set_verify({});
        llmcpu::DenseData unknown{};
        w.extra=&unknown;
        run(false,false);
        w.extra=nullptr;
        w.buffer=nullptr;
        run(false,false);
        // Tag rejection only. Keep ordinary bytes so the established
        // row fallback can still be checked against stock_q8.
        w.buffer=repack;
        w.data=ggml_backend_buffer_get_base(repack);
        std::memcpy(w.data,weights,bytes);
        run(false,false);
        w.data=weights;
        w.buffer=cpu;
        run(true,true);
        std::fill(out.begin(),out.end(),sentinel);
        auto invalid=[&](int step,int pitch,int input,int output) {
            require(!llmcpu_dense_tensor(&p,m,n,k,w.data,k,x.data(),step,out.data()+1,pitch,type,input,output,&w),"invalid");
            require(std::all_of(out.begin(),out.end(),[](float z){ return z==sentinel; }),"invalid store");
            ++refused;
        };
        p.use_ref=true;
        invalid(ldb,ldc,type,GGML_TYPE_F32);
        p.use_ref=false;
        invalid(k-1,ldc,type,GGML_TYPE_F32);
        invalid(ldb,m-1,type,GGML_TYPE_F32);
        invalid(ldb,ldc,GGML_TYPE_F32,GGML_TYPE_F32);
        invalid(ldb,ldc,type,GGML_TYPE_F16);
        x[(n-1)*ldb+k-1].qs[31]=-128;
        reference();
        run(false,true);
    }
    ggml_backend_buffer_free(mapped);
    ggml_backend_buffer_free(repack);
    ggml_backend_buffer_free(cpu);
}
} // namespace

int main(int argc,char **argv) {
    ggml_cpu_init();
    require(argc==2 && (!std::strcmp(argv[1],"on") || !std::strcmp(argv[1],"off")),"guard on|off");
    const bool enabled=!std::strcmp(argv[1],"on");
    require(llmcpu_use_q8_tail()==enabled,"dispatch");
    const auto old=_mm_getcsr();
    if (enabled) {
        for (unsigned mode:{0u,0x2000u,0x4000u,0x6000u}) {
            _mm_setcsr((old&~0x603fu)|mode);
            for (int variant:{0,1,2}) {
                for (int n:{12,13,14,15,28,29,30,31,44,45,46,47,60,61,62,63})
                    guarded(32,17+n%4,n,true,variant);
                guarded(1,16,12,true,variant);
                guarded(33,31,15,true,variant);
                guarded(96,96,31,true,variant);
                guarded(128,128,12,true,variant);
                guarded(128,128,28,false,variant);
            }
            require((_mm_getcsr()&~0x3fu)==((old&~0x603fu)|mode),"MXCSR mode");
        }
        _mm_setcsr(old);
        for (int n:{11,12,13,14,15,16,27,28,31,32,47,60,63,64,76,95})
            matrix(32,128,n,3);
        matrix(96,128,31,3);
        matrix(128,128,63,3);
    } else guarded(32,17,15,false,0);
    _mm_setcsr(old);
    std::printf("PASS q8_tail=%d matrix=%u attempts=%u accepted=%u exact=%u declines=%u\n",
                int(enabled),matrices,calls,accepted,exact,refused);
}
