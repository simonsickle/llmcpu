// Use the exact linked GGML row dot and test a 34-byte load at a page boundary.
// Build with the patched desktop archives. No model or graph allocation.
#include <cstddef>
#include "repack.h"
#include "ggml-cpu.h"
#include "mxrows_512.hpp"
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <immintrin.h>
#include <random>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace {
constexpr int blocks=90, width=2880, rows=20, parts=rows/4;
static_assert(sizeof(block_mxfp4)==17 && offsetof(block_mxfp4,qs)==1 &&
              sizeof(block_q8_0)==34 && offsetof(block_q8_0,qs)==2);
using byte=unsigned char;
static unsigned checked=0, compared=0, declines=0, direct=0;
static bool exponents[256]{};
static int n, variant, pad;

void require(bool ok,const char *what) {
    if (!ok) {
        std::fprintf(stderr,"FAIL %s n=%d variant=%d pad=%d MXCSR=%x\n",what,n,variant,pad,_mm_getcsr());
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

void run_case(bool enabled) {
    Guard weight(rows,blocks*17,pad), input(n,blocks*34), output(n,(rows+1)*4);
    Guard panel(1,(blocks/2)*(128*n+64)), tile(1,(n*4+1)*4);
    std::mt19937 g(42+127*variant+19*pad+n);
    for (int r=0;r<rows;++r) {
        for (int b=0;b<blocks;++b) {
            block_mxfp4 w{};
            w.e=variant==1 ? (r*blocks+b)%256 : variant==2 ? 0 : variant==3 ? 1 :
                variant==4 || variant==11 ? 255 : 104+g()%26;
            if (enabled && variant==1) exponents[w.e]=true;
            for (auto &x:w.qs) x=variant==5 ? 0xf7 : uint8_t(g());
            std::memcpy(weight.at(r)+17*b,&w,17);
        }
    }
    llmcpu_row v[2]{};
    std::array<float,rows> expected[2]{};
    const auto dot=ggml_get_type_traits_cpu(GGML_TYPE_MXFP4)->vec_dot;
    const bool exceptional=variant>=9;
    const bool negative=variant==7 || variant==8;
    for (int i=0;i<n;++i) {
        auto *q=input.at(n-1-i);
        for (int b=0;b<blocks;++b) {
            block_q8_0 x{};
            x.d=(g()%2 ? 0x8000 : 0) | (variant==1 || variant==4 ? 1+g()%4 :
                variant==6 ? 0 : variant==9 ? 0x7e55 : variant==10 ? 0x7c00 :
                variant==11 ? 0x7bff : 0x2000+g()%0x2000);
            for (int j=0;j<32;++j) x.qs[j]=variant==5 ? (j%2 ? 127 : -127) : int8_t(int(g()%255)-127);
            if (variant==7 && !i && !b) x.qs[0]=-128;
            if (variant==8 && i==n-1 && b==blocks-1) x.qs[31]=-128;
            std::memcpy(q+34*b,&x,34);
        }
        auto *out=reinterpret_cast<float *>(output.at(i))+1;
        std::fill_n(out-1,rows+1,-39.f);
        v[i]={reinterpret_cast<const char *>(q),out};
        if (!exceptional) for (int r=0;r<rows;++r)
            dot(width,&expected[i][r],0,weight.at(r),0,q,0,1);
    }
    const char *w=reinterpret_cast<const char *>(weight.at());
    alignas(64) static byte workspace[256*576];
    // Exercise the same production helper before the public fallback.
    const bool ok=llmcpu_mxrows512(blocks,w,weight.stride,rows,v,n,workspace);
    require(ok==(llmcpu_avx512() && !negative),"helper eligibility");
    for (int i=0;i<n;++i) {
        require(v[i].output[-1]==-39.f,"prefix");
        if (!ok) require(std::all_of(v[i].output,v[i].output+rows,[](float f){return f==-39.f;}),"decline writes");
        if (ok && !exceptional) require(!std::memcmp(v[i].output,expected[i].data(),4*rows),"helper bits");
        std::fill_n(v[i].output,rows,-39.f);
    }
    if (!ok) ++declines;
    llmcpu_pairs(GGML_TYPE_MXFP4,width,w,weight.stride,rows,v,n);
    for (int i=0;i<n;++i) {
        require(v[i].output[-1]==-39.f,"dispatch prefix");
        if (!exceptional) {
            require(!std::memcmp(v[i].output,expected[i].data(),4*rows),"stock row bits");
            compared+=rows;
        }
    }
    if (enabled && !negative) {
        require(!llmcpu_mxprepare512(blocks/2,panel.at(),v,n),"panel");
        auto *out=reinterpret_cast<float *>(tile.at())+1;
        auto prior=n==1 ? llmcpu_mxrows_1 : llmcpu_mxrows_2;
        auto candidate=n==1 ? llmcpu_mxvbmi_1 : llmcpu_mxvbmi_2;
        for (int j=0;j<parts;++j) {
            const auto flags=_mm_getcsr() & ~0x3fu;
            float control[8];
            _mm_setcsr(flags);
            prior(blocks/2,control,weight.at(j),panel.at(),parts*weight.stride);
            const auto prior_csr=_mm_getcsr();
            std::fill_n(out-1,n*4+1,-49.f);
            _mm_setcsr(flags);
            candidate(blocks/2,out,weight.at(j),panel.at(),parts*weight.stride);
            require(_mm_getcsr()==prior_csr,"FP exception status or mode");
            require(out[-1]==-49.f && !std::memcmp(out,control,n*16),"direct bits or guard");
            for (int i=0;i<n;++i) for (int r=0;r<4;++r)
                require(!std::memcmp(&out[4*i+r],&v[i].output[j+r*parts],4),"dispatch vs direct");
            direct+=4*n;
        }
    }
    ++checked;
}
} // namespace

int main(int argc,char **argv) {
    ggml_cpu_init();
    require(argc==2 && (!std::strcmp(argv[1],"on") || !std::strcmp(argv[1],"off")),"guard on|off");
    const bool enabled=!std::strcmp(argv[1],"on");
    require(llmcpu_mxvbmi_enabled()==enabled,"dispatch setting or CPUID");
    const auto old=_mm_getcsr();
    for (unsigned rounding:{0u,0x2000u,0x4000u,0x6000u}) {
        for (unsigned underflow:{0u,0x40u,0x8000u,0x8040u}) {
            if (!enabled && (underflow || rounding)) continue;
            _mm_setcsr((old&~0xe07fu)|rounding|underflow);
            for (n=1;n<=2;++n) for (pad=0;pad<=1;++pad)
                for (variant=0;variant<12;++variant) run_case(enabled);
        }
    }
    _mm_setcsr(old);
    const int seen=int(std::count(exponents,exponents+256,true));
    require(!enabled || (seen==256 && checked==768 && direct==19200 &&
                         compared==17280 && declines==128),"coverage");
    std::printf("PASS vbmi=%d cases=%u stock=%u prior=%u declines=%u exponents=%d\n",
                int(enabled),checked,compared,direct,declines,seen);
}
