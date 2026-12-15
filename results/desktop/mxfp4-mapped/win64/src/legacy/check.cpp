// An independent AVX2 mapped-dot oracle for the x8 expert path.
#include "repack.h"
#include "ggml-cpu.h"
#include "mxrows_512.hpp"
#include "routes.hpp"
#include <atomic>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <memory>
#include <random>
#include <vector>
#include <sys/mman.h>
#include <unistd.h>

extern "C" void llmcpu_pack_mxfp4(int,void *,const void *,size_t,int);

#ifdef PRIVATE_KERNEL
// For screening the exact same production include against 800ef18 archives.
static bool use_mxfp4() {
    return llmcpu_avx512() && !std::getenv("LLMCPU_NO_MXFP4");
}
alignas(64) static thread_local unsigned char row_panel[256*576];
#include "mx_mapped.inc"
#endif

struct Guard {
    size_t len;
    unsigned char *base,*p;
    explicit Guard(size_t bytes) {
        const auto page=size_t(sysconf(_SC_PAGESIZE));
        len=((bytes+page-1)/page+2)*page;
        base=static_cast<unsigned char *>(mmap(nullptr,len,PROT_NONE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0));
        if (base==MAP_FAILED || mprotect(base+page,len-2*page,PROT_READ|PROT_WRITE)) std::abort();
        p=base+len-page-bytes;
    }
    Guard(const Guard &)=delete;
    ~Guard() { munmap(base,len); }
};

constexpr int width=2880, blocks=width/32;
static uint64_t total;
static bool exponents[256]{};

static void trial(int columns,int rows,int kind) {
    std::mt19937 g(4103+columns*837+rows*31+kind);
    std::vector<block_mxfp4> w(rows*blocks);
    Guard packed(w.size()*17+(kind==3));
    for (size_t i=0;i<w.size();++i) {
        auto & t=w[i];
        t.e=kind==1 ? uint8_t(i) : uint8_t(110+g()%22);
        exponents[t.e]=true;
        for (auto &v:t.qs) v=uint8_t(g());
    }
    llmcpu_pack_mxfp4(blocks,packed.p,w.data(),blocks*17,rows/8);
    std::vector<std::unique_ptr<Guard>> guard;
    std::vector<llmcpu_row> v(columns);
    std::vector<float> expected(columns*rows);
    const auto dot=ggml_get_type_traits_cpu(GGML_TYPE_MXFP4)->vec_dot;
    for (int j=0;j<columns;++j) {
        auto input=std::make_unique<Guard>(blocks*34);
        auto output=std::make_unique<Guard>((rows+1)*sizeof(float));
        auto q=reinterpret_cast<block_q8_0 *>(input->p);
        auto dst=reinterpret_cast<float *>(output->p)+1;
        std::fill_n(dst-1,rows+1,-123.f);
        for (int b=0;b<blocks;++b) {
            auto &t=q[b];
            t.d=uint16_t((g()&1 ? 0x8000:0) | (kind==1 ? 1+g()%7 : 0x1400+g()%0x2000));
            for (auto &x:t.qs) x=int8_t(int(g()%255)-127);
        }
        if (kind==2 && j==columns/2) q[0].qs[0]=-128;
        if (kind==3 && (j==1 || j==columns-1)) q[blocks-1].qs[31]=-128;
        if (kind==4 && (j==0 || j==columns/2)) q[blocks-1].d=0x7e11;
        if (kind==5) for (int b=0;b<blocks;++b) q[b].d=uint16_t(g()&0x8000);
        v[j]={reinterpret_cast<const char *>(input->p),dst};
        for (int i=0;i<rows;++i)
            dot(width,expected.data()+j*rows+i,0,w.data()+i*blocks,0,q,0,1);
        guard.push_back(std::move(input));
        guard.push_back(std::move(output));
    }
    llmcpu_mx_mapped_product(reinterpret_cast<const char *>(packed.p),rows,v.data(),columns);
    for (int j=0;j<columns;++j) {
        if (v[j].output[-1]!=-123.f) std::abort();
        for (int i=0;i<rows;++i) {
            const auto * ref=expected.data()+j*rows+i;
            if (std::memcmp(ref,v[j].output+i,sizeof(float))) {
                std::fprintf(stderr,"FAIL columns=%d rows=%d kind=%d j=%d i=%d got=%a expected=%a\n",
                             columns,rows,kind,j,i,v[j].output[i],*ref);
                std::exit(1);
            }
            ++total;
        }
    }
}

int main() {
    ggml_cpu_init();
    if (!llmcpu_avx512()) return 77;
    const unsigned saved=_mm_getcsr();
    for (unsigned mode : {0u,0x40u,0x8000u,0x8040u}) {
        _mm_setcsr((saved&~0x8040u)|mode);
        for (int n=1;n<=16;n++) {
            for (int k=0;k<6;k++) trial(n,24,k);
            trial(n,136,0);
        }
        for (int n:{1,2,3,4,15,16}) trial(n,960,0);
    }
    _mm_setcsr(saved);
    if (std::count(exponents,exponents+256,true)!=256) return 1;
    std::printf("PASS mapped reference rows=%llu widths=1..16 E8M0=256\n",(unsigned long long)total);
}
