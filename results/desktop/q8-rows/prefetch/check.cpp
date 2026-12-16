// Use the same test against the real prefetch instructions and against
// faulting reads at the far end of each proposed 64-byte window.
#include "cpu.hpp"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <new>
#include <sys/mman.h>
#include <unistd.h>

struct llmcpu_row { const char *input; float *output; };
static_assert(sizeof(llmcpu_row)==16 && sizeof(float)==4);
extern "C" {
uint32_t llmcpu_prepare_rows512(int,void *,const llmcpu_row *,int,int);
using Kernel = void(int,float *,const void *,const void *,size_t);
Kernel llmcpu_rows8_1;
Kernel llmcpu_rows8_1_t0_8, llmcpu_rows8_1_t0_16;
Kernel llmcpu_rows8_1_t1_8, llmcpu_rows8_1_t1_16;
}

namespace {
using Byte=unsigned char;
struct Arm { Kernel *run; int distance; };
constexpr Arm arms[]={
    {llmcpu_rows8_1_t0_8,8},{llmcpu_rows8_1_t0_16,16},
    {llmcpu_rows8_1_t1_8,8},{llmcpu_rows8_1_t1_16,16}
};

void check(bool ok,const char *msg) {
    if (!ok) {
        std::fprintf(stderr,"FAIL %s\n",msg);
        std::exit(1);
    }
}

// Place each stream immediately before a separate inaccessible page.
// This catches a stray access even if it would land in the next stream
// in the contiguous benchmark. Also support beginning-of-page placement.
struct Guard {
    const size_t page=size_t(sysconf(_SC_PAGESIZE));
    const size_t span,pitch,streams;
    Byte *base,*p;
    explicit Guard(size_t size,size_t n=1,bool front=false,size_t slack=0)
        : span(((size+slack+page-1)/page)*page),pitch(span+page),streams(n) {
        base=static_cast<Byte *>(mmap(nullptr,page+streams*pitch,PROT_NONE,
                                      MAP_PRIVATE|MAP_ANONYMOUS,-1,0));
        check(base!=MAP_FAILED,"guard mapping");
        access(PROT_READ|PROT_WRITE);
        p=base+page+(front ? slack : span-size-slack);
    }
    Guard(const Guard &)=delete;
    Guard &operator=(const Guard &)=delete;
    void access(int mode) {
        for (size_t i=0;i<streams;++i)
            check(!mprotect(base+page+i*pitch,span,mode),"guard protection");
    }
    ~Guard() { munmap(base,page+streams*pitch); }
};

void fill(Byte *p,int blocks,bool activation,uint32_t seed) {
    for (int i=0;i<blocks;++i,p+=34) {
        const uint16_t d=uint16_t(0x2400+(seed&0x7ff)+((seed&1)<<15));
        std::memcpy(p,&d,2);
        for (int k=2;k<34;++k) {
            seed=seed*1664525u+1013904223u;
            p[k]=Byte(int((seed>>16)%255)-127);
        }
        p[2]=activation ? Byte(-127) : Byte(-128);
        p[33]=127;
    }
}

void examine(int blocks,int rows,bool front,size_t slack) {
    const size_t stride=34*blocks;
    const int length=rows/8;
    Guard weights(length*stride,8,front,slack), input(stride,1,front,slack);
    Guard prepared(96*blocks,1,front), scores(8*sizeof(float),1,front);
    for (int j=0;j<8;++j)
        fill(weights.p+j*weights.pitch,length*blocks,false,911+67*j);
    weights.access(PROT_READ);
    fill(input.p,blocks,true,4157);
    auto *out=::new (scores.p) float[8];
    const llmcpu_row item{reinterpret_cast<const char *>(input.p),out};
    auto prepare=[&] { return llmcpu_prepare_rows512(blocks,prepared.p,&item,1,128); };

    // The exceptional activation must decline before the first output
    // write. Verify first, interior and final bytes separately and reuse
    // the same scratch panel immediately afterwards with legal inputs.
    for (int k : {2,34*(blocks/2)+17,34*blocks-1}) {
        const auto original=input.p[k];
        input.p[k]=128;
        std::memset(out,0xa5,32);
        check(prepare()==(uint32_t(1)<<((k-2)%34)),"signed fallback mask");
        for (int b=0;b<32;++b) check(scores.p[b]==0xa5,"fallback wrote output");
        input.p[k]=original;
    }
    input.access(PROT_READ);
    check(!prepare(),"valid signed input declined");
    prepared.access(PROT_READ);

    for (int i=0;i<length;++i) {
        const auto *w=weights.p+i*stride;
        float expected[8];
        llmcpu_rows8_1(blocks,expected,w,prepared.p,weights.pitch);
        for (float value:expected) check(std::isfinite(value),"nonfinite baseline");
        for (auto arm:arms) {
            // The raw paired kernel requires at least one subsequent
            // complete row in *each* stream. Tiny or odd shapes use x8.
            const bool eligible=i+1<length && !(blocks%2) && blocks>=arm.distance;
            auto fn=eligible ? arm.run : llmcpu_rows8_1;
            std::memset(out,0xff,32);
            fn(blocks,out,w,prepared.p,weights.pitch);
            check(!std::memcmp(out,expected,32),"x8 score bits");
        }
    }
}
} // namespace

int main() {
    if (!llmcpu::detect().evex()) return 77;
    for (int blocks : {1,7,8,9,14,15,16,17,32,64,96})
        for (int rows : {8,16,24,64,128}) {
            examine(blocks,rows,false,0);
            examine(blocks,rows,true,0);
            examine(blocks,rows,false,1);
        }
    std::puts("PASS Q8_0 bounded prefetch guards, exact FP32 scores and signed fallback");
}
