// Linux x86-64 guarded views for the mapped Q4_K prefetch experiment.
#include "cpu.hpp"
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

#define REQUIRE(x) do { if (!(x)) { std::fprintf(stderr,"check failed at %d: %s\n",__LINE__,#x); std::abort(); } } while(false)

extern "C" {
using Kernel = void(int,float *,const void *,const void *,int,size_t);
Kernel llmcpu_q4raw4_512;
Kernel llmcpu_q4raw4_prefetch_t0_2, llmcpu_q4raw4_prefetch_t0_4, llmcpu_q4raw4_prefetch_t0_6;
Kernel llmcpu_q4raw4_prefetch_t1_2, llmcpu_q4raw4_prefetch_t1_4, llmcpu_q4raw4_prefetch_t1_6;
void llmcpu_q4raw_prep_512(int,void *,const void *);
void llmcpu_q4raw_512(int,float *,const void *,const void *);
}

struct View {
    size_t page = size_t(sysconf(_SC_PAGESIZE)), size;
    unsigned char * base, * ptr;
    View(size_t bytes, size_t gap) {
        REQUIRE(page >= 4096 && !(page & (page-1)));
        size = (bytes+gap+32+page-1)&~(page-1);
        base = static_cast<unsigned char *>(mmap(nullptr,size+2*page,PROT_NONE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0));
        REQUIRE(base != MAP_FAILED);
        REQUIRE(!mprotect(base+page,size,PROT_READ|PROT_WRITE));
        ptr = base+page+size-gap-bytes;
        std::memset(base+page,0xa5,size);
    }
    void freeze() { REQUIRE(!mprotect(base+page,size,PROT_READ)); }
    View(const View &) = delete;
    View & operator=(const View &) = delete;
    ~View() { REQUIRE(!munmap(base,size+2*page)); }
};

static unsigned next_byte() {
    static uint32_t state = 197;
    state=1664525u*state+1013904223u;
    return state>>24;
}

static void compare(int blocks,int rows,int gap) {
    const size_t stride = 144*blocks;
    View weights(rows*stride,gap), input(292*blocks,gap), panel(288*blocks,gap);
    View output(4*rows,4*gap);
    for (int i=0;i<blocks*rows;++i) {
        auto * p = weights.ptr + 144*i;
        for (int j=0;j<144;++j) p[j]=next_byte();
        p[1]=0x34+(i&7);
        p[3]=0xb4+(i&7);
    }
    for (int i=0;i<blocks;++i) {
        auto * p = input.ptr + 292*i;
        const float scale = (i&1 ? -1.0f : 1.0f)/(127.0f+next_byte());
        std::memcpy(p,&scale,4);
        for (int j=0;j<16;++j) {
            int16_t sum=0;
            for (int s=0;s<16;++s) {
                int value = j==0 ? -128 : j==1 ? 127 : int(next_byte())-128;
                p[4+16*j+s]=static_cast<unsigned char>(value);
                sum+=value;
            }
            std::memcpy(p+260+j*2,&sum,2);
        }
    }
    weights.freeze();
    input.freeze();
    llmcpu_q4raw_prep_512(blocks,panel.ptr,input.ptr);
    panel.freeze();
    std::vector<float> expected(rows);
    for (int j=0;j<rows;++j) {
        llmcpu_q4raw_512(blocks,&expected[j],weights.ptr+j*stride,input.ptr);
        REQUIRE(std::isfinite(expected[j]));
    }
    Kernel * kernels[]={llmcpu_q4raw4_512,
        llmcpu_q4raw4_prefetch_t0_2,llmcpu_q4raw4_prefetch_t0_4,llmcpu_q4raw4_prefetch_t0_6,
        llmcpu_q4raw4_prefetch_t1_2,llmcpu_q4raw4_prefetch_t1_4,llmcpu_q4raw4_prefetch_t1_6};
    for (auto * kernel : kernels) {
        std::memset(output.ptr,0xff,rows*4);
        kernel(blocks,reinterpret_cast<float *>(output.ptr),weights.ptr,panel.ptr,rows,stride);
        REQUIRE(!std::memcmp(expected.data(),output.ptr,rows*4));
        for (int i=1;i<=32;++i) REQUIRE(output.ptr[-i]==0xa5);
        for (int i=0;i<4*gap;++i) REQUIRE(output.ptr[rows*4+i]==0xa5);
    }
}

int main() {
    if (!llmcpu::detect().evex()) {
        std::fprintf(stderr,"Needs AVX-512 VNNI and OS support\n");
        return 77;
    }
    int cases=0, scores=0;
    for (int blocks : {1,2,3,4,5,6,7,10,16,19,38,64})
        for (int rows : {4,8,12,28,128,852})
            for (int gap : {0,1,17,63}) {
                compare(blocks,rows,gap);
                ++cases;
                scores+=rows;
            }
    std::printf("PASS %d guarded views, %d FP32 scores per kernel, baseline and six variants match x1\n",cases,scores);
}
