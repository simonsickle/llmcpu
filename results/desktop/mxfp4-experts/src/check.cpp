#include "candidate.hpp"
#include <cstdio>
#include <vector>
#include <random>
#include <immintrin.h>
#include <sys/mman.h>
#include <unistd.h>

using oss47::Path;
[[noreturn]] static void fail(const char *what,int blocks,int rows,int kind,int at=-1) {
    std::fprintf(stderr,"FAIL %s blocks=%d rows=%d pattern=%d at=%d CSR=%x\n",
                 what,blocks,rows,kind,at,_mm_getcsr());
    std::exit(2);
}

// The last requested byte precedes an inaccessible page. For alternating
// cases add a one-byte offset to test unaligned packed loads as well.
struct Guard {
    unsigned char *base,*p;
    size_t size;
    explicit Guard(size_t n) {
        const size_t page=size_t(sysconf(_SC_PAGESIZE));
        size=((n+page-1)/page+2)*page;
        base=static_cast<unsigned char *>(mmap(nullptr,size,PROT_NONE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0));
        if (base==MAP_FAILED || mprotect(base+page,size-2*page,PROT_READ|PROT_WRITE))
            fail("mmap",0,0,0);
        p=base+size-page-n;
    }
    ~Guard() { munmap(base,size); }
};

static unsigned counts[4]{};
static bool exponents[256]{};

static void check(int blocks,int rows,int kind) {
    const int tiles=(rows+7)/8, width=32*blocks;
    const size_t bytes=size_t(tiles)*blocks*136, xb=size_t(blocks)*34;
    std::mt19937 g(unsigned(32149+blocks*127+rows*41+kind));
    std::vector<block_mxfp4> w(tiles*8*blocks);
    std::vector<block_q8_0> q(blocks);
    for (size_t j=0; j<w.size(); ++j) {
        auto &b=w[j];
        b.e=kind==1 ? uint8_t(j) : kind==2 ? 0 : kind==3 ? 1 :
            kind==4 ? 255 : uint8_t(110+g()%21);
        for (auto &v:b.qs) v=uint8_t(g());
    }
    for (int j=0;j<blocks;++j) {
        auto &b=q[j];
        // Small signed half scales keep all E8M0 extreme test sums finite.
        b.d=uint16_t((g()&1 ? 0x8000 : 0) |
                     ((kind==1 || kind==4) ? 1+g()%8 : 0x1000+g()%0x2000));
        for (auto &v:b.qs) v=int8_t(int(g()%255)-127);
        if (kind==5) for (int i=0;i<32;++i) b.qs[i]=i%2 ? 127 : -127;
    }
    if (kind==6) q.front().qs[0]=-128;
    if (kind==7) q.back().qs[31]=-128;
    if (kind==8) q.back().d=0x7e11; // bypass the vector kernel on NaN
    if (kind==9) for (auto &b:q) b.d=uint16_t(g()&0x8000);
    Guard packed(bytes+(kind==5)), input(xb), output((rows+1)*sizeof(float));
    llmcpu_pack_mxfp4(blocks,packed.p,w.data(),17*blocks,tiles);
    std::memcpy(input.p,q.data(),xb);
    float *out=reinterpret_cast<float *>(output.p)+1;
    std::fill_n(out-1,rows+1,-433.f);
    std::vector<float> want(rows);
    auto dot=ggml_get_type_traits_cpu(GGML_TYPE_MXFP4)->vec_dot;
    for (int i=0;i<rows;++i) {
        block_mxfp4 restored[256];
        oss47::restore(blocks,packed.p,i,restored);
        if (std::memcmp(restored,w.data()+i*blocks,17*blocks))
            fail("layout",blocks,rows,kind,i);
        dot(width,&want[i],0,w.data()+i*blocks,0,q.data(),0,1);
    }
    auto run=[&](int n,int m,size_t wb,size_t xsize,size_t os) {
        return oss47::product(n,m,packed.p,wb,input.p,xsize,out,os);
    };
    if (run(width,rows,bytes-1,xb,rows)!=Path::invalid ||
        run(width,rows,bytes,xb-1,rows)!=Path::invalid ||
        run(width,rows,bytes,xb,rows-1)!=Path::invalid ||
        run(width+1,rows,bytes,xb,rows)!=Path::invalid ||
        run(0,rows,bytes,xb,rows)!=Path::invalid ||
        run(width,0,bytes,xb,rows)!=Path::invalid ||
        run(8224,rows,bytes,xb,rows)!=Path::invalid ||
        oss47::product(width,rows,nullptr,bytes,input.p,xb,out,rows)!=Path::invalid ||
        oss47::product(width,rows,packed.p,bytes,nullptr,xb,out,rows)!=Path::invalid ||
        oss47::product(width,rows,packed.p,bytes,input.p,xb,nullptr,rows)!=Path::invalid ||
        !std::all_of(out-1,out+rows,[](float x){return x==-433.f;}))
        fail("invalid write",blocks,rows,kind);
    auto actual=run(width,rows,bytes,xb,rows);
    const bool vec=oss47::enabled() && !(blocks%2) && tiles>0 && rows>=8 &&
                   kind!=6 && kind!=7 && kind!=8;
    const auto need=!vec ? Path::reference : rows%8 ? Path::mixed : Path::vector;
    if (actual!=need || out[-1]!=-433.f) fail("eligibility",blocks,rows,kind);
    if (vec) for (int i=0;i<(rows&~7)*blocks;++i) exponents[w[i].e]=true;
    for (int i=0;i<rows;++i) if (std::memcmp(out+i,&want[i],sizeof(float))) {
        std::fprintf(stderr,"got %a vs mapped %a\n",out[i],want[i]);
        fail("FP32 bytes",blocks,rows,kind,i);
    }
    ++counts[int(actual)];
}

int main() {
    ggml_cpu_init();
    const unsigned orig=_mm_getcsr();
    constexpr unsigned mask=0x8040; // FTZ and DAZ
    for (unsigned v:{0u,0x40u,0x8000u,mask}) {
        _mm_setcsr((orig&~mask)|v);
        for (int b:{1,2,3,4,90,128,256}) for (int m:{1,7,8,9,15,16,24,37,72})
            for (int k=0;k<10;++k) check(b,m,k);
        check(90,960,0);
    }
    _mm_setcsr(orig);
    unsigned e=unsigned(std::count(exponents,exponents+256,true));
    if (oss47::enabled() && (e!=256 || !counts[2] || !counts[3])) fail("coverage",0,0,0);
    std::printf("PASS enabled=%d reference=%u mixed=%u vector=%u E8M0=%u\n",
                oss47::enabled(),counts[1],counts[2],counts[3],e);
}
