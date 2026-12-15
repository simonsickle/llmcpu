// Linux guard pages and byte-for-byte checks against the GGML and llmcpu dots.
#include <cstddef>
#include <immintrin.h>
#include <new>
#include "repack.h"
#include "gate.hpp"
#include <sys/mman.h>
#include <unistd.h>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

extern "C" void stock_q6k(int,float *,size_t,const void *,size_t,const void *,size_t,int);

static_assert(sizeof(block_q6_K)==210 && sizeof(block_q8_K)==292 && QK_K==256);
static_assert(offsetof(block_q6_K,ql)==0 && offsetof(block_q6_K,qh)==128 &&
              offsetof(block_q6_K,scales)==192 && offsetof(block_q6_K,d)==208);
static_assert(offsetof(block_q8_K,d)==0 && offsetof(block_q8_K,qs)==4 &&
              offsetof(block_q8_K,bsums)==260);

static void check(bool ok,const char * why) {
    if (!ok) { std::fprintf(stderr,"guard failure: %s\n",why); std::exit(2); }
}

struct Protected {
    size_t page=size_t(sysconf(_SC_PAGESIZE));
    size_t len,span;
    char * base;
    char * bytes;
    Protected(size_t n,bool last):len(n),span((n+page-1)/page*page) {
        base=static_cast<char *>(mmap(nullptr,2*page+span,PROT_NONE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0));
        check(base!=MAP_FAILED && mprotect(base+page,span,PROT_WRITE|PROT_READ)==0,"guard allocation");
        std::memset(base+page,0x5a,span);
        bytes=base+page+(last ? span-len : 0);
    }
    void seal() { check(mprotect(base+page,span,PROT_READ)==0,"read-only operand"); }
    void sentinels() const {
        for (char * p=base+page;p<bytes;++p) check(*p==0x5a,"lower output sentinel");
        for (char * p=bytes+len;p<base+page+span;++p) check(*p==0x5a,"upper output sentinel");
    }
    ~Protected() { check(munmap(base,2*page+span)==0,"unmap"); }
};

static uint32_t rng=0xb0612d43u;
static int random_byte() {
    rng^=rng<<13;
    rng^=rng>>17;
    rng^=rng<<5;
    return int(rng>>24);
}

static void one(int rows,int pattern,bool last) {
    Protected w(size_t(rows)*420,last), a(584,last), o(size_t(rows)*4,last);
    for (int b=0;b<rows*2;++b) {
        block_q6_K q{};
        for (int i=0;i<128;++i)
            q.ql[i]=uint8_t(pattern==0 ? 64*(b&3)+(i&63) : random_byte());
        for (int i=0;i<64;++i)
            q.qh[i]=uint8_t(pattern==0 ? b>>2 : random_byte());
        for (int i=0;i<16;++i)
            q.scales[i]=int8_t(pattern==1 ? (i%2 ? -128 : 127) : random_byte()-128);
        // Positive/negative zero, both signs, binary16 subnormals and finite values.
        const uint16_t ds[]={0,0x8000,1,0x8001,0x3c00,0xcc00,0x1234,0x7bff};
        const uint16_t d=pattern==0 ? 0x3c00 : pattern==1 ? 0xbc00 :
                         pattern==2 || pattern==5 ? ds[b%8] : uint16_t(random_byte()*119+random_byte());
        std::memcpy(&q.d,&d,2);
        ::new (w.bytes+210*b) block_q6_K(q);
    }
    for (int b=0;b<2;++b) {
        block_q8_K q{};
        q.d=pattern==2 ? -0.0f : (b ? -0.00781251f : 0.001113f);
        for (int i=0;i<256;++i)
            q.qs[i]=int8_t(pattern==1 ? (b ? 127 : -128) : pattern==2 ? 0 : random_byte()-128);
        for (int i=0;i<16;++i) {
            int sum=0;
            for (int j=0;j<16;++j) sum+=q.qs[16*i+j];
            q.bsums[i]=int16_t(pattern==1 ? (i%2 ? INT16_MIN : INT16_MAX) :
                              pattern==3 ? random_byte()*256+random_byte()-32768 : sum);
        }
        ::new (a.bytes+292*b) block_q8_K(q);
    }
    w.seal();
    a.seal();
    auto * out=reinterpret_cast<float *>(o.bytes);
    for (int i=0;i<rows;++i) ::new (out+i) float(-1234.5f);
    Protected descriptor(sizeof(llmcpu_row),last);
    auto * v=::new (descriptor.bytes) llmcpu_row{a.bytes,out};
    descriptor.seal();
    check(retained::compute(GGML_TYPE_Q6_K,512,w.bytes,420,rows,v,1),"valid strip declined");
    const auto dot=ggml_get_type_traits_cpu(GGML_TYPE_Q6_K)->vec_dot;
    for (int i=0;i<rows;++i) {
        float stock,regular;
        stock_q6k(512,&stock,0,w.bytes+420*i,0,a.bytes,0,1);
        dot(512,&regular,0,w.bytes+420*i,0,a.bytes,0,1);
        if (!std::isfinite(stock) || std::memcmp(out+i,&stock,4) || std::memcmp(&regular,&stock,4)) {
            std::fprintf(stderr,"rows=%d pattern=%d end=%d row=%d expected=%a regular=%a retained=%a\n",
                         rows,pattern,int(last),i,double(stock),double(regular),double(out[i]));
            check(false,"different FP32 bytes");
        }
    }
    o.sentinels();
}

int main(int argc,char ** argv) {
    ggml_cpu_init();
    const bool active=argc==1;
    check(active || (argc==2 && !std::strcmp(argv[1],"disabled")),"usage");
    const auto t=GGML_TYPE_Q6_K;
    float sentinel=-0.75f;
    char byte=1;
    llmcpu_row v{&byte,&sentinel};
    auto reject=[&](ggml_type type,int64_t width,size_t stride,int64_t rows,int count) {
        check(!retained::compute(type,width,&byte,stride,rows,&v,count) && sentinel==-0.75f,"unexpected write");
    };
    if (!active) {
        reject(t,512,420,64,1);
        std::puts("retained Q6_K declined with output untouched");
        return 0;
    }
    check(retained::eligible(t,512,420,4,1),"wide path unavailable");
    reject(GGML_TYPE_Q4_K,512,420,4,1);
    for (int k:{-1,0,256,511,513,768,1024}) reject(t,k,420,4,1);
    for (int stride:{0,419,421,448}) reject(t,512,stride,4,1);
    for (int count:{-1,0,2,8}) reject(t,512,420,4,count);
    for (int rows:{-1,0,1,2,3}) reject(t,512,420,rows,1);
    reject(t,512,420,INT64_C(2147483648),1);
    check(!retained::compute(t,512,nullptr,420,4,&v,1) &&
          !retained::compute(t,512,&byte,420,4,nullptr,1),"null inputs");
    v.input=nullptr;
    reject(t,512,420,4,1);
    v.input=&byte;
    v.output=nullptr;
    reject(t,512,420,4,1);
    int cases=0,scores=0;
    const unsigned saved=_mm_getcsr();
    for (unsigned rnd=0;rnd<4;++rnd) {
        _mm_setcsr((saved & ~0x6000u)|(rnd<<13));
        rng=0xb0612d43u;
        for (int rows:{4,5,6,7,8,12,16,64,160,176,336,342,352,512,672,688,1024,1027})
        for (int p=0;p<6;++p) for (int edge=0;edge<2;++edge) {
            one(rows,p,edge);
            ++cases;
            scores+=rows;
        }
        check((_mm_getcsr() & 0xffc0u)==(((saved & ~0x6000u)|(rnd<<13)) & 0xffc0u),
              "MXCSR control bits");
    }
    _mm_setcsr(saved);
    std::printf("retained Q6_K %d guarded strips, %d exact scores against both references\n",cases,scores);
}
