// Exercise the same wrapped symbols as real grouped attention.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <immintrin.h>
#include <random>
#include <vector>
#include <sys/mman.h>
#include <unistd.h>

extern "C" void llmcpu_kv_scores2(int,float *,const void *,const float *,int,size_t);
extern "C" void llmcpu_kv_values2(int,float *,const void *,int);
extern "C" int kvwide_mode(int,int);
extern "C" void kvwide_counts(uint64_t *);

namespace {
struct Step {
    const char * value;
    float add[3],scale[3];
    uint32_t changed;
};
static_assert(sizeof(Step)==40);
[[noreturn]] void fail(const char * label,int n=0,int w=0,int test=0) {
    std::fprintf(stderr,"FAIL %s rows=%d width=%d test=%d\n",label,n,w,test);
    std::exit(2);
}
struct End {
    char * base, * data;
    size_t size;
    explicit End(size_t bytes) {
        const size_t page=sysconf(_SC_PAGESIZE);
        size=(1+(bytes+page-1)/page)*page;
        base=static_cast<char *>(mmap(nullptr,size,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0));
        if (base==MAP_FAILED || mprotect(base+size-page,page,PROT_NONE)!=0) fail("guard page");
        data=base+size-page-bytes;
    }
    ~End() { if (munmap(base,size)) std::abort(); }
    End(const End &)=delete;
    End & operator=(const End &)=delete;
};

uint64_t checked=0, rows=0, old=0;
std::mt19937 rng(7163341);
float sample() {
    return float(int(rng()%131073)-65536)*(1.f/8192.f);
}
uint16_t half(int j, int t) {
    if (t==1) return j%2 ? 0 : 0x8000;
    if (t==2) {
        constexpr uint16_t patterns[]={0,0x8000,1,0x8001,0x03ff,0x0400,0x7bff,0xfbff,0x3555,0xb555};
        return patterns[j%10];
    }
    return _cvtss_sh(sample(),_MM_FROUND_TO_NEAREST_INT);
}

void test(int n,int w,int t) {
    const size_t stride=t==3 ? 2*w*8 : 2*w+2*t;
    End keys((n-1)*stride+2*w),values((n-1)*stride+2*w),queries(2*w*4),records(n*sizeof(Step));
    auto * q=reinterpret_cast<float *>(queries.data);
    const size_t output=(2*n+2*w)*sizeof(float);
    std::vector<char> expected(output);
    for (int x=0;x<2*w;++x) q[x]=sample();
    for (int j=0; j<n; ++j) {
        auto * k=reinterpret_cast<uint16_t *>(keys.data+j*stride);
        auto * v=reinterpret_cast<uint16_t *>(values.data+(n-1-j)*stride);
        for (int x=0;x<w;++x) {
            k[x]=half(x+3*j,t);
            v[x]=half(x+11*j+5,t);
        }
        Step step{};
        step.value=reinterpret_cast<char *>(v);
        for (int h=0; h<2; ++h) {
            const bool event=t==1 || (t>1 && (j+2*h)%5==0);
            step.scale[h]=event ? (t==1 ? 0.f : (rng()%999)/1000.f) : 1.f;
            step.add[h]=event ? 1.f : sample()*.1f;
            step.changed|=event;
        }
        std::memcpy(records.data+j*sizeof(Step),&step,sizeof(step));
    }
    std::vector<float> initial(2*w);
    for (auto & f: initial) f=sample();
    for (int mode : {0,1}) {
        if (!kvwide_mode(mode,1)) fail("mode");
        End scores(2*n*4),sums(2*w*4);
        auto * y=reinterpret_cast<float *>(scores.data);
        auto * z=reinterpret_cast<float *>(sums.data);
        std::copy(initial.begin(),initial.end(),z);
        llmcpu_kv_scores2(n,y,keys.data,q,w,stride);
        llmcpu_kv_values2(n,z,records.data,w);
        const int offset=(mode && w==128 && n<=48) ? 2 : 0;
        uint64_t counts[4]{};
        kvwide_counts(counts);
        for (int i=0;i<4;++i) if (counts[i]!=((i/2==offset/2) ? uint64_t(n) : 0)) fail("counter",n,w,t);
        if (mode==0) {
            std::memcpy(expected.data(),y,2*n*4);
            std::memcpy(expected.data()+2*n*4,z,2*w*4);
        } else {
            if (std::memcmp(expected.data(),y,2*n*4)) fail("score bits",n,w,t);
            if (std::memcmp(expected.data()+2*n*4,z,2*w*4)) fail("value bits",n,w,t);
            if (offset) {
                checked+=2*n+2*w;
                rows+=n;
            } else old+=2*n+2*w;
        }
    }
}
}

int main(int argc,char ** argv) {
    if (argc!=2 || (std::strcmp(argv[1],"on") && std::strcmp(argv[1],"off"))) return 2;
    const bool on=!std::strcmp(argv[1],"on");
    if (kvwide_mode(2,1) || kvwide_mode(-1,0) || kvwide_mode(0,-1) ||
        !kvwide_mode(0,1) || kvwide_mode(1,1)!=on) fail("dispatch");
    if (on) {
        for (int t=0;t<5;++t) for (int n=1;n<=49;++n) test(n,128,t);
        for (int n: {1,3,48}) test(n,256,0);
    }
    std::printf("PASS AVX512=%d rows=%lu checked=%lu fallback=%lu\n",on,
                (unsigned long)rows,(unsigned long)checked,(unsigned long)old);
}
