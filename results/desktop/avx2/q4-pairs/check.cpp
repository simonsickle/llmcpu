// Standalone Linux check. Compare the baseline AVX2 assembly and the
// candidate, plus a scalar score for both lanes and any single-row tail.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <random>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

#ifdef WIN_BRIDGE
#define ABI __attribute__((ms_abi))
#else
#define ABI
#endif
extern "C" {
void ABI llmcpu_q4raw_prep_avx2(int, void *, const void *);
void ABI llmcpu_q4raw_avx2(int, float *, const void *, const void *);
void ABI llmcpu_q4raw_strip_avx2(int, float *, const void *, const void *, int, size_t);
void ABI llmcpu_q4raw2_prep_avx2(int, void *, const void *);
void ABI llmcpu_q4raw2_avx2(int, float *, const void *, const void *, int);
}

struct Weight {
    uint16_t d, m;
    uint8_t metadata[12], code[128];
};
struct Input {
    float d;
    int8_t code[256];
    int16_t sums[16];
};
static_assert(sizeof(Input)==292 && sizeof(Weight)==144);

static void need(bool result, const char *label) {
    if (!result) {
        std::fprintf(stderr,"Failure: %s\n", label);
        std::exit(2);
    }
}

class Pages {
    const size_t page, used, room;
    unsigned char *const start;
    static unsigned char *reserve(size_t length) {
        auto *p=static_cast<unsigned char *>(mmap(nullptr,length,PROT_NONE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0));
        need(p!=MAP_FAILED,"guard allocation");
        return p;
    }
public:
    unsigned char *const bytes;
    Pages(size_t n, int align)
        : page(size_t(sysconf(_SC_PAGESIZE))), used(n),
          room(((n+31+page-1)/page)*page),
          start(reserve(room+2*page)),
          bytes(start+page+(align==0 ? 0 : room-n-(align==1 ? 0 : 12))) {
        need(!mprotect(start+page,room,PROT_READ|PROT_WRITE),"guard pages");
        std::memset(start+page,0x6d,room);
    }
    Pages(const Pages &) = delete;
    ~Pages() { munmap(start,room+2*page); }
    void lock(const void *data) {
        std::memcpy(bytes,data,used);
        need(!mprotect(start+page,room,PROT_READ),"protect input");
    }
    void verify() const {
        auto guard=[](unsigned char c){return c==0x6d;};
        need(std::all_of(start+page,bytes,guard) &&
             std::all_of(bytes+used,start+page+room,guard),"overwrote padding");
    }
};

struct Case {
    const int k, n;
    std::vector<Input> x;
    std::vector<Weight> w;
    Case(int blocks, int rows, bool edge=true) : k(blocks), n(rows), x(k), w(k*n) {
        std::mt19937 gen(uint32_t(152+111*k+123*n+edge));
        for (auto &b:x) {
            b.d=float(int(gen()%8193)-4096)/2897.0f;
            for (auto &q:b.code) q=int8_t(gen());
            for (auto &s:b.sums) s=int16_t(gen());
        }
        for (auto &b:w) {
            b.d=uint16_t((gen()&0x8000)|(gen()%0x5400));
            b.m=uint16_t((gen()&0x8000)|(gen()%0x4200));
            for (auto &s:b.metadata) s=uint8_t(gen());
            for (auto &q:b.code) q=uint8_t(gen());
        }
        if (edge) {
            for (auto &q:x[0].code) q=-128;
            x[0].sums[0]=x[0].sums[1]=32767;
            x[0].sums[2]=x[0].sums[3]=-32768;
            std::memset(w[0].metadata,255,12);
            std::memset(w[0].code,255,128);
            for (int b=0;b<k;++b) w[k+b].d=w[k+b].m=0x8000;
        }
    }
    float reference(int row) const {
        float product[8]{}, minimum[4]{};
        for (int b=0;b<k;++b) {
            const auto &a=w[row*k+b];
            const auto &in=x[b];
            int main[8]{}, subtract[4]{};
            const uint8_t *s=a.metadata;
            for (int g=0;g<8;++g) {
                const int scale=g<4 ? s[g]&63 : (s[g+4]&15)|((s[g-4]>>6)<<4);
                const int bias=g<4 ? s[g+4]&63 : (s[g+4]>>4)|((s[g]>>6)<<4);
                const int16_t sum=int16_t(int(in.sums[2*g])+in.sums[2*g+1]);
                subtract[g/2]+=bias*sum;
                for (int i=0;i<32;++i) {
                    const int q=(a.code[32*(g/2)+i]>>(4*(g%2)))&15;
                    main[i/4]+=scale*q*int(in.code[32*g+i]);
                }
            }
            const float d=_cvtsh_ss(a.d)*in.d;
            const float m=_cvtsh_ss(a.m)*(-in.d);
            for (int i=0;i<8;++i) product[i]=std::fma(d,float(main[i]),product[i]);
            for (int i=0;i<4;++i) minimum[i]=std::fma(m,float(subtract[i]),minimum[i]);
        }
        for (int i=0;i<4;++i) product[i]=product[i+4]+product[i];
        for (int i=0;i<2;++i) {
            product[i]=product[i]+product[i+2];
            minimum[i]=minimum[i+2]+minimum[i];
        }
        return (minimum[0]+minimum[1])+(product[0]+product[1]);
    }
    void run(bool pair, const void *weight, const void *input, void *panel, float *out) const {
        if (!pair) {
            llmcpu_q4raw_prep_avx2(k,panel,input);
            llmcpu_q4raw_strip_avx2(k,out,weight,panel,n,k*sizeof(Weight));
            return;
        }
        llmcpu_q4raw2_prep_avx2(k,panel,input);
        llmcpu_q4raw2_avx2(k,out,weight,panel,n&~1);
        if (n&1) {
            const auto *p=static_cast<const unsigned char *>(weight);
            llmcpu_q4raw_avx2(k,out+n-1,p+(n-1)*k*sizeof(Weight),input);
        }
    }
};

static void audit() {
    const unsigned saved=_mm_getcsr();
    size_t checked=0, scalar=0, cases=0;
    for (int k:{1,2,3,4,6,10,14,35,38,64,127,128,255,256})
    for (int n:{2,8,9,10,11,32,65}) for (int placement:{0,1,2}) {
        Case sample(k,n,placement!=2);
        Pages w(k*n*sizeof(Weight),placement), x(k*sizeof(Input),placement);
        w.lock(sample.w.data());
        x.lock(sample.x.data());
        Pages oldp(k*288,placement), newp(k*576,placement), a(n*4,placement), b(n*4,placement);
        for (unsigned mode:{0u,0x2000u,0x4000u,0x6000u}) {
            _mm_setcsr(0x1f80u|mode);
            std::memset(a.bytes,0x11,n*4);
            std::memset(b.bytes,0x22,n*4);
            sample.run(false,w.bytes,x.bytes,oldp.bytes,reinterpret_cast<float *>(a.bytes));
            sample.run(true,w.bytes,x.bytes,newp.bytes,reinterpret_cast<float *>(b.bytes));
            oldp.verify(); newp.verify(); a.verify(); b.verify();
            for (int i=0;i<n;++i) {
                if (std::memcmp(a.bytes+i*4,b.bytes+i*4,4)) {
                    std::fprintf(stderr,"Assembly mismatch at K=%d n=%d offset=%d mode=%x row=%d\n",
                                 k,n,placement,mode,i);
                    std::exit(2);
                }
                ++checked;
                if (i<2 || i==n-1) {
                    const float expected=sample.reference(i);
                    if (std::memcmp(a.bytes+i*4,&expected,4)) {
                        std::fprintf(stderr,"Scalar mismatch at K=%d n=%d offset=%d mode=%x row=%d\n",
                                     k,n,placement,mode,i);
                        std::exit(2);
                    }
                    ++scalar;
                }
            }
            ++cases;
        }
        _mm_setcsr(saved);
    }
    std::printf("PASS %zu guarded cases, %zu AVX2 score pairs, %zu scalar checks\n",cases,checked,scalar);
}

static double median(std::vector<double> v) {
    std::sort(v.begin(),v.end());
    return (v[v.size()/2]+v[(v.size()-1)/2])/2;
}

static void measure(int k, int n) {
    Case c(k,n,false);
    alignas(64) unsigned char panel[256*576];
    std::vector<float> a(n), b(n);
    constexpr int loops=24;
    auto timed=[&](bool pair){
        auto &out=pair ? b : a;
        const auto start=std::chrono::steady_clock::now();
        for (int j=0;j<loops;++j) c.run(pair,c.w.data(),c.x.data(),panel,out.data());
        return std::chrono::duration<double,std::nano>(std::chrono::steady_clock::now()-start).count()/(loops*k*n);
    };
    timed(false); timed(true);
    need(!std::memcmp(a.data(),b.data(),n*4),"timing warmup");
    std::vector<double> ratios, baseline, paired;
    for (int first:{0,1,1,0,1,0,0,1}) {
        const auto x=timed(first!=0), y=timed(first==0);
        const auto t0=first ? y : x, t1=first ? x : y;
        need(!std::memcmp(a.data(),b.data(),n*4),"timing scores");
        ratios.push_back(t0/t1);
        baseline.push_back(t0); paired.push_back(t1);
        std::printf("K=%d rows=%d order=%s x1=%.7f x2=%.7f ns/block ratio=%.6f\n",
                    k,n,first ? "x2,x1" : "x1,x2",t0,t1,t0/t1);
    }
    std::printf("K=%d rows=%d median x1=%.4f x2=%.4f ns/block paired=%.4fx wins=%d/%zu\n",
                k,n,median(baseline),median(paired),median(ratios),
                int(std::count_if(ratios.begin(),ratios.end(),[](double v){return v>1;})),ratios.size());
}

int main(int argc, char **argv) {
    need(argc==1 || (argc==2 && !std::strcmp(argv[1],"--time")),"expected no arguments or --time");
    audit();
    if (argc==2) {
        std::puts("Synthetic repeated AVX2 strips, one core, activation preparation included, 24 calls per arm");
        measure(6,8960);
        measure(35,1536);
        measure(10,9728);
        measure(38,2560);
    }
}
