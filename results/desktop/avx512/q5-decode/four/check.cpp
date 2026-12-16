// Standalone Linux control for contiguous Q5_K strips. Always compare
// bit patterns with both scalar arithmetic and the old prepared x1 dot.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <new>
#include <random>
#include <sys/mman.h>
#include <unistd.h>

extern "C" {
// Unrelated kernels in the same assembly object reference this table.
// None of the tested Q5 routines use it.
float ggml_table_f32_f16[65536];
void llmcpu_q4raw_prep_512(int,void *,const void *);
using Single = void(int,float *,const void *,const void *);
using Four = void(int,float *,const void *,const void *,int,size_t);
Single llmcpu_q5raw_prepared_512_split, llmcpu_q5raw_prepared_512_fma;
Four llmcpu_q5raw4_512_split, llmcpu_q5raw4_512_fma;
}

struct Weight {
    uint16_t d, minimum;
    uint8_t scale[12], high[32], low[128];
};
struct Input {
    float d;
    int8_t code[256];
    int16_t sums[16];
};
static_assert(sizeof(Weight)==176 && sizeof(Input)==292);

static void require(bool ok,const char *reason) {
    if (ok) return;
    std::fprintf(stderr,"Failure %s\n",reason);
    std::exit(2);
}

// Place either the first byte or the last byte against a guard page.
template<class T> class Guard {
    char *base;
    size_t page,length;
public:
    T *p;
    Guard(size_t n,bool end) {
        page=size_t(sysconf(_SC_PAGESIZE));
        const size_t bytes=n*sizeof(T);
        length=(bytes+page-1)/page*page;
        base=static_cast<char *>(mmap(nullptr,length+page*2,PROT_NONE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0));
        require(base!=MAP_FAILED && mprotect(base+page,length,PROT_READ|PROT_WRITE)==0,"mapping");
        p=::new (base+page+(end ? length-bytes : 0)) T[n]{};
    }
    Guard(const Guard&)=delete;
    Guard& operator=(const Guard&)=delete;
    void seal() { require(mprotect(base+page,length,PROT_READ)==0,"read-only input"); }
    ~Guard() { munmap(base,length+page*2); }
};

static uint32_t bits(float f) {
    uint32_t u;
    std::memcpy(&u,&f,4);
    return u;
}

// Decode fields in GGUF order. Four adjacent codes feed one lane of
// the product. The minimum has just one FP32 accumulator per row.
static float scalar(int k,const Weight *w,const Input *x,bool fused) {
    float a[8]{},minimum=0;
    for (int i=0;i<k;++i) {
        int dot[8]{}, correction=0;
        const auto &q=w[i];
        const auto s=q.scale;
        for (int g=0;g<8;++g) {
            const int scale=g<4 ? s[g]&63 : (s[g+4]&15)|((s[g-4]>>6)<<4);
            const int m=g<4 ? s[g+4]&63 : (s[g+4]>>4)|((s[g]>>6)<<4);
            // VPHADDW wraps out-of-range synthetic sums to signed words.
            const int pair=x[i].sums[2*g]+x[i].sums[2*g+1];
            correction+=m*(int(uint16_t(pair+32768))-32768);
            for (int j=0;j<32;++j) {
                const int low=(q.low[g/2*32+j]>>(4*(g%2)))&15;
                const int high=(q.high[j]>>g)&1;
                dot[j/4]+=(low+16*high)*scale*x[i].code[g*32+j];
            }
        }
        const float d=x[i].d*_cvtsh_ss(q.d);
        const float dm=-x[i].d*_cvtsh_ss(q.minimum);
        for (int j=0;j<8;++j) a[j]=std::fma(d,float(dot[j]),a[j]);
        minimum=fused ? std::fma(dm,float(correction),minimum) : minimum+dm*float(correction);
    }
    for (int step:{4,2,1})
        for (int j=0;j<step;++j) a[j]+=a[j+step];
    return a[0]+minimum;
}

static std::mt19937 gen(4951);

enum Pattern { random_data, planes, extremes, zeros, distinguish };
static void fill(Weight *w,Input *x,int k,int rows,Pattern type) {
    for (int i=0;i<k;++i) {
        auto &a=x[i];
        a.d=float(int(gen()%65536)-32768)/1473.f;
        for (auto &c:a.code) c=int8_t(int(gen()%256)-128);
        a.code[i%256]=-128;
        for (int j=0;j<16;++j)
            for (int v=0;v<16;++v) a.sums[j]+=a.code[16*j+v];
        if (type==extremes) {
            std::fill_n(a.code,256,i%2 ? 127 : -128);
            for (auto &s:a.sums) s=int16_t(i%2 ? -32768 : 32767);
        } else if (type==distinguish) {
            a={};
            a.code[0]=a.sums[0]=3;
            a.d=i ? -0x1.000002p0f : 1.f;
        }
    }
    for (int r=0;r<rows;++r) for (int i=0;i<k;++i) {
        auto &q=w[r*k+i];
        q.d=uint16_t((gen()&0x8000)|(gen()%0x7c00));
        q.minimum=uint16_t((gen()&0x8000)|(gen()%0x7c00));
        for (auto &v:q.scale) v=uint8_t(gen());
        for (auto &v:q.low) v=uint8_t(gen());
        for (auto &v:q.high) v=uint8_t(gen());
        if (type==planes) {
            std::fill_n(q.low,128,0);
            std::fill_n(q.high,32,r<8 ? 1<<r : r%2 ? 0xaa : 0x55);
            q.d=0x3c00;
            q.minimum=0;
        } else if (type==extremes) {
            std::fill_n(q.scale,12,255);
            std::fill_n(q.high,32,255);
            std::fill_n(q.low,128,255);
        } else if (type==zeros) {
            q.d=(r&1)<<15;
            q.minimum=(r&2)<<14;
        } else if (type==distinguish) {
            q={};
            q.minimum=0x3c00;
            q.scale[4]=1;
        }
    }
}

static int calls,checked;
static void test(int k,int rows,bool end,Pattern type) {
    Guard<Weight> w(k*rows,end);
    Guard<Input> x(k,end);
    Guard<unsigned char> panel(k*288,end);
    Guard<float> output(rows+1,end);
    fill(w.p,x.p,k,rows,type);
    w.seal();
    x.seal();
    llmcpu_q4raw_prep_512(k,panel.p,x.p);
    panel.seal();
    float *out=output.p+int(end);
    for (bool fused:{false,true}) {
        auto one=fused ? llmcpu_q5raw_prepared_512_fma : llmcpu_q5raw_prepared_512_split;
        auto four=fused ? llmcpu_q5raw4_512_fma : llmcpu_q5raw4_512_split;
        std::memset(output.p,0xff,(rows+1)*sizeof(float));
        const unsigned initial=_mm_getcsr() & ~63u;
        four(k,out,w.p,panel.p,rows,k*sizeof(Weight));
        require((_mm_getcsr() & ~63u)==initial,"MXCSR");
        require(bits(output.p[end ? 0 : rows])==0xffffffffu,"write beyond output");
        ++calls;
        for (int r=0;r<rows;++r) {
            float ref;
            one(k,&ref,w.p+r*k,panel.p);
            const float target=scalar(k,w.p+r*k,x.p,fused);
            if (type==distinguish && _MM_GET_ROUNDING_MODE()==_MM_ROUND_NEAREST)
                require(bits(target)==(fused ? 0x34c00000u : 0x35000000u),"split and fused control");
            if (bits(ref)!=bits(target) || bits(out[r])!=bits(target)) {
                std::fprintf(stderr,"k=%d rows=%d row=%d end=%d pattern=%d fused=%d mxcsr=%x "
                             "scalar=%08x x1=%08x x4=%08x\n",k,rows,r,end,type,fused,initial,
                             bits(target),bits(ref),bits(out[r]));
                std::exit(2);
            }
            ++checked;
        }
    }
}

int main() {
    const unsigned saved=_mm_getcsr();
    for (unsigned mode:{0u,1u,2u,3u}) {
        _mm_setcsr(0x1f80u|(mode<<13));
        gen.seed(4951);
        for (bool end:{false,true}) {
            test(2,8,end,distinguish);
            test(1,12,end,planes);
            test(3,16,end,extremes);
            test(5,12,end,zeros);
            for (int k:{1,2,4,6,10,23,35,38,64,129,512})
                for (int rows:{4,8,12,28,172}) test(k,rows,end,random_data);
        }
    }
    _mm_setcsr(saved);
    std::printf("PASS %d guarded Q5_K x4 calls and %d scores in all four rounding modes\n",calls,checked);
}
