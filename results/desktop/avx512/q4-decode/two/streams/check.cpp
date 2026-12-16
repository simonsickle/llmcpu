// Linux x86-64. Compare each raw kernel with the two real score lanes
// in llmcpu_q4rows_2, using the original packer and no GGML runtime.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <sys/mman.h>
#include <unistd.h>

struct llmcpu_row { const char * input; float * output; };
extern "C" {
void llmcpu_q4rows_pack2(int, void *, const llmcpu_row *);
void llmcpu_q4rows_2(int, float *, const void *, const void *);
using Product=void(int, float *, const void *, const void *, int, float *);
Product llmcpu_q4dual_512;
Product llmcpu_q4dual_split;
Product llmcpu_q4dual_t0_2;
Product llmcpu_q4dual_t1_4;
Product llmcpu_q4dual_t1_6;
}

#define CHECK(x) do { if (!(x)) { \
    std::fprintf(stderr,"failed at line %d: %s\n",__LINE__,#x); std::exit(1); \
} } while (false)

using byte = unsigned char;
class View {
    byte * base;
    size_t page, usable, size;
    static constexpr byte marker=0xa5;
public:
    byte * p;
    // Bias -1 ends at a protected page, 0 starts immediately after
    // one. Positive biases deliberately break cache-line alignment.
    View(size_t bytes, int bias) : size(bytes) {
        long system_page=sysconf(_SC_PAGESIZE);
        CHECK(system_page>0);
        page=size_t(system_page);
        usable=(size+(bias>0 ? size_t(bias) : 0)+page-1)/page*page;
        void * raw=mmap(nullptr,usable+2*page,PROT_NONE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
        CHECK(raw!=MAP_FAILED);
        base=static_cast<byte *>(raw)+page;
        CHECK(mprotect(base,usable,PROT_READ|PROT_WRITE)==0);
        std::memset(base,marker,usable);
        p=base+(bias<0 ? usable-size : size_t(bias));
    }
    View(const View &)=delete;
    View & operator=(const View &)=delete;
    void freeze() const { CHECK(mprotect(base,usable,PROT_READ)==0); }
    ~View() {
        for (const byte * q=base;q<p;++q) CHECK(*q==marker);
        for (const byte * q=p+size;q<base+usable;++q) CHECK(*q==marker);
        CHECK(munmap(base-page,usable+2*page)==0);
    }
};

static unsigned noise() {
    static uint32_t state=0x20988c44;
    state^=state<<13;
    state^=state>>17;
    state^=state<<5;
    return state;
}

template<class T>
static void put(byte * p,T x) { std::memcpy(p,&x,sizeof(x)); }

static void input(byte * x,int blocks,int token,int mode) {
    for (int b=0;b<blocks;++b,x+=292) {
        float d=float(1+noise()%239)/257.0f;
        if ((token+b)%2) d=-d;
        if (mode==3) d=token ? -0.0f : 0.0f;
        put(x,d);
        for (int j=0;j<16;++j) {
            int sum=0;
            for (int k=0;k<16;++k) {
                int q=int(noise()&255)-128;
                if (!j && !k) q=-128;
                if (mode==1) q=token ? 127 : -128;
                if (mode==2) q=(k+token)%2 ? -128 : 127;
                sum+=q;
                x[4+j*16+k]=byte(q);
            }
            put(x+260+2*j,int16_t(sum));
        }
    }
}

static void trial(int blocks,int rows,int bias,int mode) {
    const int stride=144*blocks;
    View w(rows*stride,bias>0 ? 1 : bias), panel(704*blocks,bias>0 ? 3 : bias);
    View x(292*blocks,bias>0 ? 5 : bias), y(292*blocks,bias>0 ? 7 : bias);
    input(x.p,blocks,0,mode);
    input(y.p,blocks,1,mode);
    x.freeze();
    y.freeze();
    const llmcpu_row vectors[2]={{reinterpret_cast<const char *>(x.p),nullptr},
                                 {reinterpret_cast<const char *>(y.p),nullptr}};
    llmcpu_q4rows_pack2(blocks,panel.p,vectors);
    panel.freeze();
    for (int i=0;i<rows*blocks;++i) {
        byte * p=w.p+i*144;
        // Signed finite binary16 factors. Include zero and subnormals.
        for (int j=0;j<2;++j) {
            unsigned bits=noise()%0x4800;
            if (i%19==3) bits=j;
            if (noise()&1) bits|=0x8000;
            put(p+2*j,uint16_t(bits));
        }
        for (int j=4;j<144;++j) p[j]=mode==1 ? 255 : byte(noise());
    }
    w.freeze();
    CHECK(rows>0 && rows%4==0 && rows<=128);
    alignas(32) float expected[128][4]{};
    for (int i=0;i<rows;++i) {
        llmcpu_q4rows_2(blocks,expected[i],w.p+i*stride,panel.p);
        CHECK(std::isfinite(expected[i][0]) && std::isfinite(expected[i][1]));
    }
    static const struct { const char * name; Product * run; } paths[]={
        {"dual",llmcpu_q4dual_512}, {"split",llmcpu_q4dual_split},
        {"t0_2",llmcpu_q4dual_t0_2}, {"t1_4",llmcpu_q4dual_t1_4}, {"t1_6",llmcpu_q4dual_t1_6}
    };
    for (const auto & path : paths) {
        // Independent protected destinations. A skipped store cannot pass,
        // even when the correct result happens to be exactly zero.
        View a(4*rows,bias>0 ? 4 : bias), b(4*rows,bias>0 ? 12 : bias);
        for (int i=0;i<rows;++i) {
            for (int t=0;t<2;++t) {
                uint32_t bits;
                std::memcpy(&bits,expected[i]+t,4);
                put((t ? b.p : a.p)+4*i,~bits);
            }
        }
        path.run(blocks,reinterpret_cast<float *>(a.p),w.p,panel.p,rows,
                 reinterpret_cast<float *>(b.p));
        for (int i=0;i<rows;++i) {
            for (int t=0;t<2;++t) {
                const byte * actual=(t ? b.p : a.p)+4*i;
                if (std::memcmp(actual,expected[i]+t,4)) {
                    float value;
                    std::memcpy(&value,actual,4);
                    std::fprintf(stderr,"%s blocks=%d rows=%d bias=%d mode=%d row=%d token=%d: %a != %a\n",
                                 path.name,blocks,rows,bias,mode,i,t,value,expected[i][t]);
                    std::exit(1);
                }
            }
        }
    }
}

int main() {
    CHECK(__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
          __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512vnni"));
    // Every positive width fitting dispatch.cpp's 144 KiB row_panel.
    // Four rows must never hint. With eight rows, the first group
    // may look ahead as far as the final byte of the second group.
    for (int blocks=1;blocks<=256*576/704;++blocks)
        for (int rows : {4,8}) trial(blocks,rows,-1,0);
    for (int blocks : {1,2,3,4,5,6,7,8,10,12,16,20,24,32,35,38,64,128,209})
        for (int rows : {4,8,12,32,68,128})
            for (int bias : {-1,0,1}) trial(blocks,rows,bias,0);
    for (int mode : {1,2,3})
        for (int blocks : {1,6,10,35,38})
            for (int bias : {-1,0,1}) trial(blocks,12,bias,mode);
    std::puts("PASS Q4_K dual traversal guarded inputs and all five score pairs");
}
