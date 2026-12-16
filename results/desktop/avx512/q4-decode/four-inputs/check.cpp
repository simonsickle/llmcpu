// Guard every descriptor, activation and output region. The three compared
// products share a packed panel but the single-input oracle never reads it.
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
void llmcpu_q4raw_512(int,float *,const void *,const void *);
void llmcpu_q4rows_pack4(int,void *,const llmcpu_row *);
void llmcpu_q4rows_4(int,float *,const void *,const void *);
void llmcpu_q4quad_split(int,const llmcpu_row *,const void *,const void *,int);
void llmcpu_q4quad_word(int,const llmcpu_row *,const void *,const void *,int);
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
        if (mode==3) d=token%2 ? -0.0f : 0.0f;
        put(x,d);
        for (int j=0;j<16;++j) {
            int sum=0;
            for (int k=0;k<16;++k) {
                int q=int(noise()&255)-128;
                if (!j && !k) q=-128;
                if (mode==1) q=token%2 ? 127 : -128;
                if (mode==2) q=(k+token)%2 ? -128 : 127;
                sum+=q;
                x[4+j*16+k]=byte(q);
            }
            put(x+260+2*j,int16_t(sum));
        }
    }
}

static void trial(int blocks,int rows,int bias,int mode) {
    CHECK(blocks>=1 && blocks<=121 && rows>0 && rows%4==0 && rows<=128);
    const int stride=144*blocks;
    auto offset=[&](int n) { return bias>0 ? n : bias; };
    View w(rows*stride,offset(1)), panel(1216*blocks,offset(3));
    View descriptors(4*sizeof(llmcpu_row),offset(8));
    View x[]={View(292*blocks,offset(5)), View(292*blocks,offset(7)),
              View(292*blocks,offset(9)), View(292*blocks,offset(11))};
    View out[]={View(4*rows,offset(4)), View(4*rows,offset(12)),
                View(4*rows,offset(20)), View(4*rows,offset(28))};

    auto *vectors=::new (descriptors.p) llmcpu_row[4];
    for (int t=0;t<4;++t) {
        input(x[t].p,blocks,t,mode);
        x[t].freeze();
        // The destinations do not have a common stride or address order.
        constexpr int dest[]={2,0,3,1};
        vectors[t]={reinterpret_cast<const char *>(x[t].p),::new (out[dest[t]].p) float[rows]};
    }
    descriptors.freeze();
    llmcpu_q4rows_pack4(blocks,panel.p,vectors);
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
    auto compare=[&](const char *name,int i,int t,float value,float expected) {
        if (std::memcmp(&value,&expected,4)) {
            std::fprintf(stderr,"%s blocks=%d rows=%d bias=%d mode=%d row=%d token=%d: %a != %a\n",
                         name,blocks,rows,bias,mode,i,t,value,expected);
            std::exit(1);
        }
    };
    // A missed store must fail even when the right answer is zero.
    auto poison=[](float *dst,float expected) {
        uint32_t bits;
        std::memcpy(&bits,&expected,4);
        bits=~bits;
        std::memcpy(dst,&bits,4);
    };
    float expected[128][4];
    for (int i=0;i<rows;++i) {
        alignas(32) float values[8];
        for (int t=0;t<4;++t) {
            llmcpu_q4raw_512(blocks,&expected[i][t],w.p+i*stride,x[t].p);
            CHECK(std::isfinite(expected[i][t]));
            poison(values+t,expected[i][t]);
        }
        llmcpu_q4rows_4(blocks,values,w.p+i*stride,panel.p);
        for (int t=0;t<4;++t) compare("x1",i,t,values[t],expected[i][t]);
    }
    const struct { const char *name; decltype(&llmcpu_q4quad_split) run; } paths[]={
        {"split",llmcpu_q4quad_split}, {"word",llmcpu_q4quad_word},
    };
    for (const auto &path : paths) {
        for (int i=0;i<rows;++i)
            for (int t=0;t<4;++t) poison(vectors[t].output+i,expected[i][t]);
        path.run(blocks,vectors,w.p,panel.p,rows);
        for (int i=0;i<rows;++i)
            for (int t=0;t<4;++t) compare(path.name,i,t,vectors[t].output[i],expected[i][t]);
    }
}

int main() {
    CHECK(llmcpu::detect().evex());
    // All widths fitting one four-input panel in the 144 KiB workspace.
    static_assert(256*576/1216==121);
    for (int blocks=1;blocks<=121;++blocks)
        for (int rows : {4,8}) trial(blocks,rows,-1,0);
    for (int blocks : {1,2,3,4,5,6,7,8,10,12,16,20,24,32,35,38,64,120,121})
        for (int rows : {4,8,12,32,64,68,128})
            for (int bias : {-1,0,1}) trial(blocks,rows,bias,0);
    for (int mode : {1,2,3})
        for (int blocks : {1,6,10,35,38})
            for (int bias : {-1,0,1}) trial(blocks,12,bias,mode);
    std::puts("PASS Q4_K quad traversal guarded inputs and four independent score streams");
}
