// Linux. Exercise the actual linked Q4_K row dispatcher, including
// activation preparation, both narrow encodings and the singleton tail.
#include "cpu.hpp"
#include "ggml-cpu.h"
#include "ggml-cpu-impl.h"
#include "rows.h"
#include <algorithm>
#include <atomic>
#include <memory>
#include <new>
#include <vector>
#include <xmmintrin.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <sys/mman.h>
#include <unistd.h>

extern "C" {
void stock_q4raw(int,float *,size_t,const void *,size_t,const void *,size_t,int);
using Prepare=void(int,void *,const void *,void *,int);
using Product=void(int,const llmcpu_row *,const void *,const void *,int,size_t);
using Single=void(int,float *,const void *,const void *,int,size_t);
Prepare llmcpu_q4m_prepare,__real_llmcpu_q4m_prepare;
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


namespace {
constexpr auto type=GGML_TYPE_Q4_K;
std::atomic<int> calls[3][5]{},packed{},scores{};
constexpr int avx2=1,vnni=2;

// Check every prepared byte against the original Q8_K blocks, including
// the 16-bit wrapping addition of neighboring sums.
void panel_bytes(int k,const llmcpu_row *v,const void *panel,int n) {
    const auto *base=static_cast<const byte *>(panel);
    for (int i=0;i<k;++i,base+=288*n) for (int t=0;t<n;++t) {
        const auto *x=reinterpret_cast<const byte *>(v[t].input)+292*i;
        CHECK(!std::memcmp(x+4,base+256*t,256));
        for (int j=0;j<8;++j) {
            uint16_t a,b;
            std::memcpy(&a,x+260+4*j,2);
            std::memcpy(&b,x+262+4*j,2);
            const uint16_t sum=uint16_t(a+b);
            CHECK(!std::memcmp(&sum,base+256*n+16*t+2*j,2));
        }
        for (int j=0;j<4;++j) CHECK(!std::memcmp(x,base+272*n+16*t+4*j,4));
    }
}

void reset() {
    for (auto &row : calls) for (auto &count : row) count=0;
    packed=0;
    scores=0;
}

struct Expected {
    int groups[5]{};
    int preparations=0, products=0;
    void add(int k,int m,int n) {
        if (m<8 || n<2 || n>8 || k>256) return;
        const int limit=std::min(4,512/k);
        const int total=(n+limit-1)/limit;
        for (int i=0;i<total;++i) {
            const int width=n/total+(i<n%total);
            ++groups[width];
            if (width>1) {
                preparations+=width;
                products+=width*m;
            }
        }
    }
    void verify(int path,bool check_single) const {
        CHECK(packed==preparations && scores==products);
        for (int s : {avx2,vnni}) for (int n=check_single ? 1 : 2;n<=4;++n) {
            const int expected=s==path ? groups[n] : 0;
            if (calls[s][n]!=expected) {
                std::fprintf(stderr,"path %d width %d got %d expected %d\n",s,n,calls[s][n].load(),expected);
                std::exit(1);
            }
        }
    }
};
}

extern "C" void __wrap_llmcpu_q4m_prepare(int k,void *codes,const void *x,void *sums,int n) {
    CHECK(k>=1 && n>=2 && n<=4 && k*n<=512);
    ++packed;
    __real_llmcpu_q4m_prepare(k,codes,x,sums,n);
}

#define GROUP(isa,n) \
    extern "C" Product llmcpu_q4m_##isa##_##n,__real_llmcpu_q4m_##isa##_##n; \
    extern "C" void __wrap_llmcpu_q4m_##isa##_##n(int k,const llmcpu_row *v,const void *w, \
                                                   const void *panel,int m,size_t stride) { \
        CHECK(k>=1 && k*n<=512 && m>=8 && stride>=size_t(k)*144); \
        ++calls[isa][n]; \
        scores+=m*n; \
        panel_bytes(k,v,panel,n); \
        __real_llmcpu_q4m_##isa##_##n(k,v,w,panel,m,stride); \
    }
#define ONE(isa) \
    extern "C" Single __real_llmcpu_q4raw_strip_##isa; \
    extern "C" void __wrap_llmcpu_q4raw_strip_##isa(int k,float *out,const void *w, \
                                                    const void *panel,int m,size_t stride) { \
        ++calls[isa][1]; \
        __real_llmcpu_q4raw_strip_##isa(k,out,w,panel,m,stride); \
    }
GROUP(avx2,2)
GROUP(avx2,3)
GROUP(avx2,4)
GROUP(vnni,2)
GROUP(vnni,3)
GROUP(vnni,4)
ONE(avx2)
ONE(vnni)
#undef GROUP
#undef ONE

namespace {
void fill(byte *w,int blocks) {
    for (int i=0;i<blocks;++i,w+=144) {
        put(w,uint16_t(0x1100+(noise()&4095)));
        put(w+2,uint16_t(0x1800+(noise()&2047)));
        for (int j=4;j<144;j+=4) put(w+j,uint32_t(noise()));
    }
}

void reference(int k,int m,const byte *w,size_t stride,const void *x,float *out) {
    for (int i=0;i<m;++i) {
        stock_q4raw(256*k,out+i,0,w+i*stride,0,x,0,1);
        CHECK(std::isfinite(out[i]));
    }
}

// Verify the exposed gate before packing. Neither input is writable,
// including the alias cases which would otherwise corrupt a future read.
void declines(bool disabled) {
    View weights(8*144,-1),x(292,-1),y(292,-1);
    fill(weights.p,8);
    input(x.p,1,0,0);
    input(y.p,1,1,0);
    weights.freeze();
    x.freeze();
    y.freeze();
    const auto *w=reinterpret_cast<const char *>(weights.p);
    float out[16];
    std::fill_n(out,16,-7.f);
    llmcpu_row v[3]={{reinterpret_cast<const char *>(x.p),out},
                     {reinterpret_cast<const char *>(y.p),out+8},{nullptr,nullptr}};
    reset();
    CHECK(!llmcpu_q4_batch(257*256,w,144*257,8,v,2));
    if (disabled) CHECK(!llmcpu_q4_batch(256,w,144,8,v,2));
    for (int n : {0,1,9}) CHECK(!llmcpu_q4_batch(256,w,144,8,v,n));
    for (int k : {-256,0,255,257}) CHECK(!llmcpu_q4_batch(k,w,144,8,v,2));
    for (int m : {-4,0,4,7}) CHECK(!llmcpu_q4_batch(256,w,144,m,v,2));
    CHECK(!llmcpu_q4_batch(256,w,144,int64_t(INT32_MAX)+1,v,2));
    for (size_t pitch : {size_t(0),size_t(143),SIZE_MAX})
        CHECK(!llmcpu_q4_batch(256,w,pitch,8,v,2));
    CHECK(!llmcpu_q4_batch(256,nullptr,144,8,v,2));
    CHECK(!llmcpu_q4_batch(256,w,144,8,nullptr,2));
    for (int t=0;t<2;++t) {
        const auto copy=v[t];
        v[t].input=nullptr;
        CHECK(!llmcpu_q4_batch(256,w,144,8,v,2));
        v[t]=copy;
        for (float *p : {static_cast<float *>(nullptr),out+1,
                         reinterpret_cast<float *>(weights.p),reinterpret_cast<float *>(y.p)}) {
            v[t].output=p;
            CHECK(!llmcpu_q4_batch(256,w,144,8,v,2));
        }
        v[t]=copy;
    }
    CHECK(!llmcpu_q4_batch(256,reinterpret_cast<const char *>(UINTPTR_MAX-7),144,8,v,2));
    v[1].input=reinterpret_cast<const char *>(UINTPTR_MAX-7);
    CHECK(!llmcpu_q4_batch(256,w,144,8,v,2));
    v[1].input=v[0].input;
    v[1].output=reinterpret_cast<float *>(UINTPTR_MAX-15);
    CHECK(!llmcpu_q4_batch(256,w,144,8,v,2));
    Expected{}.verify(0,true);
    for (float f : out) CHECK(f==-7.f);
}

// Run exactly the caller's packed panel size between guard pages.
// The dispatcher itself uses fixed thread-local storage.
void raw(int k,int n,int m,const llmcpu_row *v,const void *w,size_t stride,int bias,int path) {
    static Product * const kernels[2][3]={
        {llmcpu_q4m_avx2_2,llmcpu_q4m_avx2_3,llmcpu_q4m_avx2_4},
        {llmcpu_q4m_vnni_2,llmcpu_q4m_vnni_3,llmcpu_q4m_vnni_4}
    };
    View panel(288*k*n,bias>0 ? 3 : bias);
    for (int j=0;j<n;++j)
        llmcpu_q4m_prepare(k,panel.p+256*j,v[j].input,panel.p+256*n+16*j,n);
    panel.freeze();
    kernels[path-1][n-2](k,v,w,panel.p,m,stride);
}

void trial(int k,int m,int n,int bias,int pattern,int path) {
    const int pitch=k+(bias!=0),stride=144*pitch;
    View weights((m-1)*stride+144*k,bias>0 ? 2 : bias);
    for (int r=0;r<m;++r) {
        byte *w=weights.p+r*stride;
        fill(w,k);
        for (int i=0;i<k;++i,w+=144) {
            if (pattern==1 || pattern==2) {
                put(w,uint16_t(0x3c00));
                put(w+2,uint16_t(0x4200));
                std::memset(w+4,255,140);
            }
            if (pattern==5 || pattern==6) {
                put(w,uint16_t(pattern==5 ? 1 : 0x7bff));
                put(w+2,uint16_t(pattern==5 ? 0x8001 : 0xfbff));
            }
            if (pattern==8) {
                CHECK(m==96);
                std::memset(w+4,0,12);
                w[4+r/8]=byte(1u<<(r%8));
            }
        }
    }
    weights.freeze();
    std::unique_ptr<View> src[8],dst[8];
    llmcpu_row v[8];
    std::vector<float> ref(n*m);
    for (int t=0;t<n;++t) {
        src[t]=std::make_unique<View>(292*k,bias>0 ? 4 : bias);
        dst[t]=std::make_unique<View>(4*m,bias>0 ? 12 : bias);
        byte *x=src[t]->p;
        input(x,k,t,pattern);
        for (int i=0;i<k;++i) {
            if (pattern==4) {
                for (int j=0;j<16;++j)
                    put(x+292*i+260+2*j,int16_t((j/2+t)%2 ? 32767 : -32768));
            }
            if (pattern==7) put(x+292*i,uint32_t((i+t)%2 ? 1 : 0x80000001));
        }
        src[t]->freeze();
        v[t]={reinterpret_cast<const char *>(x),::new (dst[t]->p) float[m]};
        reference(k,m,weights.p,stride,x,ref.data()+t*m);
    }
    const char *w=reinterpret_cast<const char *>(weights.p);
    const bool selected=n>=2 && k<=256 && m>=8;
    for (int pass=0;pass<3;++pass) {
        if (pass==2 && (!selected || n>4 || k*n>512)) continue;
        for (int j=0;j<n;++j) std::memset(v[j].output,0xff,4*m);
        reset();
        Expected expected;
        expected.add(k,m,n);
        if (pass==0) {
            CHECK(llmcpu_q4_batch(256*k,w,stride,m,v,n)==selected);
        } else if (pass==1) {
            llmcpu_pairs(type,256*k,w,stride,m,v,n);
            if (!selected && m>=8 && k<=512) expected.groups[1]=n;
        } else {
            raw(k,n,m,v,w,stride,bias,path);
        }
        expected.verify(path,true);
        for (int t=0;t<n;++t) for (int r=0;r<m;++r) {
            uint32_t want=UINT32_MAX,got;
            if (pass || selected) std::memcpy(&want,ref.data()+t*m+r,4);
            std::memcpy(&got,v[t].output+r,4);
            if (want!=got) {
                std::fprintf(stderr,"k=%d m=%d n=%d bias=%d pattern=%d path=%d pass=%d t=%d r=%d "
                             "got=%08x expected=%08x\n",k,m,n,bias,pattern,path,pass,t,r,got,want);
                std::exit(1);
            }
        }
    }
}

void direct(int path) {
    CHECK((path==avx2 || path==vnni) && !llmcpu_avx512() && llmcpu_vnni()==(path==vnni));
    declines(false);
    for (int k : {1,2,3,4,6,10,35,38,128,129,170,171,255,256,257,512,513})
        for (int n=2;n<=8;++n) for (int bias : {-1,0}) trial(k,bias ? 9 : 8,n,bias,0,path);
    for (int m : {7,8,12,64,128}) for (int n : {1,2,3,4,5,6,7,8})
        trial(6,m,n,1,0,path);
    const auto saved=_mm_getcsr();
    for (unsigned rounding : {0u,0x2000u,0x4000u,0x6000u}) {
        _mm_setcsr(0x1f80u|rounding);
        for (int pattern=1;pattern<=8;++pattern)
            for (int n : {2,3,4}) trial(3,pattern==8 ? 96 : 11,n,-1,pattern,path);
    }
    _mm_setcsr(saved);
}

// Run actual GGML F32 input conversion, dispatch and output stores.
// The routed graph alternates the slot assigned to each expert.
void graph(int k,int m,int n,bool routed,int nth,int path) {
    const int slots=routed ? 2 : 1, width=256*k;
    auto *ctx=ggml_init({8u<<20,nullptr,false});
    auto *w=ggml_new_tensor_3d(ctx,type,width,m,slots);
    auto *x=routed ? ggml_new_tensor_3d(ctx,GGML_TYPE_F32,width,slots,n)
                   : ggml_new_tensor_2d(ctx,GGML_TYPE_F32,width,n);
    auto *ids=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,slots,n);
    auto *data=static_cast<byte *>(w->data);
    fill(data,slots*m*k);
    std::vector<float> ref(slots*n*m);
    std::vector<byte> q(292*k);
    const auto quantize=ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float;
    for (int t=0;t<n*slots;++t) {
        const int expert=(t+t/slots)%slots;
        static_cast<int32_t *>(ids->data)[t]=expert;
        auto *f=static_cast<float *>(x->data)+t*width;
        for (int j=0;j<width;++j) f[j]=float(int(noise()%2049)-1024)/512.f;
        quantize(f,q.data(),width);
        reference(k,m,data+expert*w->nb[2],w->nb[1],q.data(),ref.data()+t*m);
    }
    auto *out=routed ? ggml_mul_mat_id(ctx,w,x,ids) : ggml_mul_mat(ctx,w,x);
    auto *g=ggml_new_graph_custom(ctx,16,false);
    ggml_build_forward_expand(g,out);
    // Lock the original singleton reduction only on larger prompts,
    // where ordinary tiled prompt kernels may have another FP32 order.
    if (n>=8) llmcpu_set_verify({32,n,15,0,nullptr,nullptr});
    std::memset(out->data,0xff,ggml_nbytes(out));
    reset();
    CHECK(ggml_graph_compute_with_ctx(ctx,g,nth)==GGML_STATUS_SUCCESS);
    llmcpu_set_verify({});
    CHECK(ggml_nbytes(out)==ref.size()*4);
    if (std::memcmp(out->data,ref.data(),ggml_nbytes(out))) {
        std::fprintf(stderr,"GGML output K=%d m=%d n=%d routed=%d threads=%d\n",
                     width,m,n,int(routed),nth);
        std::exit(1);
    }
    if (!path || n==1 || m%4) {
        Expected{}.verify(0,false);
    } else if (routed) {
        // GGML may select a NUMA-dependent row partition. Both experts
        // receive all positions and the narrow products must cover them.
        CHECK(scores==slots*n*m && packed>0);
        for (int i=2;i<=4;++i) CHECK(calls[3-path][i]==0);
    } else {
        Expected expected;
        const int slab=144*k>4096 ? 64 : 128;
        for (int ith=0;ith<nth;++ith) {
            const int end=m/4*(ith+1)/nth*4;
            for (int at=m/4*ith/nth*4;at<end;at+=slab)
                for (int t=0;t<n;t+=8)
                    expected.add(k,std::min(slab,end-at),std::min(8,n-t));
        }
        expected.verify(path,true);
    }
    ggml_free(ctx);
}

void graphs(int path) {
    declines(!path);
    if (path) CHECK(!llmcpu_avx512() && llmcpu_vnni()==(path==vnni));
    for (int n : {2,3,4,5,6,7,8,10}) graph(6,192,n,false,3,path);
    graph(10,132,3,false,1,path);
    graph(35,192,5,false,3,path);
    graph(38,196,7,false,1,path);
    graph(4,128,1,false,1,path);
    graph(6,67,2,false,1,path);
    for (int n : {2,5,10}) graph(4,192,n,true,3,path);
}
}

int main(int argc,char **argv) {
    CHECK(argc==3);
    const int path=std::atoi(argv[2]);
    CHECK(path>=0 && path<=2);
    ggml_cpu_init();
    if (!std::strcmp(argv[1],"direct")) {
        direct(path);
        std::puts("PASS 374 guarded Q4_K shapes, panel bytes, row tails and rounding");
    } else if (!std::strcmp(argv[1],"graphs")) {
        graphs(path);
        std::puts("PASS 16 dense and routed GGML graphs with linked stock Q4_K outputs");
    } else CHECK(false);
}
