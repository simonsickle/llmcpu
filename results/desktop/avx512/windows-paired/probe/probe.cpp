// Linux caller for the four leaf functions produced for the Windows x64 ABI.
// Build with -ffp-contract=off -fno-fast-math. No llama.cpp or Windows runtime.
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if !defined(__x86_64__) || !(defined(__GNUC__) || defined(__clang__))
#error Requires an x86-64 compiler with ms_abi
#endif
#define WIN64 __attribute__((ms_abi))
extern "C" {
void WIN64 llmcpu_kv512_scores(int,float *,const char *,const float *,size_t);
void WIN64 llmcpu_kv512_scores_hint(int,float *,const char *,const float *,size_t);
void WIN64 llmcpu_kv512_values(int,float *,const void *);
void WIN64 llmcpu_kv512_values_hint(int,float *,const void *);
}

struct Step {
    const char * value;
    float add[3], scale[3];
    uint32_t changed;
};
static_assert(sizeof(Step)==40 && offsetof(Step,value)==0 && offsetof(Step,add)==8 &&
              offsetof(Step,scale)==20 && offsetof(Step,changed)==32);

static uint32_t state=0x91b64d37;
static uint32_t draw() {
    state^=state<<13;
    state^=state>>17;
    state^=state<<5;
    return state;
}

// Exact finite binary16 expansion independent of the kernel's SIMD conversion.
static float half(const char * p) {
    uint16_t bits;
    std::memcpy(&bits,p,2);
    int e=(bits>>10)&31;
    float x=std::ldexp(float((bits&1023)+(e ? 1024 : 0)),e ? e-25 : -24);
    return bits&0x8000 ? -x : x;
}

static float dot(const char * row,const float * q) {
    float a[32]={};
    for(int j=0;j<128;++j) a[j%32]=std::fma(half(row+2*j),q[j],a[j%32]);
    float b[8],c[4];
    for(int j=0;j<8;++j) b[j]=(a[j]+a[8+j])+(a[16+j]+a[24+j]);
    for(int j=0;j<4;++j) c[j]=b[j]+b[j+4];
    return (c[0]+c[2])+(c[1]+c[3]);
}

static void compare(const float * a,const float * b,int count,const char * label,int n,int layout,int pattern,int hint) {
    for(int j=0;j<count;++j) if(std::memcmp(a+j,b+j,sizeof(float))) {
        std::fprintf(stderr,"%s n=%d layout=%d pattern=%d hint=%d at %d: got %a expected %a\n",
                     label,n,layout,pattern,hint,j,double(a[j]),double(b[j]));
        std::exit(1);
    }
}

int main() {
    __builtin_cpu_init();
    if(!__builtin_cpu_supports("avx512f") || !__builtin_cpu_supports("avx512bw") ||
       !__builtin_cpu_supports("avx512dq") || !__builtin_cpu_supports("avx512vl") ||
       !__builtin_cpu_supports("fma") || !__builtin_cpu_supports("f16c")) {
        std::fprintf(stderr,"AVX-512 F/BW/DQ/VL, FMA and F16C required\n");
        return 77;
    }
    constexpr size_t stride[]={256,2048,2048,2082};
    constexpr uint16_t edges[]={0,0x8000,1,0x83ff,0x0400,0x7bff,0xfbff,0x3c00,0xbc00};
    alignas(64) std::array<char,48*2082+128> data{};
    alignas(64) std::array<float,256+32> query{}, initial{}, expected{}, actual{};
    alignas(64) std::array<float,96+32> dots{},scores{};
    std::array<Step,48> steps{};
    int cases=0,checked=0;
    for(int layout=0;layout<4;++layout) for(int n=1;n<=48;++n) for(int pattern=0;pattern<3;++pattern) {
        const int off=layout<2 ? 16 : 5;
        char * rows=data.data()+(layout<2 ? 0 : 6);
        const size_t pitch=stride[layout];
        for(float & x:query) x=(int(draw()%65537)-32768)*0.00009717f;
        for(float & x:initial) x=(int(draw()%32769)-16384)*0.0001733f;
        dots.fill(-1250.25f);
        expected=initial;
        for(int i=0;i<n;++i) {
            char * row=rows+i*pitch;
            for(int k=0;k<128;++k) {
                const uint32_t r=draw();
                const uint16_t x=(k%23==0) ? edges[(k+i+n)%9] :
                    uint16_t((r&0x8000)|((r>>16)%0x7c00));
                std::memcpy(row+2*k,&x,2);
            }
            auto & s=steps[i];
            s.value=row;
            s.changed=pattern==1 || (pattern==2 && i%3==0);
            for(int h=0;h<2;++h) {
                const int start=off+128*h;
                dots[off+2*i+h]=dot(row,query.data()+start);
                const bool rescale=s.changed && (pattern==1 || h==(i&1));
                s.scale[h]=rescale ? (i ? float(draw()%1000)/1001.f : 0.f) : 1.f;
                s.add[h]=rescale ? 1.f : float(draw()%1000)/1001.f;
                for(int k=0;k<128;++k) {
                    float & sum=expected[start+k];
                    if(s.changed) sum*=s.scale[h];
                    sum=std::fma(half(row+2*k),s.add[h],sum);
                }
            }
        }
        for(int hint=0;hint<=1;++hint) {
            scores.fill(-1250.25f);
            actual=initial;
            if(hint) {
                llmcpu_kv512_scores_hint(n,scores.data()+off,rows,query.data()+off,pitch);
                llmcpu_kv512_values_hint(n,actual.data()+off,steps.data());
            } else {
                llmcpu_kv512_scores(n,scores.data()+off,rows,query.data()+off,pitch);
                llmcpu_kv512_values(n,actual.data()+off,steps.data());
            }
            compare(scores.data(),dots.data(),int(scores.size()),"scores",n,layout,pattern,hint);
            compare(actual.data(),expected.data(),int(actual.size()),"values",n,layout,pattern,hint);
            ++cases;
            checked+=2*n+256;
        }
    }
    std::printf("PASS Windows x64 ABI: %d cases, %d FP32 results plus surrounding guards\n",cases,checked);
}
