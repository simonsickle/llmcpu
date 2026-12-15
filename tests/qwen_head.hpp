#pragma once
#include "head_screen.hpp"
#include <cfenv>
#include <cstdio>
#include <cstdlib>
#include <random>

namespace qwen_head_test {
using namespace qw;

inline bool same(float a,float b) {
    return std::bit_cast<uint32_t>(a)==std::bit_cast<uint32_t>(b);
}

// Check the unsigned input offset against an independent signed-byte dot.
inline void check_bias(const HeadScreen &s) {
    for(int first=0;first<s.rows;first+=64) {
        auto w=reinterpret_cast<const int8_t *>(s.data.p)+size_t(first)*s.k;
        alignas(64) float out[64];
        dot_vnni(out,w,s.input,s.bias.data()+first,s.scale.data()+first,s.k,s.activation.scale);
        for(int r=0;r<64;r++) {
            int dot=0,bias=0;
            for(int j=0;j<s.k;j++) {
                int q=w[(j/4)*256+4*r+j%4];
                dot+=q*(int(s.input[j])-128);
                bias-=128*q;
            }
            require(bias==s.bias[first+r],"Bad VNNI weight sum");
            float expected=float(dot)*(s.activation.scale*s.scale[first+r]);
            require(same(out[r],expected),"Biased VNNI dot disagrees with signed bytes");
        }
    }
}

inline void check(int k,int kind) {
    // Four tiles over at most three workers exercise a carried maximum.
    constexpr int n=256;
    std::mt19937 rng(3015+k+kind);
    auto sample=[&](int exponent) {return uint16_t((rng()&0x807f)|(exponent<<7));};
    // Unaligned source and activation, plus sentinels on both output ends.
    vector<uint16_t> raw(size_t(n)*k+1);
    vector<uint32_t> input(k/2+1);
    auto w=raw.data()+1;
    auto x=input.data()+1;
    for(int i=0;i<n;i++) for(int j=0;j<k;j++) {
        uint16_t f=sample(117+rng()%7);
        // Identical scores from different quantizations.
        if(kind==1) f=(i&1)?0x3e87:((j&1)?0x3e86:0x3e88);
        // Cancellation and endpoint magnitudes.
        if(kind==2) f=sample((i+j)%2?79:158);
        // Saturate signed codes at both ends, with tied maxima and a near miss.
        if(kind==3) {
            f=i%64==7 || i==92 || i==175?0x3f80:0xbf80;
            if(i==8) f=j?0x3f80:0x3f7f;
        }
        if(kind==4) f=sample(79);
        if(kind==5) f=(j&1)?0x8000:0;
        w[i*k+j]=f;
    }
    for(int j=0;j<k;j++) {
        uint16_t f=sample(123+rng()%8);
        if(kind==1 || kind==3) f=0x3f80;
        if(kind==2) f=sample(j%2?158:79);
        if(kind==4) f=sample(79);
        x[j/2]|=uint32_t(f)<<(16*(j%2));
    }
    Matrix head,unpacked;
    head.pack(k,{{w,n}},true,false);
    HeadScreen s;
    require(s.prepare(w,n,k,true,false),"Valid screen rejected");
    constexpr float guard=10937.5f;
    vector<float> control(n+2,guard),actual(control);
    #pragma omp parallel
    {
        head.run(1,x,control.data()+1);
        s.mapped(1,x,actual.data()+1);
    }
    require(!std::memcmp(actual.data(),control.data(),actual.size()*sizeof(float)),
            "Mapped full classifier changed a warm-up score");
    float top=*std::max_element(control.begin()+1,control.end()-1);
    for(bool shadow:{true,false}) {
        if(!shadow) s.reference.clear();
        #pragma omp parallel
        s.run(shadow?head:unpacked,x,actual.data()+1);
        require(!s.errors && !s.fallbacks && s.checked==n && s.screened==size_t(shadow?1:2)*n,
                "Missing or failed shadow check");
        require(actual.front()==guard && actual.back()==guard,"Head exceeded output");
        for(int i=1;i<=n;i++) {
            if(actual[i]==-INFINITY) require(control[i]<top,"Lost winner or tie");
            else require(same(control[i],actual[i]),"Changed retained score");
        }
    }
    if(kind==1 || kind==5) require(s.kept==2*n,"Pruned a plateau");
    if(kind==3) {
        require(s.kept<2*n,"No strict losers discarded");
        // Every first group contains a winner at lane seven. A worker
        // on a subsequent tile can reject its first row immediately.
        bool carried=false;
        for(int t=0;t<n;t+=64) carried|=actual[1+t]==-INFINITY;
        require(carried,"No exact incumbent carried to another tile");
        check_bias(s);
    }
    if(kind==0 && k==896) {
        // Check both input layouts, partial groups and multiple distinct
        // NaN payloads through the same original reduction order.
        for(bool prompt:{false,true}) for(int batch:{7,13,25}) {
            vector<uint32_t> grouped(batch*k/2+1);
            for(auto &v:grouped) v=(rng()&0x80ff80ffu)|0x3f003f00u;
            auto a=grouped.data()+1;
            a[0]=0x7fd17fc1; a[8]=0xffe37fa2; a[16]=0x7fc7ffe5;
            vector<float> expected(batch*n+2,guard),got(expected);
            #pragma omp parallel
            {
                head.run(batch,a,expected.data()+1,nullptr,prompt);
                s.mapped(batch,a,got.data()+1,prompt);
            }
            require(!std::memcmp(expected.data(),got.data(),got.size()*sizeof(float)),
                    "Mapped classifier changed grouped scores or NaN payloads");
        }
    }
    if(kind!=0 || k!=64) return;

    // Unsupported weights cannot be screened. Exceptional activations
    // must reproduce the complete classifier, including NaN bit patterns.
    auto check_fallback=[&] {
        #pragma omp parallel
        head.run(1,x,control.data()+1);
        for(auto classifier:{&head,&unpacked}) {
            auto previous=s.fallbacks;
            std::fill(actual.begin(),actual.end(),guard);
            #pragma omp parallel
            s.run(*classifier,x,actual.data()+1);
            require(s.fallbacks==previous+1 && !std::memcmp(actual.data(),control.data(),actual.size()*sizeof(float)),
                    "Packed or mapped fallback changed a classifier score");
        }
    };
    for(uint16_t f:{1,0x8001,0x2700,0x4f80,0x7f80,0xff80,0x7fc0}) {
        const int pos=f==1?n*k-1:3;
        auto saved=w[pos];
        w[pos]=f;
        HeadScreen rejected;
        require(!rejected.prepare(w,n,k,true,false),"Unsupported weight accepted");
        w[pos]=saved;
        auto word=x[7];
        x[7]=(x[7]&0xffff0000u)|f;
        check_fallback();
        x[7]=word;
    }
    x[0]=0x7fd17fc1; x[8]=0xffe37fa2; x[16]=0x7fc7ffe5;
    check_fallback();
    std::fill_n(x,k/2,0x80000000u);
    check_fallback();

    // Resume the same mapped classifier after all exceptional inputs.
    auto previous=s.fallbacks,rows=s.screened;
    std::fill_n(x,k/2,0x3f803f80u);
    #pragma omp parallel
    {
        head.run(1,x,control.data()+1);
        s.run(unpacked,x,actual.data()+1);
    }
    const auto winner=std::max_element(control.begin()+1,control.end()-1)-control.begin();
    require(s.fallbacks==previous && s.screened==rows+n &&
            same(actual[winner],control[winner]) &&
            std::max_element(actual.begin()+1,actual.end()-1)-actual.begin()==winner,
            "Exceptional input leaked into the next greedy decision");
}

inline void run() {
    if(!__builtin_cpu_supports("avx512vnni")) {
        std::puts("Skipping greedy screening checks because AVX-512 VNNI is unavailable.");
        return;
    }
    auto gaps=_mm512_setr_pd(1,2,NAN,4,-INFINITY,0,3,0);
    auto bounds=_mm512_setr_pd(1,1,0,NAN,0,0,2,1);
    require(HeadScreen::candidates(gaps,bounds)==0xbd,"Dropped a tied or unordered candidate");

    const int before=omp_get_max_threads();
    omp_set_num_threads(3);
    std::fenv_t saved[3];
    #pragma omp parallel
    { if(std::fegetenv(&saved[omp_get_thread_num()])) std::abort(); }
    for(int mode:{FE_TONEAREST,FE_DOWNWARD,FE_UPWARD,FE_TOWARDZERO}) for(unsigned flush:{0u,0x8040u}) {
        #pragma omp parallel
        {
            if(std::fesetround(mode)) std::abort();
            _mm_setcsr((_mm_getcsr()&~0x8040u)|flush);
        }
        for(int k:{64,896,1536,2048}) for(int kind=0;kind<6;kind++) check(k,kind);
    }
    #pragma omp parallel
    { if(std::fesetenv(&saved[omp_get_thread_num()])) std::abort(); }
    omp_set_num_threads(before);
    std::puts("Greedy head bounds, scores, ties, VNNI correction and fallback passed in four rounding modes.");
}
} // namespace qwen_head_test
