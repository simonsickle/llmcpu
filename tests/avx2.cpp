#include "engine.hpp"
#include <random>
using namespace qw;

static float fp(uint16_t u) { return std::bit_cast<float>(uint32_t(u)<<16); }
static uint16_t bf(float v) {
    auto n=std::bit_cast<uint32_t>(v);
    return (n+32767+((n>>16)&1))>>16;
}
static float scalar(const uint16_t *w,const uint16_t *x,int k,bool prompt) {
    float sums[2][16]{};
    for(int j=0;j<k;j+=2){
        float &v=sums[prompt?0:j/32%2][j/2%16];
        v=std::fma(fp(w[j+1]),fp(x[j+1]),v);
        v=std::fma(fp(w[j]),fp(x[j]),v);
    }
    for(auto &s:sums) for(int stride=8;stride;stride/=2)
        for(int j=0;j<stride;j++) s[j]+=s[j+stride];
    return prompt?sums[0][0]:sums[0][0]+sums[1][0];
}
#ifdef TEST_EVEX
extern "C" void dot_q4_vl(float *,const void *,const int8_t *,const int32_t *,size_t,float);
static float hardware(const uint16_t *w,const uint16_t *x,int k,bool prompt) {
    auto a=_mm512_setzero_ps(),b=a;
    for(int j=0;j<k;j+=32){
        auto u=(__m512bh)_mm512_loadu_si512(w+j);
        auto v=(__m512bh)_mm512_loadu_si512(x+j);
        if(prompt || !(j&32)) a=_mm512_dpbf16_ps(a,u,v);
        else b=_mm512_dpbf16_ps(b,u,v);
    }
    return prompt?_mm512_reduce_add_ps(a):_mm512_reduce_add_ps(a)+_mm512_reduce_add_ps(b);
}
#endif

static void check(int k,int kind){
    constexpr int rows=128,batch=3;
    std::mt19937 rnd(100+k+kind);
    vector<uint16_t> weights(k*rows),input(k*batch);
    vector<float> x(k*batch);
    vector<uint32_t> expanded(k*batch);
    for(auto &w:weights) {
        unsigned hi=55+rnd()%8;
        if(kind==1 && rnd()%231==0) hi=44;
        if(kind==2) hi=45+rnd()%18;
        w=((hi+(rnd()%2)*128)<<8)|(rnd()%256);
    }
    for(size_t i=0;i<x.size();i++){
        uint32_t v=0x3e000000u|(rnd()&0x81ffffffu);
        if(i%7==0) v=(v&0xffff0000u)|0x8000; // conversion ties
        x[i]=std::bit_cast<float>(v);
        input[i]=bf(x[i]);
    }
    interleave(x.data(),k,batch,expanded.data(),lanes);
    for(bool prompt:{false,true}){
        vector<float> want(rows*batch);
        for(int i=0;i<rows*batch;i++){
            auto w=weights.data()+(i%rows)*k;
            auto a=input.data()+(i/rows)*k;
            want[i]=scalar(w,a,k,prompt);
#ifdef TEST_EVEX
            if(want[i]!=hardware(w,a,k,prompt)) {
                std::fprintf(stderr,"Native BF16 mismatch K=%d row=%d %.9g %.9g\n",
                             k,i,want[i],hardware(w,a,k,prompt));
                std::exit(1);
            }
#endif
        }
        for(bool compressed:{false,true}){
            Matrix m;
            m.pack(k,{{weights.data(),rows}},compressed,false);
            vector<float> y(rows*batch+2,125.f);
            #pragma omp parallel
            m.run(batch,expanded.data(),y.data()+1,nullptr,prompt);
            require(y.front()==125.f && y.back()==125.f,"Output overwrite");
            for(int i=0;i<rows*batch;i++) if(y[i+1]!=want[i]){
                std::fprintf(stderr,"AVX2 mismatch K=%d row=%d compact=%d prompt=%d %.9g %.9g\n",
                             k,i,compressed,prompt,want[i],y[i+1]);
                std::exit(1);
            }
        }
    }
    const int groups=k/32;
    Mapping packed;
    packed.alloc(size_t(groups)*1152,false); // native dot_q4 requires 64-byte alignment
    draft_pack_bf16(packed.p,weights.data(),64,k);
    DraftInput a;
    draft_prepare(x.data(),k,1,a.input,a.correction,a.scales);
    float want[64],y[64];
    for(int i=0;i<64;i++){
        float total=0;
        for(int g=0;g<groups;g++){
            auto data=packed.p+g*1152;
            uint16_t bits;
            std::memcpy(&bits,data+i*2,2);
            int sum=0;
            for(int t=0;t<32;t++){
                int code=data[128+(t/8)*256+i*4+t%4];
                int weight=((code>>((t&4)?4:0))&15)-8;
                sum+=weight*a.input[g*32+t];
            }
            total=std::fma(float(sum),_cvtsh_ss(bits),total);
        }
        want[i]=total*a.scales[0];
    }
    auto test=[&](auto kernel) {
        kernel(y,packed.p,a.input,a.correction,groups,a.scales[0]);
        require(!std::memcmp(want,y,sizeof y),"Q4 proposal mismatch");
    };
    test(dot_q4_avx2);
    if(has_avx_vnni()) test(dot_q4_avxvnni);
#ifdef TEST_EVEX
    test(dot_q4_vl);
    test(dot_q4);
#endif
}
int main() {
    omp_set_dynamic(0);
    omp_set_num_threads(3);
    for(int k:{64,896,1536,2048,3584,11008,18944})
        for(int kind=0;kind<3;kind++) check(k,kind);
    std::printf("AVX2 BF16, packing, reduction, tails, Q4 verified. AVX-VNNI %s.\n",
                has_avx_vnni()?"tested":"not exposed");
}
