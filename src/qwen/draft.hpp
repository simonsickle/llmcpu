#pragma once
// The fast INT4 network only proposes candidates. Its weights, KV cache,
// scores and normalization state are independent of the BF16 verifier.
extern "C" {
void dot_q4(float *,const void *,const int8_t *,const int32_t *,size_t,float);
void dot_q4_pair(float *,const void *,const int8_t *,const int32_t *,size_t,const float *);
void draft_pack_bf16(void *,const uint16_t *,size_t,size_t);
void draft_prepare(const float *,int,int,int8_t *,int32_t *,float *);
}
namespace qw {
#ifdef QW_AVX2
extern "C" void dot_q4_avx2(float *,const void *,const int8_t *,const int32_t *,size_t,float);
extern "C" void dot_q4_avxvnni(float *,const void *,const int8_t *,const int32_t *,size_t,float);
inline bool has_avx_vnni() {
    static const bool use=__builtin_cpu_supports("avxvnni") && !std::getenv("LLM_DISABLE_AVXVNNI");
    return use;
}
#endif
constexpr int lanes=6; // 24 of 32 vector registers hold independent sums
constexpr int prompt_lanes=12;
constexpr int max_batch=48;
constexpr int max_draft_dim=11008;
struct DraftInput {
    alignas(64) int8_t input[max_batch*max_draft_dim];
    int32_t correction[max_batch*max_draft_dim/32];
    float scales[max_batch];
};
inline void project_draft(const uint8_t *data,int n,int rows,int k,const DraftInput &a,float *out,
                          const int *tiles=nullptr,int count=0) {
    const int groups=k/32;
    #pragma omp for schedule(static)
    for(int tile=0;tile<(tiles?count:rows/64);tile++){
        int t=64*(tiles?tiles[tile]:tile);
        const uint8_t *block=data+size_t(t/64)*groups*1152;
#ifdef QW_AVX2
        auto dot=has_avx_vnni()?dot_q4_avxvnni:dot_q4_avx2;
        for(int i=0;i<n;i++) dot(out+i*rows+t,block,a.input+i*k,a.correction+i*groups,groups,a.scales[i]);
#else
        alignas(64) float y[128];
        int i=0;
        for(;i+1<n;i+=2){
            dot_q4_pair(y,block,a.input+i*k,a.correction+i*groups,groups,a.scales+i);
            std::memcpy(out+i*rows+t,y,256);
            std::memcpy(out+(i+1)*rows+t,y+64,256);
        }
        if(i<n) dot_q4(out+i*rows+t,block,a.input+i*k,a.correction+i*groups,groups,a.scales[i]);
#endif
    }
}
} // namespace qw
