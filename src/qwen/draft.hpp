#pragma once
// The INT4 network only proposes candidates. Its scores and weights are
// independent, even when it reads the BF16 verifier's committed KV prefix.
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
#else
// Sixteen rows, each with sixteen adjacent pairs of 16-bit elements.
// Transposing pairs keeps power-of-two strides from thrashing L1.
inline void transpose_pairs16(__m512i *a,const uint16_t *src,int width) {
    __m512i b[16];
    for(int i=0;i<16;i++) a[i]=_mm512_loadu_si512(src+i*width);
    for(int i=0;i<16;i+=2) {
        b[i]=_mm512_unpacklo_epi32(a[i],a[i+1]);
        b[i+1]=_mm512_unpackhi_epi32(a[i],a[i+1]);
    }
    for(int i=0;i<16;i+=4) {
        a[i]=_mm512_unpacklo_epi64(b[i],b[i+2]);
        a[i+1]=_mm512_unpackhi_epi64(b[i],b[i+2]);
        a[i+2]=_mm512_unpacklo_epi64(b[i+1],b[i+3]);
        a[i+3]=_mm512_unpackhi_epi64(b[i+1],b[i+3]);
    }
    for(int i=0;i<16;i+=8) for(int j=i;j<i+4;j++) {
        b[j]=_mm512_shuffle_i32x4(a[j],a[j+4],0x44);
        b[j+4]=_mm512_shuffle_i32x4(a[j],a[j+4],0xee);
    }
    for(int j=0;j<4;j++) {
        a[j]=_mm512_shuffle_i32x4(b[j],b[j+8],0x88);
        a[j+4]=_mm512_shuffle_i32x4(b[j],b[j+8],0xdd);
        a[j+8]=_mm512_shuffle_i32x4(b[j+4],b[j+12],0x88);
        a[j+12]=_mm512_shuffle_i32x4(b[j+4],b[j+12],0xdd);
    }
}
// Expand a 16 x 32 BF16 tile into 32 FP32 vectors, one row per lane.
inline void draft_transpose(__m512 *x,const uint16_t *src,int width) {
    __m512i a[16];
    transpose_pairs16(a,src,width);
    for(int j=0;j<16;j++) {
        x[2*j]=_mm512_castsi512_ps(_mm512_slli_epi32(a[j],16));
        x[2*j+1]=_mm512_castsi512_ps(_mm512_and_si512(a[j],_mm512_set1_epi32(-65536)));
    }
}
// The existing Q4 format has 64 rows, each with one FP16 scale per
// 32 weights. Fit 16 independent rows in parallel without changing the
// first-maximum tie rule or the order of the least-squares accumulation.
inline void pack_draft_512(uint8_t *dst,const uint16_t *w,int rows,int width) {
    const int groups=width/32;
    #pragma omp parallel for schedule(static)
    for(int t=0;t<rows;t+=64) {
        for(int g=0;g<groups;g++) {
            auto block=dst+(size_t(t/64)*groups+g)*1152;
            for(int r=0;r<64;r+=16) {
                __m512 x[32];
                auto src=w+size_t(t+r)*width+32*g;
                draft_transpose(x,src,width);
                auto peak=_mm512_setzero_ps(),mag=peak;
                for(auto v:x) {
                    auto a=_mm512_abs_ps(v);
                    peak=_mm512_mask_mov_ps(peak,_mm512_cmp_ps_mask(a,mag,_CMP_GT_OQ),v);
                    mag=_mm512_max_ps(mag,a);
                }
                const auto valid=_mm512_cmp_ps_mask(mag,_mm512_set1_ps(1e-30f),_CMP_GE_OQ);
                const auto one=_mm512_set1_ps(1.f);
                auto scale=_mm512_mask_mul_ps(one,valid,peak,_mm512_set1_ps(-.125f));
                const auto code=[](__m512 v,__m512 div) {
                    auto q=_mm512_roundscale_ps(_mm512_div_ps(v,div),
                                                _MM_FROUND_CUR_DIRECTION|_MM_FROUND_NO_EXC);
                    return _mm512_min_ps(_mm512_set1_ps(7.f),_mm512_max_ps(_mm512_set1_ps(-8.f),q));
                };
                auto cross=_mm512_setzero_ps(),squares=cross;
                for(auto v:x) {
                    auto q=code(v,scale);
                    cross=_mm512_fmadd_ps(q,v,cross);
                    squares=_mm512_fmadd_ps(q,q,squares);
                }
                scale=_mm512_mask_div_ps(one,valid,cross,squares);
                auto half=_mm512_cvtps_ph(_mm512_maskz_mov_ps(valid,scale),_MM_FROUND_CUR_DIRECTION);
                _mm256_storeu_si256((__m256i *)(block+2*r),half);
                // Refit with the FP32 scale, then interleave the two
                // groups of four nibbles consumed by each VNNI dot.
                for(int j=0;j<32;j+=8) {
                    auto pairs=_mm512_setzero_si512();
                    #pragma GCC unroll 8
                    for(int i=0;i<8;i++) {
                        auto q=_mm512_cvttps_epi32(code(x[j+i],scale));
                        auto u=_mm512_add_epi32(q,_mm512_set1_epi32(8));
                        pairs=_mm512_or_si512(pairs,_mm512_slli_epi32(u,8*(i%4)+4*(i/4)));
                    }
                    _mm512_storeu_si512(block+128+(j/8)*256+4*r,_mm512_maskz_mov_epi32(valid,pairs));
                }
            }
        }
    }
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
