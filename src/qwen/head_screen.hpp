#pragma once
#include "weights.hpp"

extern "C" void dot_vnni(float *,const int8_t *,const uint8_t *,const int32_t *,
                         const float *,size_t,float);

namespace qw {
extern "C" {
    void bf_mapped(float *,const uint16_t *,const uint32_t *,size_t,size_t);
    void bf_prompt_mapped(float *,const uint16_t *,const uint32_t *,size_t,size_t);
}

// Auxiliary INT8 scores for a direct greedy request. Only shadow mode
// also packs the entire classifier. Both use the original BF16 rows to
// evaluate every possible winner and tie.
struct HeadScreen {
    static constexpr int capacity=2048;
    Mapping data;
    const uint16_t *source=nullptr;
    vector<float> radius,length,scale,reference;
    vector<int32_t> bias;
    int rows=0,k=0;
    size_t screened=0,checked=0,kept=0,errors=0,fallbacks=0;

    struct Quantized {
        float scale=0,original=0,estimate=0,error=0;
        int32_t bias=0;
    };
    alignas(64) uint8_t input[capacity];
    Quantized activation;
    bool active=false;

    size_t plane_bytes() const {
        return size_t(rows)*(k+3*sizeof(float)+sizeof(int32_t));
    }

    // Only signed zero or 2^-48 <= |a| < 2^32. All exact products and
    // sums of the original BF16 inputs are multiples of 2^-110. Even the
    // largest sum of 2048 magnitudes is below 2^75.
    static bool valid(__m512i magnitude) {
        auto nonzero=_mm512_cmpneq_epi16_mask(magnitude,_mm512_setzero_si512());
        auto tiny=_mm512_cmplt_epi16_mask(magnitude,_mm512_set1_epi16((127-48)<<7));
        auto huge=_mm512_cmpge_epi16_mask(magnitude,_mm512_set1_epi16((127+32)<<7));
        return !(huge | (tiny&nonzero));
    }

    // Measure the actual residual against the rounded scale and clipped
    // integer codes. The activation and rows use the same symmetric fit.
    bool quantize(const void *row,uint8_t *bytes,Quantized &q,bool biased) const {
        const auto p=static_cast<const uint8_t *>(row);
        auto peak=_mm512_setzero_si512();
        for(int j=0;j<k;j+=32) {
            auto m=_mm512_and_si512(_mm512_loadu_si512(p+2*j),_mm512_set1_epi16(0x7fff));
            if(!valid(m)) return false;
            peak=_mm512_max_epi16(peak,m);
        }
        auto maximum=_mm512_max_epu32(_mm512_srli_epi32(peak,16),
                                      _mm512_and_si512(peak,_mm512_set1_epi32(65535)));
        q.scale=std::bit_cast<float>(uint32_t(_mm512_reduce_max_epu32(maximum))<<16)/127.f;
        const auto factor=_mm512_set1_ps(q.scale);
        const auto div=_mm512_set1_ps(q.scale>0?q.scale:1.f);
        auto e=_mm512_setzero_ps(),ww=e,qq=e;
        auto sum=_mm512_setzero_si512();
        for(int j=0;j<k;j+=16) {
            auto b=_mm256_loadu_si256((const __m256i *)(p+2*j));
            auto a=_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(b),16));
            auto code=_mm512_cvt_roundps_epi32(_mm512_div_ps(a,div),
                          _MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC);
            code=_mm512_max_epi32(_mm512_set1_epi32(-127),_mm512_min_epi32(_mm512_set1_epi32(127),code));
            auto u=_mm512_cvtepi32_ps(code);
            // The fused difference can be as small as 2^-78. Scale it
            // before squaring to avoid subnormals, including under FTZ.
            auto r=_mm512_mul_ps(_mm512_fnmadd_ps(u,factor,a),_mm512_set1_ps(0x1p24f));
            e=_mm512_fmadd_ps(r,r,e);
            ww=_mm512_fmadd_ps(a,a,ww);
            qq=_mm512_fmadd_ps(u,u,qq);
            sum=_mm512_add_epi32(sum,code);
            auto packed=_mm512_cvtepi32_epi8(code);
            if(biased) packed=_mm_xor_si128(packed,_mm_set1_epi8(-128));
            _mm_storeu_si128((__m128i *)(bytes+j),packed);
        }
        q.original=std::sqrt(_mm512_reduce_add_ps(ww));
        q.estimate=std::sqrt(_mm512_reduce_add_ps(qq))*q.scale;
        q.error=std::sqrt(_mm512_reduce_add_ps(e))*0x1p-24f;
        // dot_vnni consumes unsigned activations qx+128. Even with the
        // offset the absolute sum plus correction is below 100 million.
        q.bias=-128*_mm512_reduce_add_epi32(sum);
        return true;
    }

    bool pack16(int first) {
        alignas(64) uint16_t temp[16*capacity/2];
        for(int r=0;r<16;r++) {
            int i=first+r;
            Quantized row;
            if(!quantize(source+size_t(i)*k,reinterpret_cast<uint8_t *>(temp)+r*k,row,false))
                return false;
            scale[i]=row.scale;
            bias[i]=row.bias;
            // With u=2^-23 even directed rounding gives gamma_(k+16)
            // below 2^-11 for the original score. Each norm has at most
            // 128 FMAs per lane, four reductions and one square root.
            // Inflate both positive bound terms to cover norm roundoff.
            radius[i]=(row.error+0x1p-11f*row.original)*(1.f+0x1p-10f);
            length[i]=row.estimate*(1.f+0x1p-10f);
        }
        // dot_vnni reads 64 rows, four consecutive weights per lane.
        auto dst=data.p+size_t(first&~63)*k+(first&63)*4;
        for(int j=0;j<k;j+=64) {
            __m512i tile[16];
            transpose_pairs16(tile,temp+j/2,k/2);
            for(int t=0;t<16;t++) _mm512_store_si512(dst+j*64+t*256,tile[t]);
        }
        return true;
    }

    bool prepare(const uint16_t *w,int n,int width,bool shadow,bool huge) {
        if(!__builtin_cpu_supports("avx512vnni") || !w || data.p || width<=0 || width%64 ||
           width>capacity || n<=0 || n%64) return false;
        source=w; rows=n; k=width;
        data.alloc(size_t(rows)*k,huge);
        radius.resize(rows); length.resize(rows); bias.resize(rows); scale.resize(rows);
        if(shadow) reference.resize(rows);
        int ok=1;
        #pragma omp parallel for reduction(&:ok) schedule(static)
        for(int i=0;i<rows;i+=16) ok&=pack16(i);
        return ok;
    }

    // Match the two independent dot chains and +8, +4, +2, +1 lane
    // reductions in bf16.S. Only then add the two scalar results.
    static float reduce(__m512 a) {
        auto y=_mm256_add_ps(_mm512_castps512_ps256(a),_mm512_extractf32x8_ps(a,1));
        auto z=_mm_add_ps(_mm256_castps256_ps128(y),_mm256_extractf128_ps(y,1));
        z=_mm_add_ps(z,_mm_permute_ps(z,0x4e));
        return _mm_cvtss_f32(_mm_add_ss(z,_mm_permute_ps(z,0x55)));
    }
    float exact(int i,const uint32_t *x) const {
        const auto w=source+size_t(i)*k;
        auto a=_mm512_setzero_ps(),b=a;
        for(int j=0;j<k;j+=64) {
            a=_mm512_dpbf16_ps(a,(__m512bh)_mm512_loadu_si512(w+j),
                                (__m512bh)_mm512_loadu_si512(x+j/2));
            b=_mm512_dpbf16_ps(b,(__m512bh)_mm512_loadu_si512(w+j+32),
                                (__m512bh)_mm512_loadu_si512(x+j/2+16));
        }
        return reduce(a)+reduce(b);
    }

    // Discard only on a strict ordered comparison. Ties and unordered
    // lanes must go through the original dot product.
    static unsigned candidates(__m512d gap,__m512d limit) {
        return _mm512_cmp_pd_mask(gap,limit,_CMP_NGT_UQ);
    }

    // Full logits for warm-up, exceptional inputs and full-output callers.
    // Process one column at a time, even in the short final input group.
    // Using the assembly reductions also preserves the order of NaN payloads.
    void mapped(int batch,const uint32_t *x,float *out,bool prompt=false) const {
        const int step=prompt?prompt_lanes:lanes;
        auto kernel=prompt?bf_prompt_mapped:bf_mapped;
        #pragma omp for schedule(static)
        for(int t=0;t<rows/64;t++) {
            auto w=source+size_t(t)*64*k;
            for(int base=0;base<batch;base+=step) {
                int count=std::min(step,batch-base);
                auto a=x+size_t(base)*(k/2);
                for(int b=0;b<count;b++)
                    kernel(out+size_t(base+b)*rows+64*t,w,a+32*b,k/2,128*count);
            }
        }
    }

    // The whole OpenMP team enters together. Each worker sets its own
    // threshold from exact scores in the same static partition as head.run.
    void run(const Matrix &head,const uint32_t *x,float *out) {
        #pragma omp single
        active=quantize(x,input,activation,true) && activation.original>0;
        if(!active) {
            if(head.data.p) head.run(1,x,out);
            else mapped(1,x,out);
            #pragma omp single
            fallbacks++;
            return;
        }
        const bool shadow=!reference.empty();
        if(shadow) head.run(1,x,reference.data());
        // For the real vectors W and X represented by the codes and scales,
        // w.x - W.X = (w-W).x + W.(x-X). Apply Cauchy-Schwarz to both.
        // gamma_3 < 2^-19 covers int32 conversion and two scale products.
        const double nx=activation.original;
        const double rx=double(activation.error)+0x1p-19*activation.estimate;
        float best=-INFINITY;
        size_t total=0,live=0,bad=0;
        #pragma omp for schedule(static) nowait
        for(int tile=0;tile<rows/64;tile++) {
            int first=tile*64;
            alignas(64) float estimate[64];
            dot_vnni(estimate,reinterpret_cast<const int8_t *>(data.p)+size_t(first)*k,
                     input,bias.data()+first,scale.data()+first,k,activation.scale);
            for(int j=0;j<64;j+=8) {
                int i=first+j;
                auto lhs=_mm512_cvtps_pd(_mm256_loadu_ps(radius.data()+i));
                auto rhs=_mm512_cvtps_pd(_mm256_loadu_ps(length.data()+i));
                auto limit=_mm512_fmadd_pd(lhs,_mm512_set1_pd(nx),_mm512_mul_pd(rhs,_mm512_set1_pd(rx)));
                auto gap=_mm512_sub_pd(_mm512_set1_pd(best),_mm512_cvtps_pd(_mm256_load_ps(estimate+j)));
                unsigned mask=candidates(gap,limit);
                _mm256_storeu_ps(out+i,_mm256_set1_ps(-INFINITY));
                if(shadow) {
                    // Check the actual bound and the exact threshold used
                    // for this group before advancing the running maximum.
                    const float threshold=best;
                    alignas(64) double bounds[8];
                    _mm512_store_pd(bounds,limit);
                    for(int t=0;t<8;t++) {
                        int r=i+t;
                        float score=exact(r,x),ref=reference[r];
                        bool keep=mask&(1u<<t);
                        bad+=std::bit_cast<uint32_t>(score)!=std::bit_cast<uint32_t>(ref)
                             || !(std::abs(double(ref)-estimate[j+t])<=bounds[t])
                             || (!keep && !(ref<threshold));
                        if(keep) { out[r]=score; best=std::max(best,score); live++; }
                    }
                } else while(mask) {
                    int row=i+__builtin_ctz(mask);
                    mask&=mask-1;
                    out[row]=exact(row,x);
                    best=std::max(best,out[row]);
                    live++;
                }
            }
            total+=64;
        }
        #pragma omp critical(qw_head_stats)
        { screened+=total; checked+=(shadow?total:0); kept+=live; errors+=bad; }
        #pragma omp barrier
    }
};
} // namespace qw
