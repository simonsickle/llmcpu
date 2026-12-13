#pragma once
// AVX2 counterpart to compat.hpp. The two YMM halves use the reduction
// order of the native 16-lane FP32 reference. The exponential is adapted
// from ggml's vector polynomial (MIT, LICENSE.ggml).
namespace qw {
inline float hsum8(__m256 x) {
    auto y=_mm_add_ps(_mm256_castps256_ps128(x),_mm256_extractf128_ps(x,1));
    y=_mm_add_ps(y,_mm_permute_ps(y,0x4e));
    return _mm_cvtss_f32(_mm_add_ss(y,_mm_permute_ps(y,0x55)));
}
inline __m256 exp8(__m256 x) {
    auto c=[](float f){return _mm256_set1_ps(f);};
    auto shift=c(0x1.8p23f);
    auto n=_mm256_sub_ps(_mm256_fmadd_ps(x,c(0x1.715476p+0f),shift),shift);
    auto r=_mm256_fnmadd_ps(n,c(0x1.62e4p-1f),x);
    r=_mm256_fnmadd_ps(n,c(0x1.7f7d1cp-20f),r);
    auto rr=_mm256_mul_ps(r,r);
    auto a=_mm256_fmadd_ps(c(0x1.0e4020p-7f),r,c(0x1.573e2ep-5f));
    auto b=_mm256_fmadd_ps(c(0x1.555e66p-3f),r,c(0x1.fffdb6p-2f));
    auto d=_mm256_fmadd_ps(c(0x1.ffffecp-1f),r,c(1));
    auto poly=_mm256_fmadd_ps(_mm256_fmadd_ps(a,rr,b),rr,d);
    auto powers=_mm256_add_epi32(_mm256_cvttps_epi32(n),_mm256_set1_epi32(127));
    auto res=_mm256_mul_ps(poly,_mm256_castsi256_ps(_mm256_slli_epi32(powers,23)));
    int exceptional=_mm256_movemask_ps(_mm256_or_ps(_mm256_cmp_ps(n,c(127),_CMP_GT_OQ),
                                                     _mm256_cmp_ps(n,c(-126),_CMP_LT_OQ)));
    if(exceptional){
        alignas(32) float e[8],p[8],tmp[8];
        _mm256_store_ps(tmp,res); _mm256_store_ps(p,poly); _mm256_store_ps(e,n);
        while(exceptional){
            int i=__builtin_ctz(exceptional); exceptional&=exceptional-1;
            tmp[i]=e[i]<-192?0:e[i]>192?INFINITY:std::scalbn(p[i],int(e[i]));
        }
        res=_mm256_load_ps(tmp);
    }
    return res;
}
inline void swiglu(int n,float *y,const float *x,const float *up) {
    for(int j=0;j<n;j+=8){
        auto v=_mm256_loadu_ps(x+j);
        auto z=exp8(_mm256_sub_ps(_mm256_setzero_ps(),v));
        auto silu=_mm256_div_ps(v,_mm256_add_ps(_mm256_set1_ps(1),z));
        _mm256_storeu_ps(y+j,_mm256_mul_ps(silu,_mm256_loadu_ps(up+j)));
    }
}
inline __m256 half8(const uint16_t *x) {
    return _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)x));
}
template<int W>
inline void online_attention(float *out,const float *query,const uint16_t *k,
                             const uint16_t *v,int pos,int self,float scale,bool split) {
    int padded=(pos/256+1)*256;
    int step=split && padded>=512?(padded+omp_get_num_threads()-1)/omp_get_num_threads():padded;
    float peak=-INFINITY,total=0;
    __m256 sum[W/8];
    for(auto &s:sum) s=_mm256_setzero_ps();
    for(int begin=0;begin<=pos;begin+=step){
        float local=-INFINITY,z=0;
        __m256 acc[W/8];
        for(auto &s:acc) s=_mm256_setzero_ps();
        for(int t=begin;t<std::min(begin+step,pos+1);t++) {
            int idx=(t==pos?self:t)*W;
            __m256 p[8];
            for(auto &u:p) u=_mm256_setzero_ps();
            for(int j=0;j<W/8;j++)
                p[j%8]=_mm256_fmadd_ps(half8(k+idx+8*j),_mm256_loadu_ps(query+j*8),p[j%8]);
            for(int j=0;j<2;j++){
                p[j]=_mm256_add_ps(_mm256_add_ps(p[j],p[j+2]),_mm256_add_ps(p[j+4],p[j+6]));
            }
            float score=hsum8(_mm256_add_ps(p[0],p[1]))*scale;
            float shrink=1,add=1;
            if(score>local){
                shrink=std::exp(local-score);
                local=score;
                for(auto &s:acc) s=_mm256_mul_ps(s,_mm256_set1_ps(shrink));
            } else add=std::exp(score-local);
            for(int j=0;j<W/8;j++)
                acc[j]=_mm256_fmadd_ps(half8(v+idx+8*j),_mm256_set1_ps(add),acc[j]);
            z=std::fma(z,shrink,add);
        }
        float next=std::max(peak,local),a=std::exp(peak-next),b=std::exp(local-next);
        for(int j=0;j<W/8;j++)
            sum[j]=_mm256_fmadd_ps(sum[j],_mm256_set1_ps(a),_mm256_mul_ps(acc[j],_mm256_set1_ps(b)));
        total=total*a+z*b;
        peak=next;
    }
    for(int j=0;j<W/8;j++)
        _mm256_storeu_ps(out+8*j,_mm256_mul_ps(sum[j],_mm256_set1_ps(1.f/total)));
}

template<int W>
inline void prompt_attention(float *out,int out_stride,const float *query,int query_stride,
                             const uint16_t *k,const uint16_t *v,int first,int n,float scale) {
    float peak[max_batch],total[max_batch]{};
    for(int b=0;b<n;b++){
        peak[b]=-INFINITY;
        std::fill_n(out+b*out_stride,W,0.f);
    }
    for(int start=0;start<first+n;start+=64) {
        alignas(32) float kt[W][64];
        const int count=std::min(64,first+n-start);
        for(int j=0;j<W;j++){
            for(int t=0;t<count;t++) kt[j][t]=_cvtsh_ss(k[(start+t)*W+j]);
            std::fill(kt[j]+count,kt[j]+64,0.f);
        }
        for(int b=std::max(0,start-first);b<n;b++) {
            int visible=std::min(64,first+b+1-start);
            float *y=out+b*out_stride;
            __m256 scores[8];
            for(auto &x:scores) x=_mm256_setzero_ps();
            for(int j=0;j<W;j++) {
                auto q=_mm256_set1_ps(query[b*query_stride+j]);
                for(int a=0;a<8;a++)
                    scores[a]=_mm256_fmadd_ps(_mm256_load_ps(kt[j]+8*a),q,scores[a]);
            }
            alignas(32) float prob[64];
            for(int a=0;a<8;a++)
                _mm256_store_ps(prob+8*a,_mm256_mul_ps(scores[a],_mm256_set1_ps(scale)));
            std::fill(prob+visible,prob+64,-INFINITY);
            float m=*std::max_element(prob,prob+visible);
            if(m>peak[b]) {
                float shrink=std::exp(peak[b]-m);
                for(int j=0;j<W;j++) y[j]*=shrink;
                total[b]*=shrink;
                peak[b]=m;
            }
            double denom=0;
            for(int t=0;t<64;t+=16){
                auto a=exp8(_mm256_sub_ps(_mm256_load_ps(prob+t),_mm256_set1_ps(peak[b])));
                auto d=exp8(_mm256_sub_ps(_mm256_load_ps(prob+t+8),_mm256_set1_ps(peak[b])));
                denom+=hsum8(_mm256_add_ps(a,d));
                _mm256_store_ps(prob+t,a); _mm256_store_ps(prob+t+8,d);
            }
            total[b]+=denom;
            for(int t=0;t<visible;t++) {
                auto p=_mm256_set1_ps(prob[t]);
                for(int j=0;j<W;j+=8){
                    auto prev=_mm256_loadu_ps(y+j);
                    _mm256_storeu_ps(y+j,_mm256_fmadd_ps(half8(v+(start+t)*W+j),p,prev));
                }
            }
        }
    }
    for(int b=0;b<n;b++) {
        float *y=out+b*out_stride;
        float inv=1.f/total[b];
        for(int j=0;j<W;j++) y[j]*=inv;
    }
}
} // namespace qw
