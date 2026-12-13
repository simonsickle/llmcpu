#pragma once
// Preserve the AVX-512 arithmetic used for single-token CPU inference
// in llama.cpp v1.1.1. The vector exponential below adapts the polynomial
// and evaluation order in ggml/src/ggml-cpu/vec.h (MIT, LICENSE.ggml).
namespace qw {
inline __m512 exp_vector(__m512 x) {
    const auto broadcast=[](float v){return _mm512_set1_ps(v);};
    const auto offset=broadcast(0x1.8p23f);
    const auto n=_mm512_sub_ps(_mm512_fmadd_ps(x,broadcast(0x1.715476p+0f),offset),offset);
    auto r=_mm512_fnmadd_ps(n,broadcast(0x1.62e4p-1f),x);
    r=_mm512_fnmadd_ps(n,broadcast(0x1.7f7d1cp-20f),r);
    const auto rr=_mm512_mul_ps(r,r);
    auto a=_mm512_fmadd_ps(broadcast(0x1.0e4020p-7f),r,broadcast(0x1.573e2ep-5f));
    auto b=_mm512_fmadd_ps(broadcast(0x1.555e66p-3f),r,broadcast(0x1.fffdb6p-2f));
    auto c=_mm512_fmadd_ps(broadcast(0x1.ffffecp-1f),r,broadcast(1.f));
    auto poly=_mm512_fmadd_ps(_mm512_fmadd_ps(a,rr,b),rr,c);
    auto result=_mm512_scalef_ps(poly,n);
    result=_mm512_mask_mov_ps(result,_mm512_cmplt_ps_mask(n,broadcast(-192.f)),broadcast(0));
    return _mm512_mask_mov_ps(result,_mm512_cmplt_ps_mask(broadcast(192.f),n),broadcast(INFINITY));
}
inline void swiglu(int n,float *y,const float *x,const float *up) {
    for(int j=0;j<n;j+=16){
        auto v=_mm512_loadu_ps(x+j);
        auto z=exp_vector(_mm512_sub_ps(_mm512_setzero_ps(),v));
        auto silu=_mm512_div_ps(v,_mm512_add_ps(_mm512_set1_ps(1),z));
        _mm512_storeu_ps(y+j,_mm512_mul_ps(silu,_mm512_loadu_ps(up+j)));
    }
}

template<int W>
inline void online_attention(float *out,const float *query,const uint16_t *k,
                             const uint16_t *v,int pos,int self,float scale,bool split) {
    __m512 q[W/16];
    for(int j=0;j<W/16;j++) q[j]=_mm512_loadu_ps(query+j*16);
    // The reference partitions padded KV columns into one chunk per worker
    // starting at 512 columns. Masked columns cannot affect the sum.
    int padded=(pos/256+1)*256;
    int step=split && padded>=512?(padded+omp_get_num_threads()-1)/omp_get_num_threads():padded;
    float peak=-INFINITY,total=0;
    __m512 sum[W/16];
    for(auto &s:sum) s=_mm512_setzero_ps();
    for(int begin=0;begin<=pos;begin+=step) {
        float local=-INFINITY,z=0;
        __m512 acc[W/16];
        for(auto &s:acc) s=_mm512_setzero_ps();
        for(int t=begin;t<std::min(begin+step,pos+1);t++) {
            int idx=(t==pos?self:t)*W;
            // Current ggml widens FP16 keys and keeps queries in FP32.
            __m512 p[4];
            for(auto &u:p) u=_mm512_setzero_ps();
            for(int j=0;j<W/16;j++) {
                auto key=_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(k+idx+16*j)));
                p[j%4]=_mm512_fmadd_ps(key,q[j],p[j%4]);
            }
            auto dot=_mm512_add_ps(_mm512_add_ps(p[0],p[1]),_mm512_add_ps(p[2],p[3]));
            float score=_mm512_reduce_add_ps(dot)*scale;
            float shrink=1,add=1;
            if(score>local){
                shrink=std::exp(local-score);
                local=score;
                for(auto &s:acc) s=_mm512_mul_ps(s,_mm512_set1_ps(shrink));
            } else add=std::exp(score-local);
            for(int j=0;j<W/16;j++){
                auto a=_mm256_loadu_si256((const __m256i *)(v+idx+16*j));
                acc[j]=_mm512_fmadd_ps(_mm512_cvtph_ps(a),_mm512_set1_ps(add),acc[j]);
            }
            z=std::fma(z,shrink,add);
        }
        float next=std::max(peak,local),a=std::exp(peak-next),b=std::exp(local-next);
        for(int j=0;j<W/16;j++)
            sum[j]=_mm512_fmadd_ps(sum[j],_mm512_set1_ps(a),_mm512_mul_ps(acc[j],_mm512_set1_ps(b)));
        total=total*a+z*b;
        peak=next;
    }
    for(int j=0;j<W/16;j++)
        _mm512_storeu_ps(out+16*j,_mm512_mul_ps(sum[j],_mm512_set1_ps(1.f/total)));
}

// For a native prompt group of at least 64 positions, the comparison CPU
// backend uses 64-key tiles, a sequential FMA for every query/key dot, and
// one softmax rescale per tile. Reuse a transposed FP16 key tile across all
// the queries assigned to this worker. The causal mask excludes future K/V.
template<int W>
inline void prompt_attention(float *out,int out_stride,const float *query,int query_stride,
                             const uint16_t *k,const uint16_t *v,int first,int n,float scale) {
    constexpr int block=64;
    float peak[max_batch],total[max_batch]{};
    for(int b=0;b<n;b++) {
        peak[b]=-INFINITY;
        std::fill_n(out+b*out_stride,W,0.f);
    }
    const __m512i rows=_mm512_mullo_epi32(_mm512_setr_epi32(
        0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15),_mm512_set1_epi32(W/2));
    for(int start=0;start<first+n;start+=block) {
        int count=std::min(block,first+n-start);
        alignas(64) float kt[W][block];
        for(int t=0;t<block;t+=16) {
            if(t>=count) {
                for(int j=0;j<W;j++) _mm512_store_ps(kt[j]+t,_mm512_setzero_ps());
                continue;
            }
            __mmask16 valid=(1u<<std::min(16,count-t))-1;
            for(int j=0;j<W;j+=2) {
                auto word=_mm512_mask_i32gather_epi32(_mm512_setzero_si512(),valid,
                    rows,k+(start+t)*W+j,4);
                _mm512_store_ps(kt[j]+t,_mm512_cvtph_ps(_mm512_cvtepi32_epi16(word)));
                _mm512_store_ps(kt[j+1]+t,_mm512_cvtph_ps(_mm512_cvtepi32_epi16(_mm512_srli_epi32(word,16))));
            }
        }
        for(int base=std::max(0,start-first);base<n;base+=4) {
            int active=std::min(n-base,4);
            __m512 scores[4][4];
            for(auto &row:scores) for(auto &x:row) x=_mm512_setzero_ps();
            for(int j=0;j<W;j++) {
                __m512 key[4];
                for(int a=0;a<4;a++) key[a]=_mm512_load_ps(kt[j]+a*16);
                for(int b=0;b<4;b++){
                    // Extra rows on a partial tile are discarded.
                    auto q=_mm512_set1_ps(query[(base+(b<active?b:0))*query_stride+j]);
                    for(int a=0;a<4;a++)
                        scores[b][a]=_mm512_fmadd_ps(key[a],q,scores[b][a]);
                }
            }
            for(int bi=0;bi<active;bi++) {
                int b=base+bi,visible=std::min(block,first+b+1-start);
                float *y=out+b*out_stride;
                __m512 maximum=_mm512_set1_ps(-INFINITY);
                for(int a=0;a<4;a++) {
                    __mmask16 valid=(1u<<std::clamp(visible-16*a,0,16))-1;
                    scores[bi][a]=_mm512_mask_mul_ps(_mm512_set1_ps(-INFINITY),valid,
                                                       scores[bi][a],_mm512_set1_ps(scale));
                    maximum=_mm512_max_ps(maximum,scores[bi][a]);
                }
                float m=_mm512_reduce_max_ps(maximum);
                if(m>peak[b]) {
                    float shrink=std::exp(peak[b]-m);
                    for(int j=0;j<W;j+=16)
                        _mm512_storeu_ps(y+j,_mm512_mul_ps(_mm512_loadu_ps(y+j),_mm512_set1_ps(shrink)));
                    total[b]*=shrink;
                    peak[b]=m;
                }
                alignas(64) float prob[block];
                double denom=0;
                for(int a=0;a<4;a++) {
                    auto z=exp_vector(_mm512_sub_ps(scores[bi][a],_mm512_set1_ps(peak[b])));
                    _mm512_store_ps(prob+a*16,z);
                    denom+=_mm512_reduce_add_ps(z);
                }
                total[b]+=denom;
                __m512 acc[W/16];
                for(int j=0;j<W/16;j++) acc[j]=_mm512_loadu_ps(y+16*j);
                for(int t=0;t<visible;t++) {
                    auto p=_mm512_set1_ps(prob[t]);
                    for(int j=0;j<W/16;j++){
                        auto val=_mm256_loadu_si256((const __m256i *)(v+(start+t)*W+16*j));
                        acc[j]=_mm512_fmadd_ps(_mm512_cvtph_ps(val),p,acc[j]);
                    }
                }
                for(int j=0;j<W/16;j++) _mm512_storeu_ps(y+16*j,acc[j]);
            }
        }
    }
    for(int b=0;b<n;b++) {
        float *y=out+b*out_stride;
        auto factor=_mm512_set1_ps(1.f/total[b]);
        for(int j=0;j<W;j+=16)
            _mm512_storeu_ps(y+j,_mm512_mul_ps(_mm512_loadu_ps(y+j),factor));
    }
}
} // namespace qw
