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

// Preserve the scalar online softmax, including each rescale and the
// reference's per-worker split. Separating scores, expf and value FMAs
// avoids spilling live query and value vectors on every exponential.
// Adjacent heads share every FP16 conversion.
template<int W,int H>
inline void online_attention(float *out,const float *query,const uint16_t *k,
                             const uint16_t *v,int pos,int self,float scale,int workers) {
    constexpr int block=64;
    const int padded=(pos/256+1)*256;
    const int step=padded>=512?(padded+workers-1)/workers:padded;
    float peak[H],total[H]{};
    std::fill_n(peak,H,-INFINITY);
    __m512 sum[H][W/16]{};
    for(int begin=0;begin<=pos;begin+=step) {
        const int end=std::min(begin+step,pos+1);
        float local[H],z[H]{};
        std::fill_n(local,H,-INFINITY);
        __m512 acc[H][W/16]{};
        for(int first=begin;first<end;first+=block) {
            const int n=std::min(block,end-first);
            alignas(64) float score[H][block],shrink[H][block];
            // An alternate leaf sees the main prefix but only its own
            // last entry. Never read rejected positions to pad a tile.
            for(int t=0;t<n;t++) {
                const auto key=k+(first+t==pos?self:first+t)*W;
                __m512 keys[W/16];
                for(int j=0;j<W/16;j++)
                    keys[j]=_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(key+16*j)));
                for(int h=0;h<H;h++) {
                    __m512 p[4]{};
                    for(int j=0;j<W/16;j++) {
                        auto q=_mm512_loadu_ps(query+h*W+16*j);
                        p[j%4]=_mm512_fmadd_ps(keys[j],q,p[j%4]);
                    }
                    auto dot=_mm512_add_ps(_mm512_add_ps(p[0],p[1]),_mm512_add_ps(p[2],p[3]));
                    score[h][t]=_mm512_reduce_add_ps(dot)*scale;
                }
            }
            // Replace scores in place with their original add weights.
            // A running maximum rarely changes deep in the context.
            uint64_t rescale=0;
            for(int h=0;h<H;h++) {
                float high=local[h],denom=z[h];
                for(int t=0;t<n;t++) {
                    const float s=score[h][t];
                    if(s>high) {
                        float ratio=std::exp(high-s);
                        rescale|=uint64_t(1)<<t;
                        high=s;
                        score[h][t]=1.f;
                        shrink[h][t]=ratio;
                        denom=std::fma(denom,ratio,1.f);
                    } else {
                        score[h][t]=std::exp(s-high);
                        shrink[h][t]=1.f;
                        denom+=score[h][t];
                    }
                }
                local[h]=high;
                z[h]=denom;
            }
            for(int t=0;t<n;t++) {
                const auto value=v+(first+t==pos?self:first+t)*W;
                if((rescale>>t)&1) {
                    for(int h=0;h<H;h++) for(auto &a:acc[h])
                        a=_mm512_mul_ps(a,_mm512_set1_ps(shrink[h][t]));
                }
                for(int j=0;j<W/16;j++) {
                    auto x=_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(value+16*j)));
                    for(int h=0;h<H;h++)
                        acc[h][j]=_mm512_fmadd_ps(x,_mm512_set1_ps(score[h][t]),acc[h][j]);
                }
            }
        }
        for(int h=0;h<H;h++) {
            float next=std::max(peak[h],local[h]),a=std::exp(peak[h]-next),b=std::exp(local[h]-next);
            for(int j=0;j<W/16;j++)
                sum[h][j]=_mm512_fmadd_ps(sum[h][j],_mm512_set1_ps(a),
                                          _mm512_mul_ps(acc[h][j],_mm512_set1_ps(b)));
            total[h]=total[h]*a+z[h]*b;
            peak[h]=next;
        }
    }
    for(int h=0;h<H;h++) for(int j=0;j<W/16;j++)
        _mm512_storeu_ps(out+h*W+16*j,_mm512_mul_ps(sum[h][j],_mm512_set1_ps(1.f/total[h])));
}

// Consecutive prompt rows consume the same complete 64-value tile.
// Keep at most sixteen accumulator registers live across those rows.
template<int W,int N>
inline void prompt_values(float *out,int stride,const uint16_t *v,
                          const float (*prob)[64],int visible) {
    __m512 acc[N][W/16];
    for(int i=0;i<N;i++) for(int j=0;j<W/16;j++)
        acc[i][j]=_mm512_loadu_ps(out+i*stride+16*j);
    for(int t=0;t<visible;t++) {
        __m512 p[N];
        for(int i=0;i<N;i++) p[i]=_mm512_set1_ps(prob[i][t]);
        for(int j=0;j<W/16;j++){
            auto val=_mm256_loadu_si256((const __m256i *)(v+t*W+16*j));
            auto value=_mm512_cvtph_ps(val);
            for(int i=0;i<N;i++)
                acc[i][j]=_mm512_fmadd_ps(value,p[i],acc[i][j]);
        }
    }
    for(int i=0;i<N;i++) for(int j=0;j<W/16;j++)
        _mm512_storeu_ps(out+i*stride+16*j,acc[i][j]);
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
            if(t+16<=count) {
                // Every key in this slice exists. Transpose sixteen rows
                // of packed FP16 pairs before widening them to FP32.
                for(int j=0;j<W;j+=32) {
                    __m512i words[16];
                    transpose_pairs16(words,k+(start+t)*W+j,W);
                    for(int a=0;a<16;a++) {
                        auto lo=_mm512_cvtepi32_epi16(words[a]);
                        auto hi=_mm512_cvtepi32_epi16(_mm512_srli_epi32(words[a],16));
                        _mm512_store_ps(kt[j+2*a]+t,_mm512_cvtph_ps(lo));
                        _mm512_store_ps(kt[j+2*a+1]+t,_mm512_cvtph_ps(hi));
                    }
                }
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
            alignas(64) float prob[4][block];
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
                double denom=0;
                for(int a=0;a<4;a++) {
                    auto z=exp_vector(_mm512_sub_ps(scores[bi][a],_mm512_set1_ps(peak[b])));
                    _mm512_store_ps(prob[bi]+a*16,z);
                    denom+=_mm512_reduce_add_ps(z);
                }
                total[b]+=denom;
            }
            // A partial tile can have a different causal limit for each
            // query. Keep the original single-row path in that case.
            constexpr int group=W==64?4:2;
            int bi=0;
            if(first+base+1-start>=block) {
                for(;bi+group<=active;bi+=group)
                    prompt_values<W,group>(out+(base+bi)*out_stride,out_stride,v+start*W,
                                           prob+bi,block);
            }
            for(;bi<active;bi++) {
                int visible=std::min(block,first+base+bi+1-start);
                prompt_values<W,1>(out+(base+bi)*out_stride,out_stride,v+start*W,prob+bi,visible);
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
