// Qwen3 4B single-token split KV, in an isolated experimental translation unit.
// Keep this record separate from the 40-byte ABI shared by the pair/triple code.
namespace quad {
constexpr int width = 128, heads = 32, groups = 8, repeat = 4, block = 48;
struct Step4 {
    const char * value;
    float add[4], scale[4];
    bool changed;
};
static_assert(sizeof(Step4) == 48 && offsetof(Step4, scale) == 24);
#if defined(__clang__) && __clang_major__ >= 19
#define QUAD_TARGET __attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,fma,f16c,evex512")))
#else
#define QUAD_TARGET __attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,fma,f16c")))
#endif

QUAD_TARGET inline __m512 widen(const char * p) {
    return _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(p)));
}

QUAD_TARGET inline __m256 halves(__m512 x) {
    return _mm256_add_ps(_mm512_castps512_ps256(x), _mm512_extractf32x8_ps(x,1));
}

// The reference accumulates four 8-lane streams, then reduces them as
// ((s0 + s1) + (s2 + s3)). Keep the last 8 -> 4 -> 2 -> 1 tree in order.
QUAD_TARGET inline __m128 quarters(__m512 a, __m512 b) {
    const auto x = _mm256_add_ps(halves(a), halves(b));
    return _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x,1));
}
QUAD_TARGET inline __m128 pairs(__m128 a, __m128 b) {
    return _mm_add_ps(_mm_movelh_ps(a,b), _mm_movehl_ps(b,a));
}

QUAD_TARGET __attribute__((noinline))
void scores(int n, float * __restrict out, const char * __restrict k,
            const float * __restrict q, size_t stride) {
    for (int i=0; i<n; ++i) {
        const char * row = k + size_t(i)*stride;
        __m512 a0 = _mm512_setzero_ps(), b0 = a0, a1 = a0, b1 = a0;
        __m512 a2 = a0, b2 = a0, a3 = a0, b3 = a0;
        #pragma GCC unroll 4
        for (int x=0; x<width; x+=32) {
            // Every key element is converted exactly once for its four heads.
            const __m512 u = widen(row+x*2), v = widen(row+x*2+32);
            a0 = _mm512_fmadd_ps(u,_mm512_loadu_ps(q+x),a0);
            b0 = _mm512_fmadd_ps(v,_mm512_loadu_ps(q+x+16),b0);
            a1 = _mm512_fmadd_ps(u,_mm512_loadu_ps(q+width+x),a1);
            b1 = _mm512_fmadd_ps(v,_mm512_loadu_ps(q+width+x+16),b1);
            a2 = _mm512_fmadd_ps(u,_mm512_loadu_ps(q+2*width+x),a2);
            b2 = _mm512_fmadd_ps(v,_mm512_loadu_ps(q+2*width+x+16),b2);
            a3 = _mm512_fmadd_ps(u,_mm512_loadu_ps(q+3*width+x),a3);
            b3 = _mm512_fmadd_ps(v,_mm512_loadu_ps(q+3*width+x+16),b3);
        }
        const auto lo = pairs(quarters(a0,b0), quarters(a1,b1));
        const auto hi = pairs(quarters(a2,b2), quarters(a3,b3));
        _mm_storeu_ps(out+4*i,_mm_hadd_ps(lo,hi));
    }
}

QUAD_TARGET __attribute__((noinline))
void values(int n, float * __restrict sums, const Step4 * __restrict steps) {
    // Split the channels, never the time axis. Sixteen live accumulators leave
    // room for coefficients and converted values. Each 64-channel half reads
    // disjoint bytes of the rows. The 48 compact step records are revisited.
    #pragma GCC unroll 1
    for (int x=0; x<width; x+=64) {
        __m512 a[4], b[4], c[4], d[4];
        #pragma GCC unroll 4
        for (int r=0; r<4; ++r) {
            a[r]=_mm512_loadu_ps(sums+x+16*r);
            b[r]=_mm512_loadu_ps(sums+width+x+16*r);
            c[r]=_mm512_loadu_ps(sums+2*width+x+16*r);
            d[r]=_mm512_loadu_ps(sums+3*width+x+16*r);
        }
        for (int i=0; i<n; ++i) {
            const Step4 & step=steps[i];
            if (step.changed) {
                const auto p=_mm512_set1_ps(step.scale[0]), q=_mm512_set1_ps(step.scale[1]);
                const auto u=_mm512_set1_ps(step.scale[2]), v=_mm512_set1_ps(step.scale[3]);
                #pragma GCC unroll 4
                for (int r=0; r<4; ++r) {
                    // A new maximum rescales the accumulated value, with
                    // a separately rounded multiply before the next FMA.
                    a[r]=_mm512_mul_ps(a[r],p);
                    b[r]=_mm512_mul_ps(b[r],q);
                    c[r]=_mm512_mul_ps(c[r],u);
                    d[r]=_mm512_mul_ps(d[r],v);
                }
            }
            const auto p=_mm512_set1_ps(step.add[0]), q=_mm512_set1_ps(step.add[1]);
            const auto u=_mm512_set1_ps(step.add[2]), v=_mm512_set1_ps(step.add[3]);
            #pragma GCC unroll 4
            for (int r=0; r<4; ++r) {
                const auto row=widen(step.value+2*x+32*r);
                a[r]=_mm512_fmadd_ps(row,p,a[r]);
                b[r]=_mm512_fmadd_ps(row,q,b[r]);
                c[r]=_mm512_fmadd_ps(row,u,c[r]);
                d[r]=_mm512_fmadd_ps(row,v,d[r]);
            }
        }
        #pragma GCC unroll 4
        for (int r=0; r<4; ++r) {
            _mm512_storeu_ps(sums+x+16*r,a[r]);
            _mm512_storeu_ps(sums+width+x+16*r,b[r]);
            _mm512_storeu_ps(sums+2*width+x+16*r,c[r]);
            _mm512_storeu_ps(sums+3*width+x+16*r,d[r]);
        }
    }
}
#undef QUAD_TARGET

bool eligible(const ggml_compute_params * p, const ggml_tensor * dst) {
    if (!p || p->nth!=3 || p->ith<0 || p->ith>=3 || p->use_ref || !dst ||
        dst->type!=GGML_TYPE_F32 || dst->ne[0]!=width || dst->ne[1]!=heads ||
        dst->ne[2]!=1 || dst->ne[3]!=1 || dst->nb[0]!=4 || dst->nb[1]!=width*4 ||
        dst->src[4] || dst->src[5] || dst->src[6] || dst->src[7] ||
        ggml_get_type_traits_cpu(GGML_TYPE_F16)->vec_dot_type!=GGML_TYPE_F32 ||
        !llmcpu_use_f32() || !llmcpu_avx512()) return false;
    const auto * q=dst->src[0], * k=dst->src[1], * v=dst->src[2], * m=dst->src[3];
    if (!q || !k || !v || !m || !q->data || !k->data || !v->data || !m->data ||
        q->type!=GGML_TYPE_F32 || q->ne[0]!=width || q->ne[1]!=1 || q->ne[2]!=heads ||
        q->ne[3]!=1 || q->nb[0]!=4 || k->type!=GGML_TYPE_F16 || v->type!=GGML_TYPE_F16 ||
        k->ne[0]!=width || v->ne[0]!=width || k->ne[1]<=2048 || k->ne[1]>4096 ||
        v->ne[1]!=k->ne[1] || k->ne[2]!=groups || v->ne[2]!=groups ||
        k->ne[3]!=1 || v->ne[3]!=1 || k->nb[0]!=2 || v->nb[0]!=2 ||
        m->type!=GGML_TYPE_F16 || m->ne[0]<k->ne[1] || m->ne[1]<1 ||
        m->ne[2]!=1 || m->ne[3]!=1 || m->nb[0]!=2) return false;
    float op[3];
    std::memcpy(op,dst->op_params,sizeof(op));
    return std::isfinite(op[0]) && op[1]==0.f && op[2]==0.f &&
           static_cast<const ggml_fp16_t *>(m->data)[2048]==0;
}

// Emit every per-head [maximum, sum, 128 unnormalized values] using the same
// ascending key order and mask walk as grouped_attention.inc. Rejection means
// that the caller has to overwrite the entire worker's partials.
template<bool Count>
bool chunk(const ggml_tensor * dst, int64_t begin, int64_t end, float * partials,
           int64_t stride, uint64_t (&rows)[2]) {
    const auto * q=dst->src[0], * k=dst->src[1], * v=dst->src[2], * mask=dst->src[3];
    if (!partials || stride<2+width || begin<0 || begin>=end || end>k->ne[1]) return false;
    const auto * mp=static_cast<const ggml_fp16_t *>(mask->data);
    float scale;
    std::memcpy(&scale,dst->op_params,sizeof(scale));
    alignas(64) float queries[repeat*width], sums[repeat*width], dots[block*repeat];
    alignas(64) Step4 steps[block];
    for (int group=0; group<groups; ++group) {
        const char * keys=static_cast<const char *>(k->data)+group*k->nb[2];
        const char * values_base=static_cast<const char *>(v->data)+group*v->nb[2];
        float maximum[repeat], total[repeat]{};
        std::memset(sums,0,sizeof(sums));
        for (int h=0; h<repeat; ++h) {
            maximum[h]=-INFINITY;
            const auto * row=static_cast<const char *>(q->data)+(group*repeat+h)*q->nb[2];
            std::memcpy(queries+h*width,row,width*sizeof(float));
        }
        for (int64_t start=begin; start<end;) {
            if (mp[start]==0xfc00) { ++start; continue; }
            int n=1;
            while (n<block && start+n<end && mp[start+n]!=0xfc00) ++n;
            scores(n,dots,keys+start*k->nb[1],queries,k->nb[1]);
            if constexpr (Count) rows[0]+=n;
            for (int j=0; j<n; ++j) {
                Step4 & step=steps[j];
                step.value=values_base+(start+j)*v->nb[1];
                step.changed=false;
                // Only the ordinary +0 / -infinity causal mask is in scope.
                // Finite biases would require their own contraction checks.
                if (mp[start+j]!=0) return false;
                for (int h=0; h<repeat; ++h) {
                    float s=dots[j*repeat+h]*scale;
                    s+=0.0f;
                    if (!std::isfinite(s)) return false;
                    float ms=1.f, vs=1.f;
                    if (s>maximum[h]) {
                        ms=expf(maximum[h]-s);
                        maximum[h]=s;
                        step.changed=true;
                    } else {
                        vs=expf(s-maximum[h]);
                    }
                    step.scale[h]=ms;
                    step.add[h]=vs;
                    total[h]=total[h]*ms+vs;
                }
            }
            values(n,sums,steps);
            if constexpr (Count) rows[1]+=n;
            start+=n;
        }
        for (int h=0; h<repeat; ++h) {
            float * out=partials+(group*repeat+h)*stride;
            out[0]=maximum[h];
            out[1]=total[h];
            std::memcpy(out+2,sums+h*width,width*sizeof(float));
        }
    }
    return true;
}
} // namespace quad
