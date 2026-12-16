// Included beside ggml's original single-chunk routine, with the same FP
// compiler options. Leave the thread partition and partial reducer intact.
#include <immintrin.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "kv512_external.h"
extern "C" {
bool llmcpu_use_f32();
bool llmcpu_avx512();
void llmcpu_kv_scores2(int, float *, const void *, const float *, int, size_t);
void llmcpu_kv_scores3(int, float *, const void *, const float *, int, size_t);
void llmcpu_kv_indexed2(int, float *, const void *, const float *, int, size_t);
void llmcpu_kv_indexed3(int, float *, const void *, const float *, int, size_t);
void llmcpu_kv_values2(int, float *, const void *, int);
void llmcpu_kv_values3(int, float *, const void *, int);
}

namespace {
using kv_step=llmcpu_kv_step;

#include "kv512.inc"

template<int H, bool wide=false, bool hints=false>
bool kv_heads(ggml_tensor * dst, int64_t begin, int64_t end, float * partials, int64_t stride, int ith, int nth) {
    const auto * q=dst->src[0], * k=dst->src[1], * v=dst->src[2], * mask=dst->src[3];
    const auto * sinks=dst->src[4], * bias=dst->src[6], * indices=dst->src[7];
    const int width=int(k->ne[0]), heads=int(q->ne[2]), repeat=heads/int(k->ne[2]);
    const auto * rows=dst->src[5] ? static_cast<const int32_t *>(dst->src[5]->data) : nullptr;
    const auto * mp=mask ? static_cast<const ggml_fp16_t *>(mask->data) : nullptr;
    const auto * bins=indices ? static_cast<const int32_t *>(indices->data) : nullptr;
    float scale, softcap;
    std::memcpy(&scale,dst->op_params,sizeof(float));
    std::memcpy(&softcap,reinterpret_cast<const float *>(dst->op_params)+2,sizeof(float));
    if (softcap!=0) scale/=softcap;
    constexpr int block = 48;
    alignas(64) float queries[H*256], sums[H*256], scores[block*H];
    kv_step steps[block];
    const char * selected[block];
    for (int first=H*ith; first<heads; first+=H*nth) {
        const auto * keys=static_cast<const char *>(k->data)+(first/repeat)*k->nb[2];
        const auto * values=static_cast<const char *>(v->data)+(first/repeat)*v->nb[2];
        const float * biases[H]{};
        float maximum[H], total[H]{};
        std::memset(sums,0,H*width*sizeof(float));
        for (int h=0; h<H; ++h) {
            maximum[h]=-INFINITY;
            const auto * x=static_cast<const char *>(q->data)+(first+h)*q->nb[2];
            std::memcpy(queries+h*width,x,width*sizeof(float));
            if (bias) biases[h]=reinterpret_cast<const float *>(
                    static_cast<const char *>(bias->data)+(first+h)*bias->nb[1]);
        }
        for (int64_t start=begin; start<end;) {
            // Masked rows may not even have initialized KV storage. Split
            // around every hole, including left padding and local windows.
            if (mp && mp[start]==0xfc00) {
                if (bias) {
                    const int bin=bins[start];
                    if (bin<0 || bin>=bias->ne[0]) return false;
                    for (int h=0; h<H; ++h)
                        if (!std::isfinite(biases[h][bin])) return false;
                }
                ++start;
                continue;
            }
            if (rows && rows[start]<0) {
                ++start;
                continue;
            }
            int n=1;
            while (n<block && start+n<end && (!mp || mp[start+n]!=0xfc00) &&
                    (!rows || rows[start+n]>=0)) ++n;
            if (rows) {
                for (int j=0; j<n; ++j) {
                    if (rows[start+j]>=k->ne[1]) return false;
                    selected[j]=keys+rows[start+j]*k->nb[1];
                }
                (H==2 ? llmcpu_kv_indexed2 : llmcpu_kv_indexed3)(n,scores,selected,queries,width,0);
            } else if (wide) {
                kv512::scores<hints>(n,scores,keys+start*k->nb[1],queries,k->nb[1]);
            } else {
                (H==2 ? llmcpu_kv_scores2 : llmcpu_kv_scores3)(
                        n,scores,keys+start*k->nb[1],queries,width,k->nb[1]);
            }
            for (int j=0; j<n; ++j) {
                const int64_t i=start+j;
                const float mask_value=mp ? GGML_CPU_FP16_TO_FP32(mp[i]) : 0.f;
                const int bin=bias ? bins[i] : 0;
                if (bias && (bin<0 || bin>=bias->ne[0])) return false;
                auto & step=steps[j];
                step.value=values+(rows ? rows[i] : i)*v->nb[1];
                step.changed=0;
                for (int h=0; h<H; ++h) {
                    float mv=mask_value;
                    if (bias) mv+=biases[h][bin];
                    float s=scores[j*H+h]*scale;
                    if (softcap!=0) s=softcap*tanhf(s);
                    s+=mv;
                    if (!std::isfinite(s)) return false;
                    float ms=1, vs=1;
                    if (s>maximum[h]) {
                        ms=expf(maximum[h]-s);
                        maximum[h]=s;
                        step.changed=1;
                    } else {
                        vs=expf(s-maximum[h]);
                    }
                    step.scale[h]=ms;
                    step.add[h]=vs;
                    total[h]=total[h]*ms+vs;
                }
            }
            if (wide) kv512::values<hints>(n,sums,steps);
            else (H==2 ? llmcpu_kv_values2 : llmcpu_kv_values3)(n,sums,steps,width);
            start+=n;
        }
        for (int h=0; h<H; ++h) {
            if (sinks && begin==0) {
                const float s=static_cast<const float *>(sinks->data)[first+h];
                float ms=1, vs=1;
                if (s>maximum[h]) {
                    ms=expf(maximum[h]-s);
                    maximum[h]=s;
                    ggml_vec_scale_f32(width,sums+h*width,ms);
                } else {
                    vs=expf(s-maximum[h]);
                }
                total[h]=total[h]*ms+vs;
            }
            if (partials) {
                float * p=partials+(first+h)*stride;
                p[0]=maximum[h];
                p[1]=total[h];
                std::memcpy(p+2,sums+h*width,width*sizeof(float));
            } else {
                ggml_vec_scale_f32(width,sums+h*width,total[h]==0 ? 0.f : 1.f/total[h]);
                std::memcpy(static_cast<char *>(dst->data)+(first+h)*dst->nb[1],
                            sums+h*width,width*sizeof(float));
            }
        }
    }
    return true;
}

int kv_group_width(const ggml_tensor * dst, int nth) {
    const auto heads=dst->src[0]->ne[2], groups=dst->src[1]->ne[2];
    if (heads<=0 || groups<=0 || heads%groups) return 1;
    const auto repeat=heads/groups;
    if (repeat%3==0 && (heads/3>=nth || repeat%2)) return 3;
    return repeat%2==0 ? 2 : 1;
}

bool kv_grouped(ggml_tensor * dst, int64_t begin, int64_t end, float * partials, int64_t stride,
                int ith, int nth, int group, bool wide, bool hints) {
    const auto * q=dst->src[0], * k=dst->src[1], * v=dst->src[2], * mask=dst->src[3];
    const auto * sinks=dst->src[4], * bias=dst->src[6], * indices=dst->src[7];
    float max_bias;
    std::memcpy(&max_bias,reinterpret_cast<const float *>(dst->op_params)+1,sizeof(float));
    if (ggml_get_type_traits_cpu(GGML_TYPE_F16)->vec_dot_type!=GGML_TYPE_F32 ||
            q->type!=GGML_TYPE_F32 || k->type!=GGML_TYPE_F16 || v->type!=GGML_TYPE_F16 ||
            (dst->src[5] && (dst->src[5]->type!=GGML_TYPE_I32 || dst->src[5]->nb[0]!=4 ||
                dst->src[5]->ne[0]<end)) ||
            q->ne[1]!=1 || q->ne[3]!=1 || k->ne[3]!=1 || v->ne[3]!=1 || max_bias!=0 ||
            q->ne[0]!=k->ne[0] || k->ne[0]!=v->ne[0] || (k->ne[0]!=128 && k->ne[0]!=256) ||
            k->ne[1]!=v->ne[1] || k->ne[2]!=v->ne[2] || k->ne[2]<=0 || q->ne[2]<=0 ||
            q->ne[2]>INT32_MAX || q->ne[2]%k->ne[2] || q->nb[0]!=4 || k->nb[0]!=2 || v->nb[0]!=2 ||
            begin<0 || end<=begin || (!dst->src[5] && end>k->ne[1]) ||
            (partials ? stride<k->ne[0]+2 : dst->nb[1]!=k->ne[0]*sizeof(float)) ||
            (mask && (mask->type!=GGML_TYPE_F16 || mask->nb[0]!=2 || mask->ne[2]!=1 || mask->ne[0]<end)) ||
            (sinks && (sinks->type!=GGML_TYPE_F32 || sinks->nb[0]!=4 || sinks->ne[0]<q->ne[2])) ||
            (!!bias!=!!indices) || (bias && (bias->type!=GGML_TYPE_F32 || bias->nb[0]!=4 ||
                bias->ne[1]<q->ne[2] || indices->type!=GGML_TYPE_I32 || indices->nb[0]!=4 ||
                indices->ne[0]<end)) || !llmcpu_use_f32()) return false;
    if (wide && hints) return kv_heads<2,true,true>(dst,begin,end,partials,stride,ith,nth);
    if (wide) return kv_heads<2,true>(dst,begin,end,partials,stride,ith,nth);
    if (group==3) return kv_heads<3>(dst,begin,end,partials,stride,ith,nth);
    if (group==2) return kv_heads<2>(dst,begin,end,partials,stride,ith,nth);
    return false;
}
} // namespace

// A query may lie in a padded QSA slice or a multi-token verification
// graph. Point a single-group view at its own mask, relative bias, sinks,
// and selected cells. Every output still occupies its original slot.
struct llmcpu_kv_group {
    ggml_tensor query, key, value, mask, sink, cells, bias, bins, out;

    explicit llmcpu_kv_group(const ggml_tensor * dst) {
        if (!dst) return;
        out=*dst;
        ggml_tensor * view[]={&query,&key,&value,&mask,&sink,&cells,&bias,&bins};
        for (int i=0; i<8; ++i) if (dst->src[i]) {
            *view[i]=*dst->src[i];
            out.src[i]=view[i];
        }
    }
    void select(ggml_tensor * dst, int seq, int token, int first, int group, int64_t length) {
        const auto * q=dst->src[0];
        const auto offset=[&](int i,size_t n) {return static_cast<char *>(dst->src[i]->data)+n;};
        const int64_t head=first/(q->ne[2]/dst->src[1]->ne[2]);
        query.ne[1]=query.ne[3]=out.ne[2]=out.ne[3]=1;
        query.ne[2]=out.ne[1]=group;
        query.data=offset(0,seq*q->nb[3]+token*q->nb[1]+first*q->nb[2]);
        key.ne[2]=value.ne[2]=1;
        key.data=offset(1,head*key.nb[2]);
        value.data=offset(2,head*value.nb[2]);
        if (!dst->src[5]) key.ne[1]=value.ne[1]=length;
        if (dst->src[3]) {
            mask.data=offset(3,token*mask.nb[1]+(seq%dst->src[3]->ne[3])*mask.nb[3]);
            mask.ne[0]=length;
            mask.ne[1]=mask.ne[3]=1;
        }
        if (dst->src[4]) {
            sink.data=offset(4,first*sink.nb[0]);
            sink.ne[0]=group;
        }
        if (dst->src[5]) {
            cells.data=offset(5,seq*cells.nb[1]);
            cells.ne[1]=1;
        }
        if (dst->src[6]) {
            const int64_t position=seq*q->ne[1]+token;
            bias.data=offset(6,position*bias.nb[2]+first*bias.nb[1]);
            bins.data=offset(7,position*bins.nb[1]);
            bias.ne[1]=group;
            bias.ne[2]=bins.ne[1]=1;
        }
        out.data=static_cast<char *>(dst->data)+seq*dst->nb[3]+token*dst->nb[2]+first*dst->nb[1];
    }
};

static int llmcpu_kv_view_size(const ggml_tensor * dst) {
    const auto * q=dst->src[0], * k=dst->src[1], * v=dst->src[2], * mask=dst->src[3];
    float max_bias;
    std::memcpy(&max_bias,reinterpret_cast<const float *>(dst->op_params)+1,sizeof(float));
    if (max_bias!=0 || k->type!=GGML_TYPE_F16 || v->type!=k->type || k->ne[3]!=1 || v->ne[3]!=1 ||
            k->ne[2]!=v->ne[2] || k->ne[1]!=v->ne[1] || (k->ne[0]!=128 && k->ne[0]!=256) ||
            k->ne[0]!=v->ne[0] || dst->nb[1]!=sizeof(float)*v->ne[0] ||
            (mask && (mask->ne[2]!=1 || mask->ne[1]<q->ne[1] || mask->ne[3]<=0)) ||
            (!!dst->src[6]!=!!dst->src[7]) || !llmcpu_use_f32()) return 1;
    return kv_group_width(dst,1);
}

static bool llmcpu_grouped_kv_requested() {
    static const bool active=[] {
        const char * flag=std::getenv("LLMCPU_GROUPED_KV");
        return flag && !std::strcmp(flag,"1");
    }();
    return active;
}

#include "cache_attention.inc"

// Also called directly by the native parity check. On an unsupported
// input, rewrite every partial for this worker with the original code.
extern "C" bool llmcpu_kv_chunk(const ggml_compute_params * params, ggml_tensor * dst, int64_t begin,
                                int64_t end, float * partials, int64_t stride, bool grouped) {
    // A split worker owns a key range for all heads. Otherwise it owns
    // whole groups, including any scalar fallback for those same rows.
    const int ith=partials ? 0 : params->ith, nth=partials ? 1 : params->nth;
    const int group=kv_group_width(dst,nth);
    const bool wide=!grouped && partials && group==2 && kv512::eligible(params,dst);
    const bool hints=wide && kv512::prefetch(dst);
    if ((wide || grouped) && kv_grouped(dst,begin,end,partials,stride,ith,nth,group,wide,hints)) {
        if (wide) {
            static const bool trace=[] {
                if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr,"llmcpu paired KV AVX-512\n");
                return true;
            }();
            (void)trace;
            if (hints) {
                static const bool logged=[] {
                    if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr,"llmcpu paired KV prefetch AVX-512\n");
                    return true;
                }();
                (void)logged;
            }
            if (dst->src[1]->ne[1]<=2048) {
                static const bool logged=[] {
                    if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr,"llmcpu paired KV medium AVX-512\n");
                    return true;
                }();
                (void)logged;
            }
            if (dst->src[0]->ne[2]==32) {
                static const bool logged=[] {
                    if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr,"llmcpu paired KV four queries AVX-512\n");
                    return true;
                }();
                (void)logged;
            }
            if (dst->src[1]->ne[1]>4096) {
                static const bool logged=[] {
                    if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr,"llmcpu paired KV long AVX-512\n");
                    return true;
                }();
                (void)logged;
            }
            return true;
        }
        static const bool logged=[] {
            if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr,"llmcpu grouped KV F16C\n");
            return true;
        }();
        (void) logged;
        return true;
    }
    for (int h=group*ith; h<dst->src[0]->ne[2]; h+=group*nth)
        ggml_compute_forward_flash_attn_ext_f16_one_chunk(params,dst,h,h+group,begin,end,partials,stride);
    return false;
}
