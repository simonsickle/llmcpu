#include "rms.hpp"
#include "ggml-cpu-impl.h"
#include "vec.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <type_traits>

extern "C" {
double llmcpu_rms_sum(int, const float *);
void llmcpu_rms_scale(int, float *, const float *, const float *, uint32_t);
bool llmcpu_use_f32();
}
static_assert(std::is_same<ggml_float,double>::value &&
              std::numeric_limits<double>::is_iec559 && std::numeric_limits<float>::is_iec559);

// The original has one FP32 rounding per square, an FP64 accumulation
// and division, then one FP32 rounding of the mean. Both sums contain
// the same nonnegative, exactly widened terms. With u=2^-53, either
// computed mean has relative error bounded by gamma=(n+1)u/(1-(n+1)u)
// against the real mean of those terms. Relative to our computed mean
// the two results differ by at most 2*gamma/(1-gamma). Use > 8(n+1)u
// to cover the rounding of the endpoints too. An interval crossing a
// binary32 rounding boundary is recomputed in the original order.
bool llmcpu_rms_mean(const float * x, int width, float & mean) {
    if (width<32 || width>65536 || width%32) return false;
    const double m=llmcpu_rms_sum(width/32,x)/width;
    if (!(m>=std::numeric_limits<float>::min() && m<=std::numeric_limits<float>::max()))
        return false;
    const double pad=m*((width+4)*0x1p-50);
    const float low=float(m-pad), high=float(m+pad);
    if (low!=high) return false;
    mean=low;
    return true;
}

namespace {
template<typename T> auto row(T * t, int64_t i, int64_t j, int64_t k)
    -> typename std::conditional<std::is_const<T>::value,const float *,float *>::type {
    return reinterpret_cast<float *>(static_cast<char *>(t->data)+i*t->nb[1]+j*t->nb[2]+k*t->nb[3]);
}
} // namespace

void llmcpu_rms_vector(int width, float * y, const float * x, const float * w,
                       float eps, bool parallel_sum) {
    float mean;
    if (!parallel_sum || !llmcpu_rms_mean(x,width,mean)) {
        ggml_float sum=0.0;
        for (int c=0; c<width; ++c) sum+=ggml_float(x[c]*x[c]);
        mean=float(sum/width);
    }
    const float scale=1.f/std::sqrt(mean+eps);
    uint32_t bits;
    std::memcpy(&bits,&scale,sizeof(scale));
    llmcpu_rms_scale(width/32,y,x,w,bits);
}

bool llmcpu_rms_rows(const ggml_compute_params * params, const ggml_tensor * src,
                     const ggml_tensor * weight, ggml_tensor * dst, float eps, bool parallel_sum) {
    const int64_t width=src->ne[0];
    if (params->use_ref || src->type!=GGML_TYPE_F32 || dst->type!=GGML_TYPE_F32 ||
        width<32 || width>65536 || width%32 || !ggml_are_same_shape(src,dst) ||
        src->nb[0]!=sizeof(float) || dst->nb[0]!=sizeof(float) ||
        (weight && (weight->type!=GGML_TYPE_F32 || weight->nb[0]!=sizeof(float) ||
                    weight->ne[0]!=width || !ggml_can_repeat(weight,src)))) return false;
    // In a [channels,1,tokens] tensor a loop over dimension 1 alone
    // leaves every row on one core. Distribute the other axes as well.
    const int64_t rows=ggml_nrows(src);
    // The submitting worker keeps the first row, including at decode.
    const int64_t first=(rows*params->ith+params->nth-1)/params->nth;
    const int64_t end=(rows*(params->ith+1)+params->nth-1)/params->nth;
    for (int64_t index=first; index<end; ++index) {
        const auto i=index%src->ne[1], batch=index/src->ne[1];
        const auto j=batch%src->ne[2], k=batch/src->ne[2];
        const auto * x=row(src,i,j,k);
        auto * y=row(dst,i,j,k);
        const float * w=weight ? row(weight,i%weight->ne[1],j%weight->ne[2],k%weight->ne[3]) : nullptr;
        llmcpu_rms_vector(int(width),y,x,w,eps,parallel_sum);
    }
    return true;
}

bool llmcpu_rms(const ggml_compute_params * params, const ggml_tensor * src,
                const ggml_tensor * weight, ggml_tensor * dst, float eps) {
    static const int mode=[] {
        const auto * s=std::getenv("LLMCPU_RMS");
        return s && llmcpu_use_f32() ? std::atoi(s) : 0;
    }();
    if ((mode!=1 && mode!=2) || !llmcpu_rms_rows(params,src,weight,dst,eps,mode==2)) return false;
    static const bool traced=[] {
        if (std::getenv("LLMCPU_TRACE"))
            std::fprintf(stderr,"llmcpu RMS norm AVX2 mode %d\n",mode);
        return true;
    }();
    (void)traced;
    return true;
}
