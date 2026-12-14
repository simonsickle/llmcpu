// QSA represents eight consecutive tokens as a group with a single
// list of selected cells and a separate mask for each token. Reuse one
// 32 KiB strip of K and V across queries before advancing in time.
// Included after the general FP16 attention routines in the private build.
extern "C" uint64_t llmcpu_qsa_visible(int, uint32_t *, const void *, size_t);

namespace {
static bool qsa_geometry(const ggml_tensor * dst) {
    const auto * q=dst->src[0], * k=dst->src[1], * v=dst->src[2];
    const auto * m=dst->src[3], * cells=dst->src[5];
    float bias,cap;
    std::memcpy(&bias,dst->op_params+1,4);
    std::memcpy(&cap,dst->op_params+2,4);
    return !dst->src[4] && !dst->src[6] && !dst->src[7] && m && cells &&
            bias==0 && cap==0 && q->type==GGML_TYPE_F32 && dst->type==GGML_TYPE_F32 &&
            k->type==GGML_TYPE_F16 && v->type==k->type && k->ne[3]==1 && v->ne[3]==1 &&
            k->ne[2]==2 && v->ne[2]==2 && k->ne[1]==v->ne[1] && k->ne[0]==256 && v->ne[0]==256 &&
            q->ne[0]==256 && q->ne[1]==8 && q->ne[2]==16 && q->ne[3]>0 && q->ne[3]<=INT32_MAX/8 &&
            k->nb[0]==2 && v->nb[0]==2 && q->nb[0]==4 && dst->nb[0]==4 && dst->nb[1]==1024 &&
            dst->ne[0]==256 && dst->ne[1]==16 && dst->ne[2]==8 && dst->ne[3]==q->ne[3] &&
            cells->type==GGML_TYPE_I32 && cells->nb[0]==4 && cells->ne[1]>=q->ne[3] &&
            cells->ne[0]>=32 && cells->ne[0]%32==0 && cells->ne[0]<=INT32_MAX &&
            m->type==GGML_TYPE_F16 && m->nb[0]==2 && m->ne[0]>=cells->ne[0] &&
            m->ne[1]>=8 && m->ne[2]==1 && m->ne[3]==q->ne[3] &&
            ggml_get_type_traits_cpu(k->type)->vec_dot_type==GGML_TYPE_F32 && llmcpu_use_f32();
}

unsigned qsa_low_bit(uint32_t x) {
#ifdef _MSC_VER
    unsigned long bit;
    _BitScanForward(&bit,x);
    return unsigned(bit);
#else
    return unsigned(__builtin_ctz(x));
#endif
}

template<int H>
bool qsa_strip(ggml_tensor * dst, int seq, int first) {
    constexpr int width=256;
    const auto * q=dst->src[0], * k=dst->src[1], * v=dst->src[2];
    const auto * m=dst->src[3], * cells=dst->src[5];
    const auto * rows=reinterpret_cast<const int32_t *>(
            static_cast<const char *>(cells->data)+seq*cells->nb[1]);
    const auto * masks=static_cast<const char *>(m->data)+seq*m->nb[3];
    const auto * keys=static_cast<const char *>(k->data)+(first/8)*k->nb[2];
    const auto * values=static_cast<const char *>(v->data)+(first/8)*v->nb[2];
    const auto * queries=static_cast<const char *>(q->data)+seq*q->nb[3]+first*q->nb[2];
    auto * out=static_cast<char *>(dst->data)+seq*dst->nb[3]+first*dst->nb[1];
    float scale;
    std::memcpy(&scale,dst->op_params,4);
    alignas(64) float inputs[8][H][width], maximum[8][H], total[8][H]{};
    for (int t=0; t<8; ++t) {
        std::memset(out+t*dst->nb[2],0,H*width*sizeof(float));
        for (int h=0; h<H; ++h) {
            maximum[t][h]=-INFINITY;
            std::memcpy(inputs[t][h],queries+t*q->nb[1]+h*q->nb[2],width*sizeof(float));
        }
    }
    // Each pair of heads has its own online maximum, denominator and
    // accumulated values. The first live key can differ between tokens.
    uint32_t visible[8];
    const char * key[32], * value[32];
    alignas(64) float scores[64];
    kv_step steps[32];
    for (int start=0; start<cells->ne[0]; start+=32) {
        const uint64_t live=llmcpu_qsa_visible(8,visible,masks+2*size_t(start),m->nb[1]);
        if (live>>32) return false;
        if (!live) continue;
        uint32_t previous=0;
        int count=0;
        for (int t=0; t<8; ++t) {
            if (!visible[t]) continue;
            if (previous!=visible[t]) {
                count=0;
                // Extraction from least to most significant bit keeps
                // the exact order including repeated or disjoint cells.
                for (uint32_t bits=visible[t]; bits; bits&=bits-1) {
                    const int cell=rows[start+qsa_low_bit(bits)];
                    if (cell<0) continue;
                    if (cell>=k->ne[1]) return false;
                    key[count]=keys+cell*k->nb[1];
                    value[count]=values+cell*v->nb[1];
                    ++count;
                }
                previous=visible[t];
            }
            if (!count) continue;
            float * sums=reinterpret_cast<float *>(out+t*dst->nb[2]);
            for (int h=0; h<H; h+=2) {
                llmcpu_kv_indexed2(count,scores,key,inputs[t][h],width,0);
                for (int j=0; j<count; ++j) {
                    auto & step=steps[j];
                    step.value=value[j];
                    step.changed=0;
                    for (int lane=0; lane<2; ++lane) {
                        const float score=scores[2*j+lane]*scale+0.f;
                        if (!std::isfinite(score)) return false;
                        auto & mx=maximum[t][h+lane];
                        float mul=1, add=1;
                        if (score>mx) {
                            mul=expf(mx-score);
                            mx=score;
                            step.changed=1;
                        } else {
                            add=expf(score-mx);
                        }
                        step.scale[lane]=mul;
                        step.add[lane]=add;
                        auto & sum=total[t][h+lane];
                        sum=sum*mul+add;
                    }
                }
                llmcpu_kv_values2(count,sums+h*width,steps,width);
            }
        }
    }
    for (int t=0; t<8; ++t) {
        auto * sums=reinterpret_cast<float *>(out+t*dst->nb[2]);
        for (int h=0; h<H; ++h) {
            const float sum=total[t][h];
            ggml_vec_scale_f32(width,sums+h*width,sum==0 ? 0.f : 1.f/sum);
        }
    }
    return true;
}

int qsa_strip_width(const ggml_tensor * dst,int nth) {
    static const int requested=[] {
        const char * setting=std::getenv("LLMCPU_QSA_TILE");
        const int n=setting ? std::atoi(setting) : 0;
        return n==2 || n==4 || n==8 ? n : 0;
    }();
    if (!requested || !qsa_geometry(dst) || dst->src[0]->ne[3]*(16/requested)<nth) return 0;
    return requested;
}

bool qsa_compute_strip(ggml_tensor * dst, int seq, int first, int width) {
    return width==8 ? qsa_strip<8>(dst,seq,first) :
           width==4 ? qsa_strip<4>(dst,seq,first) : qsa_strip<2>(dst,seq,first);
}
} // namespace

// Used by the parity test to exercise all legal widths in one process.
extern "C" bool llmcpu_qsa_strip(ggml_tensor * dst, int seq, int first, int heads) {
    return (heads==2 || heads==4 || heads==8) && seq>=0 && seq<dst->ne[3] &&
            first>=0 && first<16 && first%heads==0 && qsa_geometry(dst) &&
            qsa_compute_strip(dst,seq,first,heads);
}
