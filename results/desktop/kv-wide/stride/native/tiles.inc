// Model-free experiment beside the released kv_heads<2,true> and kv512 routines.
// Only called after the normal split-kernel and tensor checks have succeeded.
namespace tile48 {
constexpr int width=128, pairs=8, block=48;
struct State {
    alignas(64) float sums[2*width];
    float maximum[2], total[2];
};

// Accept dense positive-zero masks with optional negative-infinity right padding.
// No other scores or padding may be reinterpreted by this shortcut.
static int visible_end(const ggml_fp16_t * mask,int begin,int end) {
    int n=begin;
    while (n<end && mask[n]==0) ++n;
    for (int i=n;i<end;++i) if (mask[i]!=0xfc00) return -1;
    return n;
}

// Both loop orders call this same function, with the same 48-row boundaries.
__attribute__((noinline,noclone)) static bool update(State & a,const float * query,
        const ggml_tensor * k,const ggml_tensor * v,int pair,int start,int count,float scale) {
    const char * keys=static_cast<const char *>(k->data)+pair*k->nb[2]+start*k->nb[1];
    const char * values=static_cast<const char *>(v->data)+pair*v->nb[2]+start*v->nb[1];
    alignas(64) float scores[block*2];
    kv_step steps[block];
    kv512::scores(count,scores,keys,query,k->nb[1]);
    for (int j=0;j<count;++j) {
        auto & step=steps[j];
        step.value=values+j*v->nb[1];
        step.changed=0;
        for (int h=0;h<2;++h) {
            float s=scores[2*j+h]*scale;
            s+=0.f; // The exact accepted mask, including signed-zero behavior.
            if (!std::isfinite(s)) return false;
            float ms=1.f,vs=1.f;
            if (s>a.maximum[h]) {
                ms=expf(a.maximum[h]-s);
                a.maximum[h]=s;
                step.changed=1;
            } else {
                vs=expf(s-a.maximum[h]);
            }
            step.scale[h]=ms;
            step.add[h]=vs;
            a.total[h]=a.total[h]*ms+vs;
        }
    }
    kv512::values(count,a.sums,steps);
    return true;
}

template<bool blocks_first>
__attribute__((noinline,noclone)) bool apply(ggml_tensor * dst,int begin,int end,
                                             float * partials,int stride) {
    const auto * q=dst->src[0], * k=dst->src[1], * v=dst->src[2], * mask=dst->src[3];
    const int stop=visible_end(static_cast<const ggml_fp16_t *>(mask->data),begin,end);
    if (stop<0) return false;
    float scale;
    std::memcpy(&scale,dst->op_params,sizeof(float));
    // One pair can borrow contiguous query rows in the usual single-token view.
    alignas(64) float storage[2*pairs*width];
    const auto * queries=static_cast<const float *>(q->data);
    if (q->nb[2]!=width*sizeof(float)) {
        for (int h=0;h<2*pairs;++h)
            std::memcpy(storage+h*width,static_cast<const char *>(q->data)+h*q->nb[2],
                        width*sizeof(float));
        queries=storage;
    }
    State state[pairs]{};
    for (auto & row:state) row.maximum[0]=row.maximum[1]=-INFINITY;
    auto visit=[&](int pair,int start) {
        return update(state[pair],queries+pair*2*width,k,v,pair,start,
                      std::min(stop-start,block),scale);
    };
    if (blocks_first) {
        for (int start=begin;start<stop;start+=block)
            for (int pair=0;pair<pairs;++pair)
                if (!visit(pair,start)) return false;
    } else {
        for (int pair=0;pair<pairs;++pair)
            for (int start=begin;start<stop;start+=block)
                if (!visit(pair,start)) return false;
    }
    for (int pair=0;pair<pairs;++pair) {
        const auto & a=state[pair];
        for (int h=0;h<2;++h) {
            float * out=partials+(pair*2+h)*stride;
            out[0]=a.maximum[h];
            out[1]=a.total[h];
            std::memcpy(out+2,a.sums+h*width,width*sizeof(float));
        }
    }
    return true;
}
} // namespace tile48
