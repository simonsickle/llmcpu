// Included by the boundary profiler only. Measure the target at the same
// C ABI used by ggml, including PP15 where no gate or panel is reached.
extern "C" decltype(llmcpu_dense_packed) __real_llmcpu_dense_packed;

namespace {
struct Visit {
    Counts * counts;
    const char * weights;
    const char * input;
    float * output;
    int worker, length, gate, slab, start;
    bool enabled;
};
thread_local Visit current{};
std::atomic<int> target{0};
}

extern "C" bool __wrap_llmcpu_dense_packed(const ggml_compute_params * p,
        int64_t m,int64_t n,int64_t k,const void * a,int64_t lda,const void * b,int64_t ldb,
        void * c,int64_t ldc,int atype,int btype,int ctype,const void * packed) {
    auto product=[&] {
        return __real_llmcpu_dense_packed(p,m,n,k,a,lda,b,ldb,c,ldc,atype,btype,ctype,packed);
    };
    if (atype!=GGML_TYPE_Q4_0 || k!=280 || m!=1536 || n<2) return product();
    const int selected=mode.load(std::memory_order_relaxed);
    if (selected<0) return product();
    require(!current.counts && n==target.load(std::memory_order_relaxed) &&
            p && !p->use_ref && p->nth==workers && p->ith>=0 && p->ith<workers &&
            lda==280 && ldb==280 && ldc==1536 && !packed && a && b && c &&
            btype==GGML_TYPE_Q8_0 && ctype==GGML_TYPE_F32, "wrong down-projection ABI or shape");
    auto & counts=local_counts();
    require(sched_getcpu()==2*int(&counts-counters),"worker migrated");
    current={&counts,static_cast<const char *>(a),static_cast<const char *>(b),
             static_cast<float *>(c),p->ith,int(n),0,0,0,selected==1};
    const bool ok=product();
    const bool split=selected==1 && n>=16;
    require(ok && current.gate==int(n>=16) && current.slab==(split ? 9 : 0) &&
            current.start==0,"fallback or incomplete down projection");
    counts.projections.fetch_add(1,std::memory_order_relaxed);
    current={};
    return true;
}

extern "C" bool __wrap_llmcpu_use_q40_large() {
    const bool allowed=__real_llmcpu_use_q40_large();
    if (mode.load(std::memory_order_relaxed)<0) return allowed;
    require(allowed && current.counts && current.length>=16 && !current.gate,
            "unexpected or disabled production gate");
    ++current.gate;
    current.counts->gates.fetch_add(1,std::memory_order_relaxed);
    return current.enabled;
}

extern "C" int __wrap_llmcpu_q40_prompt512(int blocks, const char * w, size_t stride,
                                           int rows, const llmcpu_row * vectors, int n) {
    const int used=__real_llmcpu_q40_prompt512(blocks,w,stride,rows,vectors,n);
    if (blocks<=128 || mode.load(std::memory_order_relaxed)<0) return used;
    auto & v=current;
    const int row=v.worker*512 + 60*v.slab;
    const int expected=n>=32 ? 32 : 16;
    require(v.counts && v.enabled && v.gate==1 && v.slab<9 &&
            blocks==280 && stride==5040 && rows==(v.slab<8 ? 60 : 32) &&
            n==v.length-v.start && n>=16 && n<=64 && used==expected &&
            w==v.weights+row*stride && vectors,"unexpected split-panel contract");
    for (int j=0;j<n;++j) {
        require(vectors[j].input==v.input+(v.start+j)*280*34 &&
                vectors[j].output==v.output+(v.start+j)*1536+row,
                "shifted or repeated activation/output");
    }
    auto & c=*v.counts;
    auto & count=expected==16 ? (rows==60 ? c.one_full : c.one_tail)
                              : (rows==60 ? c.two_full : c.two_tail);
    count.fetch_add(1,std::memory_order_relaxed);
    v.start+=used;
    if (v.length-v.start<16) {
        v.start=0;
        ++v.slab;
    }
    return used;
}

static_assert(sizeof(void *)==8 && sizeof(float)==4 && sizeof(llama_token)==4);
static_assert(sizeof(llmcpu_row)==16 && offsetof(llmcpu_row,output)==8);
static_assert(std::is_same_v<decltype(__wrap_llmcpu_dense_packed),decltype(llmcpu_dense_packed)>);
static_assert(std::is_same_v<decltype(__wrap_llmcpu_use_q40_large),decltype(llmcpu_use_q40_large)>);
static_assert(std::is_same_v<decltype(__wrap_llmcpu_q40_prompt512),decltype(llmcpu_q40_prompt512)>);
