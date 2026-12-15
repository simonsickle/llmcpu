// Profile only the opt-in final 12-15 lanes. The ordinary large-panel
// gate is never wrapped or forced. Both sides retain its production policy.
extern "C" {
decltype(llmcpu_dense_packed) __real_llmcpu_dense_packed;
decltype(llmcpu_q40_tail_mode) __real_llmcpu_q40_tail_mode;
decltype(llmcpu_q40_tail512) __real_llmcpu_q40_tail512;
}

namespace {
struct Visit {
    Counts * counter;
    const char * weights;
    const char * input;
    float * output;
    int blocks, columns, begin, end;
    int64_t lda, ldb, ldc;
    int checks, accepted, one, two, too_wide;
    bool large, pad;
};
thread_local Visit active{};
std::atomic<int> target{0};
int bits=0;
}

extern "C" int __wrap_llmcpu_q40_tail_mode() {
    const int real=__real_llmcpu_q40_tail_mode();
    const int selected=mode.load(std::memory_order_relaxed);
    if (selected<0) return real;
    require(active.counter && active.columns%16>=12 && !active.checks && real==bits,
            "wrong Q4_0 padding gate");
    ++active.checks;
    return selected ? real : 0;
}

extern "C" int __wrap_llmcpu_q40_prompt512(int k,const char * w,size_t stride,int rows,
                                           const llmcpu_row * x,int n) {
    const int used=__real_llmcpu_q40_prompt512(k,w,stride,rows,x,n);
    if (k==280 && mode.load(std::memory_order_relaxed)>=0) {
        require(active.counter && active.large && n>=16 && used==(n>=32 ? 32 : 16),
                "ordinary split fallback");
        if (used==32) ++active.two;
        else ++active.one;
    }
    return used;
}

extern "C" int __wrap_llmcpu_q40_tail512(int k,const char * w,size_t stride,int rows,
                                         const llmcpu_row * x,int n) {
    auto & v=active;
    const int used=__real_llmcpu_q40_tail512(k,w,stride,rows,x,n);
    if (mode.load(std::memory_order_relaxed)<0) return used;
    require(v.counter && v.pad && v.checks==1 && v.blocks==k && n%16>=12 && n<=v.columns &&
            stride==size_t(v.lda)*18 && x,"unexpected padded invocation");
    const int row=v.begin+v.accepted*(v.large ? 60 : 128);
    require(w==v.weights+row*stride && rows==(v.large ? std::min(v.end-row,60) : std::min(v.end-row,128)),
            "worker row range");
    const int first=v.columns-n;
    for (int t=0;t<n;++t) {
        require(x[t].input==v.input+(first+t)*v.ldb*34 && x[t].output==v.output+(first+t)*v.ldc+row,
                "bad input or output column");
    }
    const int cap=v.large ? 2 : std::min(4,(147456-k*208)/(k*576+rows*64));
    if ((n+15)/16>cap) {
        require(!used,"oversized panel accepted");
        ++v.too_wide;
    } else {
        require(used==n && (!v.large || (n>16)==(v.columns%32>=28)),"partial or missed final group");
        ++v.accepted;
    }
    return used;
}

extern "C" bool __wrap_llmcpu_dense_packed(const ggml_compute_params * p,
        int64_t m,int64_t n,int64_t k,const void * a,int64_t lda,const void * b,int64_t ldb,
        void * c,int64_t ldc,int at,int bt,int ct,const void * packed) {
    auto product=[&] {
        return __real_llmcpu_dense_packed(p,m,n,k,a,lda,b,ldb,c,ldc,at,bt,ct,packed);
    };
    if (at!=GGML_TYPE_Q4_0 || n<2) return product();
    const int selected=mode.load(std::memory_order_relaxed);
    if (selected<0) return product();
    const bool large=k==280 && m==1536;
    require(!active.counter && n==target.load(std::memory_order_relaxed) && n<=128 &&
            ((k>=1 && k<=128) || large) && p && p->nth==workers && p->ith>=0 && p->ith<workers &&
            !p->use_ref && !packed && a && b && c && m>=48 && m%4==0 &&
            lda==k && ldb==k && ldc>=m && bt==GGML_TYPE_Q8_0 && ct==GGML_TYPE_F32,
            "wrong matrix ABI or workload");
    auto & r=local_counts();
    require(sched_getcpu()==2*int(&r-counters),"worker migrated");
    const int begin=int(m/4*p->ith/workers)*4, end=int(m/4*(p->ith+1)/workers)*4;
    const bool pad=selected && n%16>=12 && (bits&(large ? 2 : 1));
    const int possible=large ? 9 : (end-begin+112)/128;
    active={&r,static_cast<const char *>(a),static_cast<const char *>(b),static_cast<float *>(c),
            int(k),int(n),begin,end,lda,ldb,ldc,0,0,0,0,0,large,pad};
    const bool ok=product();
    require(ok && active.checks==int(n%16>=12) && active.accepted==(pad ? possible : 0),
            "missing gate, missed panel or fallback");
    r.gates.fetch_add(active.checks,std::memory_order_relaxed);
    r.capacity.fetch_add(active.too_wide,std::memory_order_relaxed);
    if (large) {
        const bool padded_pair=pad && n%32>=28;
        require(active.two==9*(n/32) && active.one==9*((n%32>=16) && !padded_pair),
                "missing ordinary split groups");
        r.projections.fetch_add(1,std::memory_order_relaxed);
        r.x1.fetch_add(active.one,std::memory_order_relaxed);
        r.x2.fetch_add(active.two,std::memory_order_relaxed);
        (padded_pair ? r.pad2 : r.pad1).fetch_add(active.accepted,std::memory_order_relaxed);
    } else {
        r.smalls.fetch_add(1,std::memory_order_relaxed);
        r.eligible.fetch_add(possible,std::memory_order_relaxed);
        r.small_hit.fetch_add(active.accepted,std::memory_order_relaxed);
    }
    active={};
    return true;
}

static_assert(sizeof(llmcpu_row)==16 && offsetof(llmcpu_row,output)==8);
static_assert(std::is_same_v<decltype(__wrap_llmcpu_dense_packed),decltype(llmcpu_dense_packed)>);
static_assert(std::is_same_v<decltype(__wrap_llmcpu_q40_tail_mode),decltype(llmcpu_q40_tail_mode)>);
static_assert(std::is_same_v<decltype(__wrap_llmcpu_q40_prompt512),decltype(llmcpu_q40_prompt512)>);
static_assert(std::is_same_v<decltype(__wrap_llmcpu_q40_tail512),decltype(llmcpu_q40_tail512)>);
