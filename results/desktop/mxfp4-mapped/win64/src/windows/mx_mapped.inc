// Packed MXFP4x8 uses the same bytes as ordinary b13171 CPU_REPACK.
// Only the arithmetic changes. For every row, the two independent
// FP32 chains and the final reduction must match the raw x86 dot.
namespace {
bool mx_mapped_trace() {
    static const bool trace=std::getenv("LLMCPU_TRACE")!=nullptr;
    return trace;
}

#if !defined(LLMCPU_TEST_AVX2_ONLY) && ((defined(__linux__) && defined(__x86_64__)) || (defined(_WIN32) && (defined(_M_X64) || defined(__x86_64__))))
extern "C" void llmcpu_mx_mapped_dual(int, float *, const void *, const void *, int);
extern "C" void llmcpu_mx_mapped_2(int, float * const *, const void *, const void *, int);
extern "C" void llmcpu_mx_mapped_3(int, float * const *, const void *, const void *, int);

constexpr int mx_k=2880, mx_blocks=mx_k/32, mx_pairs=mx_blocks/2;
constexpr size_t mx_stride=mx_blocks*sizeof(block_mxfp4), mx_panel=192*mx_pairs;
static_assert(sizeof(block_q8_0)==34 && offsetof(block_q8_0,qs)==2);
static_assert(sizeof(row_panel)>=mx_panel*16);

template<int slots, bool prefill>
void mx_mark() {
    static const int once=std::fprintf(stderr,"llmcpu MXFP4 x8 mapped AVX-512 VNNI %s slots=%d\n",
                                       prefill ? "prefill" : "decode", slots);
    (void)once;
}

bool mx_panel_ok(const llmcpu_row & v, unsigned char * panel) {
    for (int b=0;b<mx_blocks;++b) {
        uint16_t d;
        std::memcpy(&d,v.input+b*sizeof(block_q8_0),2);
        if ((d&0x7c00u)==0x7c00u) return false;
    }
    return !llmcpu_mxprepare512(mx_pairs,panel,&v,1);
}

// A -128 code requires the original PSIGNB semantics. Restore one raw
// row at a time and call the actual mapped x86 dot, never an x8 GEMV.
void mx_restore_product(const char * w,int rows,const llmcpu_row & v) {
    if (mx_mapped_trace()) {
        static const int once=std::fprintf(stderr,"llmcpu MXFP4 x8 mapped fallback\n");
        (void)once;
    }
    const auto dot=ggml_get_type_traits_cpu(GGML_TYPE_MXFP4)->vec_dot;
    alignas(64) block_mxfp4 raw[mx_blocks];
    for (int i=0;i<rows;i++) {
        const int r=i%8;
        const char * p=w+size_t(i-r)*mx_stride;
        for (int b=0;b<mx_blocks;++b,p+=sizeof(block_mxfp4x8)) {
            raw[b].e=static_cast<unsigned char>(p[r]);
            std::memcpy(raw[b].qs,p+8+r*8,8);
            std::memcpy(raw[b].qs+8,p+72+r*8,8);
        }
        dot(mx_k,v.output+i,0,raw,0,v.input,0,1);
    }
}
#endif
} // namespace

bool llmcpu_mx_mapped(const ggml_tensor * dst, bool x8, bool reference, int ith) {
    static const bool requested=[] {
        const auto * flag=std::getenv("LLMCPU_MX_MAPPED");
        return flag && !std::strcmp(flag,"1");
    }();
    if (!requested) return false;
#if !defined(LLMCPU_TEST_AVX2_ONLY) && ((defined(__linux__) && defined(__x86_64__)) || (defined(_WIN32) && (defined(_M_X64) || defined(__x86_64__))))
    const auto * w=dst->src[0];
    const auto * x=dst->src[1];
    const auto * ids=dst->src[2];
    static const bool enabled=[] {
        const auto * stock=std::getenv("LLMCPU_STOCK");
        return stock && !std::strcmp(stock,"0") && !std::getenv("LLMCPU_NO_PAIRS") && use_mxfp4();
    }();
    const auto slots=x->ne[1], tokens=x->ne[2];
    // Target the unscaled variant only. Other MUL_MAT_ID operators
    // can provide per-tensor, per-expert or per-channel scales.
    if (enabled && x8 && !reference && dst->op==GGML_OP_MUL_MAT_ID && !dst->src[3] && !dst->src[4] &&
        w->type==GGML_TYPE_MXFP4 && w->ne[0]==mx_k &&
        w->ne[1]==mx_k && w->ne[2]==32 && w->ne[3]==1 && w->nb[1]==mx_stride &&
        w->nb[2]==mx_stride*mx_k && x->type==GGML_TYPE_F32 && x->ne[0]==mx_k &&
        (slots==1 || slots==4) && tokens>0 && tokens<=INT32_MAX && x->ne[3]==1 &&
        ids->type==GGML_TYPE_I32 && ids->ne[0]==4 && ids->ne[1]==tokens &&
        dst->type==GGML_TYPE_F32 && dst->ne[0]==mx_k && dst->ne[1]==4 && dst->ne[2]==tokens) {
        if (!ith && mx_mapped_trace()) {
            if (slots==1) {
                if (tokens==1) mx_mark<1,false>(); else mx_mark<1,true>();
            } else {
                if (tokens==1) mx_mark<4,false>(); else mx_mark<4,true>();
            }
            static const bool detail=std::getenv("LLMCPU_TEST_MX_MAPPED")!=nullptr;
            if (detail) std::fprintf(stderr,"llmcpu MXFP4 x8 graph tokens=%lld slots=%lld\n",
                                     (long long)tokens,(long long)slots);
        }
        return true;
    }
#else
    (void)dst; (void)x8; (void)reference;
#endif
    if (!ith && mx_mapped_trace()) {
        static const int once=std::fprintf(stderr,"llmcpu MXFP4 x8 mapped declined\n");
        (void)once;
    }
    return false;
}

void llmcpu_mx_mapped_product(const char * w, int rows, const llmcpu_row * v, int count) {
#if !defined(LLMCPU_TEST_AVX2_ONLY) && ((defined(__linux__) && defined(__x86_64__)) || (defined(_WIN32) && (defined(_M_X64) || defined(__x86_64__))))
    GGML_ASSERT(count>0 && count<=16 && rows>0 && rows%8==0 && rows<=mx_k);
    bool usable[16];
    for (int j=0;j<count;++j) {
        usable[j]=mx_panel_ok(v[j],row_panel+j*mx_panel);
        if (!usable[j]) mx_restore_product(w,rows,v[j]);
    }
    // Consecutive prepared columns can share a single packed payload.
    // Four split as 2+2, and any exceptional vector forces a gap.
    const int strip=count<=3 ? rows : 128;
    for (int first=0;first<rows;first+=strip) {
        const int tiles=std::min(strip,rows-first)/8;
        const auto * weights=w+first*mx_stride;
        for (int j=0;j<count;) {
            if (!usable[j]) { ++j; continue; }
            int n=1;
            while (n<4 && j+n<count && usable[j+n]) ++n;
            if (n==4 && (j+n==count || !usable[j+n])) n=2;
            else if (n>3) n=3;
            const auto * p=row_panel+j*mx_panel;
            if (n==1) llmcpu_mx_mapped_dual(mx_pairs,v[j].output+first,weights,p,tiles);
            else {
                float * dest[3]={v[j].output+first,v[j+1].output+first,
                                 n==3 ? v[j+2].output+first : nullptr};
                auto kernel=n==3 ? llmcpu_mx_mapped_3 : llmcpu_mx_mapped_2;
                kernel(mx_pairs,dest,weights,p,tiles);
            }
            j+=n;
        }
    }
#else
    (void)w; (void)rows; (void)v; (void)count;
    GGML_ABORT("Unexpected AVX-512 mapped arithmetic");
#endif
}
