// Compare the real split helper with b13171 before the worker reduction.
// Run each layout separately too, to check the one-time dispatch trace.
static void check_prefetch_attention(int layout, int heads=16, int groups=8) {
    constexpr int width=128, columns=2304, visible=2049;
    // Keep the 2,048-byte pitch for the four-group fallback case as well.
    const int row=std::max(8,groups)*width;
    const int key_pitch=row+((layout&1) ? 17 : 0);
    const int val_pitch=row+((layout&2) ? 31 : 0);
    const int query_pitch=width+7;
    std::vector<ggml_fp16_t> keys(columns*key_pitch,0x7e01), vals(columns*val_pitch,0x7e02);
    std::vector<ggml_fp16_t> mask(columns,0xfc00);
    std::vector<float> query(heads*query_pitch);
    std::fill_n(mask.begin(),visible,0);
    // Runs of every length 1..48, including both sides of the eight-row
    // lookahead. Interior gaps and padding have NaNs in their K/V storage.
    for (int n=1, start=0; n<=48; start+=n+1,++n) mask[start+n]=0xfc00;
    mask[1301]=0x8000;
    mask[1451]=0xbc00;
    mask[1473]=0x3000;
    std::mt19937 rng(80627);
    auto sample=[&] { return (int(rng()%2049)-1024)/512.f; };
    for (auto & x : query) x=sample();
    for (int i=0; i<visible; ++i) if (mask[i]!=0xfc00) {
        for (int x=0; x<groups*width; ++x) {
            keys[i*key_pitch+x]=ggml_fp32_to_fp16(sample());
            vals[i*val_pitch+x]=ggml_fp32_to_fp16(x%41 ? sample() : -0.f);
        }
    }

    ggml_tensor q{}, k{}, v{}, m{}, dst{};
    auto shape=[](ggml_tensor & t, ggml_type type, void * data, int d, int n, int h,
                  size_t s0, size_t s1, size_t s2, size_t s3) {
        t.type=type; t.data=data;
        t.ne[0]=d; t.ne[1]=n; t.ne[2]=h; t.ne[3]=1;
        t.nb[0]=s0; t.nb[1]=s1; t.nb[2]=s2; t.nb[3]=s3;
    };
    shape(q,GGML_TYPE_F32,query.data(),width,1,heads,4,4*query_pitch,4*query_pitch,4*query.size());
    shape(k,GGML_TYPE_F16,keys.data(),width,columns,groups,2,2*key_pitch,2*width,2*keys.size());
    shape(v,GGML_TYPE_F16,vals.data(),width,columns,groups,2,2*val_pitch,2*width,2*vals.size());
    shape(m,GGML_TYPE_F16,mask.data(),columns,1,1,2,2*columns,2*columns,2*columns);
    shape(dst,GGML_TYPE_F32,nullptr,width,heads,1,4,4*width,4*width*heads,4*width*heads);
    dst.src[0]=&q; dst.src[1]=&k; dst.src[2]=&v; dst.src[3]=&m;
    const float params[]={1.f/std::sqrt(float(width)),0.f,0.f};
    std::memcpy(dst.op_params,params,sizeof(params));
    const char * flag=std::getenv("LLMCPU_KV512");
    const bool active=flag && !std::strcmp(flag,"1") && llmcpu_avx512() && llmcpu_use_f32();
    alignas(64) float scratch[4096];
    int chunks=0, selected=0;
    for (int workers=1; workers<=5; ++workers) {
        const bool allowed=groups==8 && ((heads==16 && workers<=4) || (heads==32 && workers==3));
        const int span=(columns+workers-1)/workers;
        const int record=width+2, stride=workers*record;
        std::vector<float> reference(heads*stride+20,6.75f), result=reference;
        for (int worker=0; worker<workers; ++worker) {
            ggml_compute_params p{};
            p.ith=worker; p.nth=workers;
            p.wdata=scratch; p.wsize=sizeof(scratch);
            const int begin=worker*span, end=std::min(begin+span,columns);
            const int at=7+worker*record;
            p.use_ref=true;
            const bool ref=llmcpu_kv_chunk(&p,&dst,begin,end,reference.data()+at,stride,false);
            p.use_ref=false;
            const bool used=llmcpu_kv_chunk(&p,&dst,begin,end,result.data()+at,stride,false);
            if (ref || used!=(active && allowed) ||
                std::memcmp(reference.data(),result.data(),reference.size()*sizeof(float))) {
                std::fprintf(stderr,"KV prefetch mismatch for %d/%d heads at strides %zu/%zu, worker %d of %d\n",
                             heads,groups,k.nb[1],v.nb[1],worker,workers);
                std::exit(1);
            }
            selected+=used;
            ++chunks;
        }
    }
    if (heads!=16) std::printf("%d/%d ",heads,groups);
    std::printf("KV layout %d matched all %d chunks, %d used AVX-512.\n",layout,chunks,selected);
}

static void check_other_kv_heads() {
    // Each shape has an even repeat and can enter the two-head grouped
    // fallback. None belongs to the paired AVX-512 specialization.
    check_prefetch_attention(0,32,4);
    check_prefetch_attention(0,32,16);
    check_prefetch_attention(0,64,8);
}
