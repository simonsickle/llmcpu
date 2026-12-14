extern "C" bool llmcpu_kv_chunk(const ggml_compute_params *, ggml_tensor *, int64_t, int64_t,
                                float *, int64_t, bool);

// Same one-chunk routine as the pinned CPU backend. Check all three
// partials before reduction, including signed zeros, padding and masks.
static void check_grouped_kv(bool benchmark) {
    std::mt19937 rng(122911);
    auto random_float=[&] { return (int(rng()%997)-498)*0.00231f; };
    int cases=0;
    for (int width : {128,256}) for (int repeat : {2,3,6,8}) {
        constexpr int kv=2, length=544;
        const int heads=kv*repeat;
        auto * ctx=ggml_init({8u<<20,nullptr,false});
        ggml_tensor dst{};
        auto * q=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,width,1,heads);
        auto * k=ggml_new_tensor_3d(ctx,GGML_TYPE_F16,width,kv,length);
        auto * v=ggml_new_tensor_3d(ctx,GGML_TYPE_F16,width,kv,length);
        auto * mask=ggml_new_tensor_1d(ctx,GGML_TYPE_F16,length);
        auto * sinks=ggml_new_tensor_1d(ctx,GGML_TYPE_F32,heads);
        auto * bias=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,29,heads);
        auto * rows=ggml_new_tensor_1d(ctx,GGML_TYPE_I32,length);
        auto * bins=ggml_new_tensor_1d(ctx,GGML_TYPE_I32,length);
        for (auto * x : {q,sinks,bias})
            for (int i=0; i<ggml_nelements(x); ++i) static_cast<float *>(x->data)[i]=random_float();
        for (auto * x : {k,v}) {
            for (int i=0; i<ggml_nelements(x); ++i)
                static_cast<ggml_fp16_t *>(x->data)[i]=ggml_fp32_to_fp16(random_float());
            std::swap(x->ne[1],x->ne[2]);
            std::swap(x->nb[1],x->nb[2]);
        }
        dst.src[0]=q;
        dst.src[1]=k;
        dst.src[2]=v;
        dst.ne[0]=width; dst.ne[1]=heads; dst.ne[2]=dst.ne[3]=1;
        dst.nb[0]=4; dst.nb[1]=4*width; dst.nb[2]=dst.nb[3]=4*width*heads;
        for (int i=0; i<length; ++i) {
            static_cast<int32_t *>(rows->data)[i]=i%19 ? (117*i+23)%length : -1;
            static_cast<int32_t *>(bins->data)[i]=int(rng()%29);
            const float m=(i%37==0 || (i>=169 && i<229) || i>=507) ? -INFINITY :
                           i%11==0 ? random_float() : 0.f;
            static_cast<ggml_fp16_t *>(mask->data)[i]=ggml_fp32_to_fp16(m);
        }
        const int stride=width+9;
        std::vector<float> ref(stride*heads+7,13.25f), test=ref;
        alignas(64) float scratch[12*1024];
        ggml_compute_params params{};
        params.ith=0;
        params.nth=1;
        params.wdata=scratch;
        params.wsize=sizeof scratch;
        auto invoke=[&](bool fast,int begin,int end) {
            auto & result=fast ? test : ref;
            return llmcpu_kv_chunk(&params,&dst,begin,end,result.data()+3,stride,fast);
        };
        for (int mode=0; mode<8; ++mode) {
            dst.src[3]=mode ? mask : nullptr;
            dst.src[4]=mode>=2 ? sinks : nullptr;
            dst.src[5]=mode>=6 ? rows : nullptr;
            dst.src[6]=mode>=3 && mode!=6 ? bias : nullptr;
            dst.src[7]=mode>=3 && mode!=6 ? bins : nullptr;
            const float op[]={.0962913f,mode==5 ? 3.f : 0.f,mode==4 ? .713f : 0.f};
            std::memcpy(dst.op_params,op,sizeof op);
            for (const auto & range : std::vector<std::pair<int,int>>{
                    {0,1},{1,2},{0,47},{0,48},{0,49},{31,97},{172,220},{0,length},{223,531}}) {
                const int begin=range.first, end=range.second;
                std::fill(ref.begin(),ref.end(),13.25f);
                std::fill(test.begin(),test.end(),13.25f);
                invoke(false,begin,end);
                if (invoke(true,begin,end)!=(mode!=5)) {
                    std::fprintf(stderr,"Wrong grouped KV dispatch, width %d repeat %d mode %d\n",width,repeat,mode);
                    std::exit(1);
                }
                if (std::memcmp(test.data(),ref.data(),ref.size()*sizeof(float))) {
                    for (size_t i=0; i<ref.size(); ++i) if (std::memcmp(&ref[i],&test[i],4)) {
                        std::fprintf(stderr,"Grouped KV mismatch width %d repeat %d mode %d keys %d-%d "
                                     "head %d offset %d: %.10g != %.10g\n",width,repeat,mode,begin,end,
                                     (int(i)-3)/stride,(int(i)-3)%stride,ref[i],test[i]);
                        std::exit(1);
                    }
                }
                ++cases;
            }
            // Unsplit queries use whole groups per worker. Test both
            // odd and even head counts, including more workers than groups.
            for (int workers : {1,3,8,12}) {
                params.nth=workers;
                for (int fast=0; fast<2; ++fast) {
                    auto & result=fast ? test : ref;
                    std::fill(result.begin(),result.end(),13.25f);
                    dst.data=result.data()+3;
                    for (int id=0; id<workers; ++id) {
                        params.ith=id;
                        if (llmcpu_kv_chunk(&params,&dst,0,length,nullptr,0,fast!=0)!=(fast && mode!=5)) {
                            std::fprintf(stderr,"Wrong unsplit KV dispatch\n");
                            std::exit(1);
                        }
                    }
                }
                params.ith=0;
                params.nth=1;
                if (std::memcmp(test.data(),ref.data(),ref.size()*sizeof(float))) {
                    std::fprintf(stderr,"Grouped KV output mismatch width %d repeat %d mode %d workers %d\n",
                                 width,repeat,mode,workers);
                    std::exit(1);
                }
                ++cases;
            }
            if (benchmark && (mode==1 || mode==3 || mode==6)) {
                double times[2][9];
                for (int t=0; t<9; ++t) for (int j=0; j<2; ++j) {
                    const int id=(j+t)%2;
                    const auto start=std::chrono::steady_clock::now();
                    for (int pass=0; pass<11; ++pass) invoke(id!=0,0,length);
                    times[id][t]=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()*1e6/11;
                }
                for (auto & samples : times) std::sort(samples,samples+9);
                std::printf("Grouped KV %d x %d heads / %d shared, case %d: %.1f -> %.1f us, %.3fx\n",
                            width,heads,repeat,mode,times[0][4],times[1][4],times[0][4]/times[1][4]);
            }
        }
        ggml_free(ctx);
    }
    std::printf("Grouped attention, %d partial and output tests passed.\n",cases);
}

// Exercise the actual ggml views for sparse QSA groups and private
// verification across one or two 256-key pages. A single worker means
// the reference and grouped paths both use one ordered softmax chunk.
static void check_grouped_graphs() {
#ifdef _WIN32
    _putenv_s("LLMCPU_GROUPED_KV","1");
    _putenv_s("LLMCPU_PRIVATE_KV","2");
#else
    setenv("LLMCPU_GROUPED_KV","1",1);
    setenv("LLMCPU_PRIVATE_KV","2",1);
#endif
    auto options=ggml_threadpool_params_default(1);
    auto * pool=ggml_threadpool_new(&options);
    const auto saved=llmcpu_get_verify();
    std::mt19937 gen(8817);
    int cases=0;
    for (int width : {128,256}) for (int repeat : {2,3})
        for (int tokens : {1,2,9,16,265}) for (int streams : {1,3}) {
        // A continuation from position 248 through 512 makes its first
        // queries skip two pages, its middle queries one and its last none.
        if (tokens==265 && (streams!=1 || width!=128 || repeat!=2)) continue;
        const int heads=repeat*2, length=tokens==265 ? 768 : 512, prefix=248;
        auto * ctx=ggml_init({8u<<20,nullptr,false});
        auto * graph=ggml_new_graph_custom(ctx,8,false);
        auto plan=ggml_graph_plan(graph,1,pool);
        if (ggml_graph_compute(graph,&plan)!=GGML_STATUS_SUCCESS) std::exit(2);
        auto * q=ggml_new_tensor_4d(ctx,GGML_TYPE_F32,width,tokens,heads,streams);
        auto * k=ggml_new_tensor_3d(ctx,GGML_TYPE_F16,width,length,2);
        auto * v=ggml_new_tensor_3d(ctx,GGML_TYPE_F16,width,length,2);
        auto * mask=ggml_new_tensor_4d(ctx,GGML_TYPE_F16,length,tokens,1,streams);
        auto * rows=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,length,streams);
        auto * bias=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,13,heads,tokens*streams);
        auto * bins=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,length,tokens*streams);
        auto * sinks=ggml_new_tensor_1d(ctx,GGML_TYPE_F32,heads);
        auto value=[&] { return float(int(gen()%2039)-1000)/1221.f; };
        for (auto * t : {q,bias,sinks})
            for (int i=0; i<ggml_nelements(t); ++i) static_cast<float *>(t->data)[i]=value();
        for (auto * t : {k,v})
            for (int i=0; i<ggml_nelements(t); ++i)
                static_cast<ggml_fp16_t *>(t->data)[i]=ggml_fp32_to_fp16(value());
        for (int s=0; s<streams; ++s) for (int i=0; i<length; ++i) {
            const int cell=(i+s)%47 ? int(gen()%length) : -1;
            static_cast<int32_t *>(rows->data)[s*length+i]=cell;
            for (int t=0; t<tokens; ++t) {
                const int j=(s*tokens+t)*length+i;
                static_cast<int32_t *>(bins->data)[j]=int(gen()%13);
                const bool masked=streams>1 ? cell<0 || i>303+s+t : i>prefix+t;
                static_cast<ggml_fp16_t *>(mask->data)[j]=ggml_fp32_to_fp16(masked ? -INFINITY : 0.f);
            }
        }
        auto * y=streams>1 ? ggml_flash_attn_ext_rows(ctx,q,k,v,mask,rows,.057382f,0,0) :
                             ggml_flash_attn_ext(ctx,q,k,v,mask,.057382f,0,0);
        ggml_flash_attn_ext_set_sinks(y,sinks);
        ggml_flash_attn_ext_set_bias(y,bias,bins);
        std::vector<float> work(16384);
        ggml_compute_params params{};
        params.threadpool=pool;
        params.nth=1;
        params.wdata=work.data();
        params.wsize=work.size()*sizeof(float);
        auto * data=static_cast<float *>(y->data);
        const int count=int(ggml_nelements(y));
        llmcpu_set_verify({});
        params.use_ref=true;
        ggml_compute_forward_flash_attn_ext(&params,y);
        std::vector<float> ref(data,data+count);
        std::fill(data,data+count,-490.25f);
        llmcpu_set_verify({prefix,tokens,8,0,nullptr,nullptr});
        params.use_ref=false;
        ggml_compute_forward_flash_attn_ext(&params,y);
        for (int i=0; i<count; ++i) if (std::memcmp(&ref[i],data+i,sizeof(float))) {
            std::fprintf(stderr,"KV view mismatch width %d repeat %d streams %d tokens %d index %d: %.9g != %.9g\n",
                         width,repeat,streams,tokens,i,ref[i],data[i]);
            std::exit(1);
        }
        ++cases;
        ggml_free(ctx);
    }
    llmcpu_set_verify(saved);
    ggml_threadpool_free(pool);
    std::printf("Grouped attention, %d multi-query graph tests passed.\n",cases);
}
