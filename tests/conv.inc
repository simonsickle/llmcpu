// Preserve ggml's full static/dynamic arithmetic, including the first
// three causal windows of each sequence and the stores between terms.
static void check_conv_graph(int width, int tokens, int seqs, int heads, int workers, bool bench) {
    auto * ctx=ggml_init({64u<<20,nullptr,false});
    if (!ctx) std::exit(2);
    const int total=tokens*seqs;
    auto * cur=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,width,total);
    auto * past=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,3,width,seqs);
    auto * w=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,4,width);
    auto * taps=heads ? ggml_new_tensor_2d(ctx,GGML_TYPE_F32,4*heads,total) : nullptr;
    for (auto * t : {cur,past,w,taps}) if (t) {
        auto * x=static_cast<float *>(t->data);
        for (int64_t i=0; i<ggml_nelements(t); ++i)
            x[i]=float(int(rng()%65537)-32768)/9829.f;
    }
    auto * now=ggml_transpose(ctx,ggml_reshape_3d(ctx,cur,width,tokens,seqs));
    auto * x=ggml_concat(ctx,past,now,0);
    auto * ref=ggml_reshape_2d(ctx,ggml_ssm_conv(ctx,x,w),width,total);
    if (taps) {
        auto * dyn=ggml_reshape_3d(ctx,taps,4,heads,total);
        for (int lag=0; lag<4; ++lag) {
            auto * tap=ggml_view_3d(ctx,dyn,1,heads,total,dyn->nb[1],dyn->nb[2],lag*dyn->nb[0]);
            auto * window=ggml_view_3d(ctx,x,tokens,width,seqs,x->nb[1],x->nb[2],(3-lag)*x->nb[0]);
            auto * rows=ggml_reshape_3d(ctx,ggml_cont(ctx,ggml_transpose(ctx,window)),width/heads,heads,total);
            auto * term=ggml_reshape_2d(ctx,ggml_mul(ctx,rows,tap),width,total);
            ref=ggml_add(ctx,ref,term);
        }
    }
    ref=ggml_scale(ctx,ggml_add(ctx,cur,ref),1.f/std::sqrt(taps ? 9.f : 5.f));
    auto * out=llmcpu_conv4(ctx,cur,x,w,taps);
    if (!out || !ggml_are_same_shape(out,ref) || llmcpu_conv4(ctx,cur,past,w,taps) ||
        llmcpu_conv4(ctx,cur,x,cur,taps)) std::exit(2);
    auto * reference=ggml_new_graph_custom(ctx,128,false);
    auto * candidate=ggml_new_graph_custom(ctx,128,false);
    ggml_build_forward_expand(reference,ref);
    ggml_build_forward_expand(candidate,out);
    auto params=ggml_threadpool_params_default(workers);
    auto * pool=ggml_threadpool_new(&params);
    auto a=ggml_graph_plan(reference,workers,pool);
    auto b=ggml_graph_plan(candidate,workers,pool);
    std::vector<uint8_t> scratch(std::max(a.work_size,b.work_size));
    a.work_data=b.work_data=scratch.data();
    auto baseline=[&] {
        if (ggml_graph_compute(reference,&a)!=GGML_STATUS_SUCCESS) std::exit(2);
    };
    auto optimized=[&] {
        if (ggml_graph_compute(candidate,&b)!=GGML_STATUS_SUCCESS) std::exit(2);
    };
    baseline();
    optimized();
    if (std::memcmp(out->data,ref->data,ggml_nbytes(out))) {
        for (int j=0; j<width*total; ++j) {
            auto * expected=static_cast<float *>(ref->data)+j;
            auto * actual=static_cast<float *>(out->data)+j;
            if (std::memcmp(expected,actual,4)) {
                std::fprintf(stderr,"Convolution mismatch %dx%dx%d heads=%d workers=%d j=%d: %.10g != %.10g\n",
                             width,tokens,seqs,heads,workers,j,*expected,*actual);
                break;
            }
        }
        std::exit(2);
    }
    if (bench) {
        const int reps=std::max(3,256/tokens);
        const auto old=time_it(baseline,reps), fast=time_it(optimized,reps);
        std::printf("K=%d conv heads=%d tokens=%d workers=%d %.4f -> %.4f ms (%.2fx)\n",
                     width,heads,tokens,workers,old,fast,old/fast);
        std::fflush(stdout);
    }
    ggml_threadpool_free(pool);
    ggml_free(ctx);
}

static void check_conv(bool bench) {
    for (int n : {1,2,3,4,7,31}) for (int h : {0,1,3}) {
        check_conv_graph(72,n,1,h,1,false);
        check_conv_graph(120,n,3,h,3,false);
    }
    check_conv_graph(1024,13,2,8,3,false);
    check_conv_graph(2304,15,1,0,3,false);
    std::puts("Inkling four-tap convolution matches ggml including history, dynamic taps and multiple sequences.");
    if (bench) for (int n : {1,32,128}) for (int h : {0,8})
        check_conv_graph(h ? 1024 : 2304,n,1,h,8,true);
}
