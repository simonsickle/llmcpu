// Compare the complete graph, including softmax, output strides and the
// query views consumed by the loop controller. No reference approximation.
static void check_depth_graph(int k, int d, int q, int tokens, int threads, bool bench, bool planes) {
    auto * ctx=ggml_init({64u<<20,nullptr,false});
    if (!ctx) std::exit(2);
    ggml_tensor * states[8]{}, * stack=nullptr;
    auto fill=[](ggml_tensor * t) {
        auto * x=static_cast<float *>(t->data);
        for (int64_t j=0; j<ggml_nelements(t); ++j)
            x[j]=float(int(rng()%38333)-19166)/11951.f;
    };
    for (int i=0; i<d; ++i) {
        states[i]=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,k,1,tokens);
        fill(states[i]);
        stack=i ? ggml_concat(ctx,stack,states[i],1) : states[i];
    }
    auto * query=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,k,q);
    fill(query);
    auto * repeated=tokens == 1 ? query : ggml_repeat(ctx,query,
                         ggml_new_tensor_3d(ctx,GGML_TYPE_F32,k,q,tokens));
    const float scale=1.f/std::sqrt(float(k));
    auto * logits=ggml_mul_mat(ctx,stack,repeated);
    auto * weights=ggml_soft_max_ext(ctx,logits,nullptr,scale,0.f);
    auto * ref=ggml_mul_mat(ctx,weights,ggml_cont(ctx,ggml_transpose(ctx,stack)));
    auto * out=llmcpu_depth_mix(ctx,states,d,query,scale,planes);
    if (!out || !ggml_are_same_shape(ref,out) ||
        llmcpu_depth_mix(ctx,states,9,query,scale) ||
        llmcpu_depth_mix(ctx,states,0,query,scale)) std::exit(2);
    auto * reference=ggml_new_graph_custom(ctx,128,false);
    auto * candidate=ggml_new_graph_custom(ctx,128,false);
    for (int i=0; i<q; ++i) ggml_build_forward_expand(reference,llmcpu_depth_column(ctx,ref,i));
    ggml_tensor * cols[4];
    for (int i=0; i<q; ++i) {
        cols[i]=llmcpu_depth_column(ctx,out,i);
        if (!ggml_is_contiguous(cols[i]) || (planes && q>1 && cols[i]->op!=GGML_OP_VIEW)) std::exit(2);
        ggml_build_forward_expand(candidate,cols[i]);
    }
    auto params=ggml_threadpool_params_default(threads);
    auto * pool=ggml_threadpool_new(&params);
    auto a=ggml_graph_plan(reference,threads,pool);
    auto b=ggml_graph_plan(candidate,threads,pool);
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
    for (int j=0; j<k*tokens; ++j) for (int i=0; i<q; ++i) {
        auto * expected=static_cast<float *>(ref->data)+j*q+i;
        auto * actual=static_cast<float *>(cols[i]->data)+j;
        auto * raw=static_cast<char *>(out->data)+i*out->nb[0]+(j%k)*out->nb[1]+(j/k)*out->nb[2];
        if (std::memcmp(expected,actual,sizeof(float)) || std::memcmp(raw,expected,sizeof(float))) {
            std::fprintf(stderr,"Depth mix mismatch k=%d d=%d q=%d tokens=%d threads=%d pos=%d/%d: %.10g != %.10g\n",
                         k,d,q,tokens,threads,j,i,*expected,*actual);
            std::exit(2);
        }
    }
    if (bench) {
        const int reps=std::max(2,128/tokens);
        const auto t1=time_it(baseline,reps), t2=time_it(optimized,reps);
        std::printf("K=%d depth %dx%d tokens=%d workers=%d planes=%d %.4f -> %.4f ms (%.2fx)\n",
                    k,d,q,tokens,threads,int(planes),t1,t2,t1/t2);
        std::fflush(stdout);
    }
    ggml_threadpool_free(pool);
    ggml_free(ctx);
}

static void check_depth(bool bench) {
    for (bool planes : {false,true}) {
        for (int d=1; d<=8; ++d) for (int q : {1,2,3,4}) {
            check_depth_graph(96,d,q,1,1,false,planes);
            check_depth_graph(224,d,q,5,3,false,planes);
        }
        for (int q : {1,3,4}) check_depth_graph(2304,q==4 ? 2 : 4,q,17,3,false,planes);
        if (bench) for (int n : {1,32,128}) for (int q : {1,3,4})
            check_depth_graph(2304,q==4 ? 2 : 4,q,n,8,true,planes);
    }
    std::puts("Inkling depth attention matches the full ggml graph with strided and contiguous query views.");
}
