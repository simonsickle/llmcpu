extern "C" bool llmcpu_use_f32();

// Compare each fusion level to the pinned graph (including quantized
// single-token replay ordering). Check the entire FP32 output, not argmax.
static void check_controller_graph(int width, int n, int workers, bool stable, bool bench, bool indexed=false) {
    auto * ctx = ggml_init({32u<<20,nullptr,false});
    auto * weights = ggml_init({2*ggml_tensor_overhead(),nullptr,true});
    auto * w0 = ggml_new_tensor_2d(weights,GGML_TYPE_F32,64,width);
    auto * w1 = ggml_new_tensor_2d(weights,GGML_TYPE_F32,64,width);
    auto * buffer = ggml_backend_alloc_ctx_tensors_from_buft(weights,ggml_backend_cpu_buffer_type());
    auto * x = ggml_new_tensor_2d(ctx,GGML_TYPE_F32,64,n);
    auto * cur = ggml_new_tensor_2d(ctx,GGML_TYPE_F32,width,n);
    auto * msg = ggml_new_tensor_2d(ctx,GGML_TYPE_F32,width,n);
    for (auto * t : {w0,w1,x,cur,msg}) {
        auto * v = static_cast<float *>(t->data);
        for (int64_t i=0; i<ggml_nelements(t); ++i) {
            const float r = float(int(rng()%399971)-199985)/86739.f;
            v[i] = t == w0 || t == w1 ? ggml_bf16_to_fp32(ggml_fp32_to_bf16(r/11)) : r;
            if (i%47 == 0) v[i] = -0.f;
        }
    }
    auto * gain = ggml_mul_mat(ctx,w0,x);
    auto * forget = ggml_mul_mat(ctx,w1,x);
    auto * ref = ggml_add(ctx,ggml_sub(ctx,cur,ggml_mul(ctx,ggml_tanh(ctx,forget),cur)),
                         ggml_mul(ctx,ggml_tanh(ctx,gain),msg));
    auto * reference = ggml_new_graph_custom(ctx,64,false);
    ggml_build_forward_expand(reference,ref);
    if (llmcpu_controller(ctx,cur,msg,gain,forget,0) ||
        llmcpu_controller(ctx,cur,msg,cur,forget,2) ||
        llmcpu_controller(ctx,cur,msg,ggml_mul_mat(ctx,w0,ggml_dup(ctx,x)),forget,2) ||
        llmcpu_controller(ctx,cur,msg,ggml_mul_mat_ext(ctx,w0,x,ggml_new_f32(ctx,1.f),nullptr),forget,3) ||
        llmcpu_controller(ctx,cur,ggml_new_tensor_1d(ctx,GGML_TYPE_F32,3),gain,forget,1)) std::exit(2);
    auto params = ggml_threadpool_params_default(workers);
    auto * pool = ggml_threadpool_new(&params);
    auto plan = ggml_graph_plan(reference,workers,pool);
    std::vector<uint8_t> scratch(plan.work_size);
    plan.work_data = scratch.data();
    if (stable) llmcpu_set_verify({509,n,15});
    auto baseline = [&] {
        if (ggml_graph_compute(reference,&plan)!=GGML_STATUS_SUCCESS) std::exit(2);
    };
    baseline();
    const int reps = std::max(3,384/n);
    const double t0 = bench ? time_it(baseline,reps) : 0.;
    // Mode 1 keeps the graph's original batched projections. Modes 2/3
    // replay a single-column dot for every verified token, including when
    // the stock dispatcher would select a different batched reduction.
    auto * replay = ref;
    if (stable && !llmcpu_use_f32()) {
        auto * columns = ggml_reshape_3d(ctx,x,64,1,n);
        auto project = [&](ggml_tensor * w) {
            return ggml_reshape_2d(ctx,ggml_mul_mat(ctx,w,columns),width,n);
        };
        replay = ggml_add(ctx,ggml_sub(ctx,cur,ggml_mul(ctx,ggml_tanh(ctx,project(w1)),cur)),
                          ggml_mul(ctx,ggml_tanh(ctx,project(w0)),msg));
        auto * graph = ggml_new_graph_custom(ctx,64,false);
        ggml_build_forward_expand(graph,replay);
        if (ggml_graph_compute_with_ctx(ctx,graph,1)!=GGML_STATUS_SUCCESS) std::exit(2);
    }
    llmcpu::UpperBank bank;
    for (int mode : {1,2,3}) {
        if (mode == 3 && (!bank.add(w0) || !bank.add(w1))) std::exit(2);
        auto * out = llmcpu_controller(ctx,cur,msg,gain,forget,mode,indexed);
        if (!out || !ggml_are_same_shape(out,ref)) std::exit(2);
        auto * candidate = ggml_new_graph_custom(ctx,64,false);
        ggml_build_forward_expand(candidate,out);
        auto p = ggml_graph_plan(candidate,workers,pool);
        std::vector<uint8_t> work(p.work_size);
        p.work_data = work.data();
        auto optimized = [&] {
            if (ggml_graph_compute(candidate,&p)!=GGML_STATUS_SUCCESS) std::exit(2);
        };
        optimized();
        const float * a = static_cast<const float *>((mode == 1 ? ref : replay)->data);
        const float * b = static_cast<const float *>(out->data);
        for (int i=0; i<width*n; ++i) {
            if (std::memcmp(a+i,b+i,4)) {
                std::fprintf(stderr,"Controller mismatch mode=%d width=%d n=%d workers=%d stable=%d i=%d %.10g != %.10g\n",
                             mode,width,n,workers,int(stable),i,a[i],b[i]);
                std::exit(2);
            }
        }
        if (bench) {
            const auto t = time_it(optimized,reps);
            std::printf("Controller mode=%d n=%d workers=%d stable=%d indexed=%d %.5f -> %.5f ms (%.2fx)\n",
                        mode,n,workers,int(stable),int(indexed),t0,t,t0/t);
            std::fflush(stdout);
        }
    }
    llmcpu_set_verify({});
    ggml_threadpool_free(pool);
    ggml_backend_buffer_free(buffer);
    ggml_free(weights);
    ggml_free(ctx);
}

static void check_pair_graph(int width, int tokens, int workers, bool bench) {
    auto * ctx = ggml_init({32u<<20,nullptr,false});
    auto * x = ggml_new_tensor_2d(ctx,GGML_TYPE_F32,width,tokens);
    auto * padded = ggml_new_tensor_2d(ctx,GGML_TYPE_F32,width+5,tokens);
    auto * y = ggml_view_2d(ctx,padded,width,tokens,padded->nb[1],8);
    for (auto * t : {x,padded}) {
        auto * p = static_cast<float *>(t->data);
        for (int i=0; i<ggml_nelements(t); ++i)
            p[i] = float(int(rng()%2000001)-1000000)/428337.f;
    }
    auto * a = static_cast<float *>(x->data);
    std::fill(a,a+width,1.f);
    std::fill(a,a+width/4,0x1.000002p0f);
    auto * b = static_cast<float *>(y->data);
    std::fill(b,b+width,-0.f);
    auto * cat = ggml_concat(ctx,ggml_reshape_3d(ctx,x,width,1,tokens),
                             ggml_reshape_3d(ctx,ggml_cont(ctx,y),width,1,tokens),1);
    auto * ref = ggml_reshape_2d(ctx,ggml_rms_norm(ctx,cat,1e-6f),2*width,tokens);
    auto * out = llmcpu_rms_pair(ctx,x,y);
    if (!out || !ggml_are_same_shape(ref,out) || llmcpu_rms_pair(ctx,padded,y) ||
        llmcpu_rms_pair(ctx,padded,padded) || llmcpu_rms_pair(ctx,nullptr,x) ||
        llmcpu_rms_pair(ctx,x,ggml_new_tensor_2d(ctx,GGML_TYPE_F16,width,tokens))) std::exit(2);
    auto params = ggml_threadpool_params_default(workers);
    auto * pool = ggml_threadpool_new(&params);
    auto run = [&](ggml_tensor * t) {
        auto * gf = ggml_new_graph_custom(ctx,32,false);
        ggml_build_forward_expand(gf,t);
        auto plan = ggml_graph_plan(gf,workers,pool);
        std::vector<uint8_t> buf(plan.work_size);
        plan.work_data=buf.data();
        auto once = [&] { if (ggml_graph_compute(gf,&plan)!=GGML_STATUS_SUCCESS) std::exit(2); };
        once();
        return bench ? time_it(once,std::max(4,1024/tokens)) : 0.;
    };
    const auto original = run(ref);
    const auto candidate = run(out);
    if (std::memcmp(ref->data,out->data,ggml_nbytes(ref))) {
        std::fprintf(stderr,"Paired RMS mismatch width=%d tokens=%d threads=%d\n",width,tokens,workers);
        std::exit(2);
    }
    if (bench) {
        std::printf("Paired RMS tokens=%d workers=%d %.5f -> %.5f ms (%.2fx)\n",
                    tokens,workers,original,candidate,original/candidate);
    }
    ggml_threadpool_free(pool);
    ggml_free(ctx);
}

static void check_controller(bool bench) {
    for (int n : {1,2,3,4,17,32,128}) {
        check_pair_graph(32,n,1,false);
        check_pair_graph(160,n,3,false);
        check_pair_graph(2304,n,8,bench);
    }
    std::puts("Paired RMS matches the full ggml graph for padded rows and midpoint ties.");
    for (int n : {1,2,3,4,7,17,64}) {
        check_controller_graph(32,n,1,false,false);
        check_controller_graph(160,n,3,false,false);
        check_controller_graph(2304,n,8,false,false);
        if (n>1) check_controller_graph(2304,n,3,true,false);
    }
    std::puts("Inkling controller matches all three fusion modes including short-weight and replay reductions.");
    if (bench) {
        for (int n : {1,2,8,32,128}) check_controller_graph(2304,n,8,false,true);
        check_controller_graph(2304,32,8,true,true);
    }
}

static void check_gate(bool full) {
    const bool ready=llmcpu_gate_ready();
    alignas(64) float x[128], ref[128], out[130];
    uint64_t total=0;
    auto check=[&](int n) {
        out[0]=out[n+1]=-123.75f;
        for (int i=0; i<n; ++i) ref[i]=tanhf(x[i]);
        llmcpu_gate_values(n,out+1,x);
        if (out[0]!=-123.75f || out[n+1]!=-123.75f) std::exit(2);
        if (std::memcmp(ref,out+1,4*n)) {
            for (int i=0; i<n; ++i) if (std::memcmp(ref+i,out+i+1,4)) {
                std::fprintf(stderr,"Gate mismatch at x=%.10g, %.10g vs %.10g\n",x[i],ref[i],out[1+i]);
                std::exit(2);
            }
        }
        total+=n;
    };
    std::mt19937 samples(481791);
    for (int n=1; n<=128; ++n) {
        for (int i=0; i<n; ++i) x[i]=float(int(samples()%200001)-100000)/30871.f;
        check(n);
    }
    for (float v : {0.f,0x1p-12f,.9f,1.f,10.f,std::numeric_limits<float>::max(),
                    std::numeric_limits<float>::infinity(),std::numeric_limits<float>::quiet_NaN()}) {
        for (int j=0; j<128; j+=2) {
            const float value=j%6==0 ? std::nextafter(v,-INFINITY) :
                              j%6==2 ? v : std::nextafter(v,INFINITY);
            x[j]=value;
            x[j+1]=-value;
        }
        check(128);
    }
    if (full) {
        // Independent pass through the actual gather, mask and fallback.
        // Always issue both signs even if the first one mismatches.
        for (uint32_t u=0x39800000; u<0x41200000; u+=64) {
            for (uint32_t j=0; j<64; ++j) {
                const uint32_t word=u+j;
                std::memcpy(x+2*j,&word,4);
                x[2*j+1]=-x[2*j];
            }
            check(128);
        }
    }
    std::printf("Gate %s path matched all %llu scalar values including interval boundaries.\n",
                ready ? "indexed" : "fallback",(unsigned long long)total);
    for (int n : {1,3,17,64}) check_controller_graph(2304,n,3,false,false,true);
    check_controller_graph(2304,7,3,true,false,true);
}
