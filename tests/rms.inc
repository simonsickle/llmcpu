static void check_rms(bool bench) {
    int certified=0, total=0;
    std::mt19937 samples(45670139);
    auto sample=[&] { return float(int(samples()%2000001)-1000000)/428337.f; };
    for (int n : {32,64,96,128,256,512,2048,2304,4608,5120,8192,65536}) {
        std::vector<float> x(n);
        for (int trial=0; trial<192; ++trial) {
            double sum=0;
            for (float & value : x) {
                value=sample();
                if (trial%3) value=std::ldexp(value,int(samples()%101)-50);
                sum+=double(value*value);
            }
            const float ref=float(sum/n);
            float y;
            if (llmcpu_rms_mean(x.data(),n,y)) {
                ++certified;
                if (std::memcmp(&y,&ref,4)) std::exit(2);
            }
            ++total;
        }
        // A quarter of the squared values round to 1 + 2^-22. Their
        // mean is exactly the midpoint between adjacent binary32 values.
        std::fill(x.begin(),x.end(),1.f);
        std::fill(x.begin(),x.begin()+n/4,0x1.000002p0f);
        float y;
        if (llmcpu_rms_mean(x.data(),n,y)) std::exit(2);
        std::fill(x.begin(),x.end(),0.f);
        if (llmcpu_rms_mean(x.data(),n,y)) std::exit(2);
        x[1]=std::numeric_limits<float>::infinity();
        if (llmcpu_rms_mean(x.data(),n,y)) std::exit(2);
        x[1]=std::numeric_limits<float>::quiet_NaN();
        if (llmcpu_rms_mean(x.data(),n,y)) std::exit(2);
    }
    if (certified<total*99/100) std::exit(2);
    std::printf("RMS interval certified %d/%d random means, with all rounding midpoints sent to the original sum.\n",certified,total);
    for (int width : {32,128,2048,2304,5120}) for (int h : {1,5}) {
        const int n=17, batches=2;
        auto * ctx=ggml_init({32u<<20,nullptr,false});
        auto * padded=ggml_new_tensor_4d(ctx,GGML_TYPE_F32,width+3,h,n,batches);
        auto * x=ggml_view_4d(ctx,padded,width,h,n,batches,padded->nb[1],padded->nb[2],padded->nb[3],4);
        auto * weight=ggml_new_tensor_4d(ctx,GGML_TYPE_F32,width,1,1,batches);
        for (auto * t : {padded,weight}) {
            auto * a=static_cast<float *>(t->data);
            for (int64_t j=0; j<ggml_nelements(t); ++j) a[j]=sample();
        }
        auto * midpoint=static_cast<float *>(x->data);
        std::fill(midpoint,midpoint+width,1.f);
        std::fill(midpoint,midpoint+width/4,0x1.000002p0f);
        std::fill(midpoint+width+3,midpoint+2*width+3,-0.f);
        auto * norm=ggml_rms_norm(ctx,x,1e-6f);
        auto * mul=ggml_mul(ctx,norm,weight);
        auto * out=ggml_dup_tensor(ctx,norm);
        for (bool fused : {false,true}) {
            auto * ref=fused ? mul : norm;
            ggml_compute_params p{};
            auto original=[&] {
                p.nth=1;
                p.ith=0;
                p.use_ref=true;
                if (fused) ggml_compute_forward_rms_norm_mul_fused(&p,norm,mul);
                else ggml_compute_forward_rms_norm(&p,norm);
            };
            auto candidate=[&](int threads, bool fast) {
                p.use_ref=false;
                p.nth=threads;
                for (p.ith=0; p.ith<threads; ++p.ith)
                    if (!llmcpu_rms_rows(&p,x,fused ? weight : nullptr,out,1e-6f,fast)) std::exit(2);
            };
            original();
            for (int threads : {1,3,8,24}) for (bool fast : {false,true}) {
                std::memset(out->data,0x7f,ggml_nbytes(out));
                candidate(threads,fast);
                if (std::memcmp(ref->data,out->data,ggml_nbytes(ref))) {
                    std::fprintf(stderr,"RMS mismatch width=%d h=%d threads=%d fused=%d fast=%d\n",width,h,threads,int(fused),int(fast));
                    std::exit(2);
                }
            }
            if (bench && h==1) {
                const int reps=50000/width+2;
                const auto a=time_it(original,reps), b=time_it([&] { candidate(1,true); },reps);
                std::printf("K=%d RMS %s %.4f -> %.4f ms (%.2fx)\n",width,fused?"weighted":"plain",a,b,a/b);
            }
        }
        ggml_free(ctx);
    }
    std::puts("RMS normalization matches ggml with padded rows, broadcast weights, zero inputs and 4 worker counts.");
}
