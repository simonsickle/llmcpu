extern "C" bool llmcpu_use_f32();

static void check_sigmoid(bool full) {
    const bool ready=llmcpu_sigmoid_ready();
    alignas(64) float x[128],out[130];
    if (!ready) {
        std::puts("Guarded sigmoid disabled on this runtime. Testing scalar stream mixing.");
        return;
    }
    uint64_t total=0;
    auto check=[&](int n) {
        out[0]=out[n+1]=-17.75f;
        if (!llmcpu_sigmoid_values(n,out+1,x) || out[0]!=-17.75f || out[n+1]!=-17.75f) std::exit(2);
        for (int i=0; i<n; ++i) {
            const float ref=1.f/(1.f+expf(-x[i]));
            if (std::memcmp(&ref,out+1+i,4)) {
                std::fprintf(stderr,"Sigmoid mismatch at g=%.10g: %.10g vs %.10g\n",x[i],ref,out[1+i]);
                std::exit(2);
            }
        }
        total+=n;
    };
    for (int n : {0,1,7,15,33,127,136})
        if (llmcpu_sigmoid_values(n,out+1,x)) std::exit(2);
    for (float v : {0.f,0x1p-12f,.125f,1.f,32.f,128.f,std::numeric_limits<float>::max(),
                    std::numeric_limits<float>::infinity(),std::numeric_limits<float>::quiet_NaN()}) {
        for (int j=0; j<128; j+=2) {
            const float value=j%6==0 ? std::nextafter(v,-INFINITY) :
                              j%6==2 ? v : std::nextafter(v,INFINITY);
            x[j]=value;
            x[j+1]=-value;
        }
        for (int n=8; n<=128; n+=8) check(n);
    }
    if (full) {
        // Visit both signs interleaved, independently of the startup scan.
        for (uint32_t u=0x39800000; u<0x42000000; u+=64) {
            for (uint32_t j=0; j<64; ++j) {
                const auto word=u+j;
                std::memcpy(x+2*j,&word,4);
                x[2*j+1]=-x[2*j];
            }
            check(128);
        }
    }
    std::printf("Guarded sigmoid matched %llu scalar results including edge cases.\n",
                (unsigned long long)total);
}

static void check_hyper(bool full) {
    if (!llmcpu_use_f32()) return;
    if (full) check_sigmoid(true);
    std::mt19937 gen(14398);
    int tests=0;
    for (int width : {32,96,224,2016,2048}) for (int count : {1,3,17}) {
        auto * ctx=ggml_init({8u<<20,nullptr,false});
        ggml_compute_params params{};
        params.nth=1;
        auto * x=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,width,4,count);
        auto * g=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,width,4,count);
        for (auto t : {x,g}) {
            auto * ptr=static_cast<float *>(t->data);
            for (int64_t j=0; j<ggml_nelements(t); ++j) {
                ptr[j]=float(int(gen()%200003)-100001)/11854.f;
                if (j%137==0) ptr[j]=j%3==0 ? 0.f : -0.f;
                if (j%211==0) ptr[j]=96.f;
                if (j%223==0) ptr[j]=-112.f;
            }
        }
        auto * dst=ggml_dsv4_hc_pre_gated(ctx,x,g,.25f);
        auto * src=static_cast<float *>(dst->data);
        ggml_compute_forward_dsv4_hc_pre(&params,dst);
        std::vector<float> ref(src,src+width*count);
        std::vector<float> out(ref.size()+2,-3.125f);
        dst->data=out.data()+1;
        for (int mode=1; mode<=(full ? 2 : 1); ++mode) for (int nt : {1,3,8,24}) {
            std::fill(out.begin()+1,out.end()-1,-27.f);
            params.nth=nt;
            for (int j=nt-1; j>=0; --j) {
                params.ith=j;
                if (!llmcpu_mix_streams(&params,dst,mode)) {
                    std::fprintf(stderr,"No stream dispatch for %d x %d, mode %d\n",width,count,mode);
                    std::exit(2);
                }
            }
            if (out.front()!=-3.125f || out.back()!=-3.125f) std::exit(2);
            if (std::memcmp(out.data()+1,ref.data(),ref.size()*4)) {
                std::fprintf(stderr,"Hyper stream mismatch at %d x %d, %d workers, mode %d\n",width,count,nt,mode);
                std::exit(2);
            }
            ++tests;
        }
        params.use_ref=true;
        if (llmcpu_mix_streams(&params,dst,1)) std::exit(2);
        params.use_ref=false;
        ggml_set_op_params_i32(dst,1,0);
        if (llmcpu_mix_streams(&params,dst,1)) std::exit(2);
        ggml_free(ctx);
    }
    std::printf("Four-stream hyper-connections matched ggml in %d input and worker combinations.\n",tests);
}
