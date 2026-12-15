// Exercise the real graph, work queue, activation conversion, and worker
// barriers at representative dense layer shapes. No model files are needed.
// The caller selects an affinity mask with one bit per physical core.
static int matrix_probe(int argc, char ** argv) {
    if (argc != 7) return 2;
    const bool expert = !std::strcmp(argv[1],"--expert-probe");
    const bool four = !std::strcmp(argv[2],"q4");
    const bool five = expert && !std::strcmp(argv[2],"q5");
    const bool eight = !std::strcmp(argv[2],"q8");
    const bool q40 = !expert && !std::strcmp(argv[2],"q4_0");
    const bool q50 = !expert && !std::strcmp(argv[2],"q5_0");
    if (!four && !five && !eight && !q40 && !q50 && (expert || std::strcmp(argv[2],"q6"))) return 2;
    const int k=std::atoi(argv[3]), n=std::atoi(argv[4]), repeat=std::atoi(argv[5]);
    const uint64_t mask=std::strtoull(argv[6],nullptr,0);
    if (n<1 || n>1024 || repeat<1 || repeat>100 || !mask) return 2;
    // The expert test always has one token and eight selected slots.
    // n=1 shares one activation across slots. n=8 supplies a different
    // input for each. Keep the rotating set larger than the shared L3.
    const int m=expert ? (four ? (k==2048 ? 512 : k==512 ? 2048 : k==2304 ? 2304 : 0)
                               : k==1152 ? 2304 : 0) :
                q40 || q50 ? (k==576 ? 1536 : k==1536 ? 576 : k==4096 ? 1536 : k==8960 ? 1536 : 0) :
                eight ? (k==256 ? 8192 : k==512 ? 2048 : k==1024 ? 3072 :
                         k==2048 ? 12288 : k==2880 ? 4096 : k==3072 ? 1024 :
                         k==4096 ? 2048 : k==8192 ? 260 : 0) :
                         k==5120 ? 10240 : k==17408 ? 5120 : 0;
    if (!m || (expert && n!=1 && n!=8)) return 2;
    const int experts = expert ? (four && k!=2304 ? 128 : 32) : 1;
    const int outputs = expert ? 8 : n;
    const auto type=four ? GGML_TYPE_Q4_K : q40 ? GGML_TYPE_Q4_0 : (q50 || five) ? GGML_TYPE_Q5_0 :
                    eight ? GGML_TYPE_Q8_0 : GGML_TYPE_Q6_K;
    ggml_cpu_init();
    auto wc=ggml_init({ggml_tensor_overhead()*2,nullptr,true});
    auto * w=ggml_new_tensor_3d(wc,type,k,m,experts);
    auto buf=ggml_backend_alloc_ctx_tensors_from_buft(wc, four ? ggml_backend_cpu_repack_buffer_type()
                                                              : ggml_backend_cpu_buffer_type());
    const size_t count=size_t(k/ggml_blck_size(type))*m*experts;
    {
        const size_t size=ggml_type_size(type);
        std::vector<unsigned char> bytes(count*size);
        std::mt19937 g(31);
        for (size_t i=0; i+4<=bytes.size(); i+=4) {
            const uint32_t bits=uint32_t(g());
            std::memcpy(bytes.data()+i,&bits,4);
        }
        for (size_t i=0; i<count; ++i) {
            auto * block=bytes.data()+i*size;
            const uint16_t d=uint16_t(0x0900+g()%0x1000);
            std::memcpy(block+(type==GGML_TYPE_Q6_K ? offsetof(block_q6_K,d) : 0),&d,2);
            if (four) {
                const uint16_t dmin=uint16_t(0x1200+g()%0x800);
                std::memcpy(block+2,&dmin,2);
            }
        }
        ggml_backend_tensor_set(w,bytes.data(),0,bytes.size());
    }
    const size_t memory=(2u<<20)+sizeof(float)*(n*k+outputs*m);
    auto * ctx=ggml_init({memory,nullptr,false});
    auto * x=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,k,n);
    std::mt19937 gen(71);
    for (int j=0; j<n*k; ++j) static_cast<float *>(x->data)[j]=float(int(gen()%4096)-2048)/3777.f;
    auto * ids=expert ? ggml_new_tensor_1d(ctx,GGML_TYPE_I32,8) : nullptr;
    auto * y=expert ? ggml_mul_mat_id(ctx,w,x,ids) : ggml_mul_mat(ctx,w,x);
    auto graph=ggml_new_graph_custom(ctx,8,false);
    ggml_build_forward_expand(graph,y);
    int nth=0;
    for (int i=0; i<64; ++i) nth+=int((mask>>i)&1);
    auto opts=ggml_threadpool_params_default(nth);
    for (int i=0; i<64; ++i) opts.cpumask[i]=bool((mask>>i)&1);
    opts.strict_cpu=true;
    opts.poll=0;
    auto pool=ggml_threadpool_new(&opts);
    auto plan=ggml_graph_plan(graph,nth,pool);
    std::vector<uint8_t> work(plan.work_size+63);
    plan.work_data=reinterpret_cast<uint8_t *>((uintptr_t(work.data())+63)&~uintptr_t(63));
    auto run=[&] {
        if (ggml_graph_compute(graph,&plan)!=GGML_STATUS_SUCCESS) std::exit(2);
    };
    auto select=[&](int sample) {
        if (!expert) return;
        for (int j=0; j<8; ++j)
            static_cast<int32_t *>(ids->data)[j] = sample<0 && j%3==0 ? -1 :
                    (((sample<0 ? 1 : sample)*8+j)*17+5)%experts;
    };
    const size_t elements=size_t(m)*outputs;
    std::vector<float> expected(elements);
    auto verify=[&](int sample) {
        // Independently quantize all eight input slots and invoke the
        // unmodified single-vector routines. Include inactive expert IDs.
        select(sample);
        std::fill_n(static_cast<float *>(y->data), elements, 123.0f);
        run();
        const auto qty = four ? GGML_TYPE_Q8_K : GGML_TYPE_Q8_0;
        std::vector<uint8_t> input(ggml_row_size(qty,k));
        for (int j=0; j<8; ++j) {
            const int id=static_cast<int32_t *>(ids->data)[j];
            auto * score=expected.data()+j*m;
            if (id < 0) {
                std::fill_n(score,m,0.f);
                continue;
            }
            const auto * rows=static_cast<const char *>(w->data)+id*w->nb[2];
            ggml_get_type_traits_cpu(qty)->from_float(static_cast<const float *>(x->data)+(j%n)*k,input.data(),k);
            if (four) stock_q4k(k,score,m,rows,input.data(),1,m);
            else for (int row=0;row<m;++row)
                (five ? stock_q5 : stock_q8)(k,score+row,0,rows+row*w->nb[1],0,input.data(),0,1);
        }
        compare("single-token experts",k,expected,std::vector<float>(
                static_cast<float *>(y->data),static_cast<float *>(y->data)+elements));
    };
    if (expert) {
        verify(-1);
        verify(0);
    } else if (q40 || q50) {
        // Read the same mapped rows independently, including GGML's
        // activation conversion. Also cover widths outside the tile limit.
        std::vector<block_q8_0> input(k/32);
        const auto quantize=ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
        const auto dot=q50 ? stock_q5 : ggml_get_type_traits_cpu(type)->vec_dot;
        for (int j=0; j<n; ++j) {
            quantize(static_cast<const float *>(x->data)+j*k,input.data(),k);
            for (int r=0; r<m; ++r)
                dot(k,expected.data()+j*m+r,0,static_cast<const char *>(w->data)+r*w->nb[1],0,input.data(),0,1);
        }
        run();
        compare("Q4_0/Q5_0 dense graph",k,expected,std::vector<float>(
                static_cast<float *>(y->data),static_cast<float *>(y->data)+elements));
    } else {
        run();
        if (eight && n==1) {
            std::vector<block_q8_0> input(k/32);
            ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float(static_cast<const float *>(x->data),input.data(),k);
            for (int i=0; i<m; ++i)
                stock_q8(k,expected.data()+i,0,static_cast<const char *>(w->data)+i*w->nb[1],0,input.data(),0,1);
            if (std::memcmp(expected.data(),y->data,elements*sizeof(float))) return 1;
        } else {
            std::memcpy(expected.data(),y->data,elements*sizeof(float));
        }
    }
    for (float v : expected) if (!std::isfinite(v)) return 1;
    std::vector<double> duration;
    for (int i=0; i<repeat; ++i) {
        select(i+1);
        const auto start=std::chrono::steady_clock::now();
        run();
        duration.push_back(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count());
    }
    if (expert) { select(0); run(); }
    if (std::memcmp(expected.data(),y->data,expected.size()*sizeof(float))) return 1;
    uint64_t hash=UINT64_C(14695981039346656037);
    const auto * bytes=static_cast<const uint8_t *>(y->data);
    for (int route=0; route<(expert ? experts/8 : 1); ++route) {
        if (route) { select(route); run(); }
        for (size_t i=0; i<expected.size()*sizeof(float); ++i) hash=(hash^bytes[i])*UINT64_C(1099511628211);
    }
    std::printf("{\"type\":\"%s\",\"k\":%d,\"m\":%d,\"n\":%d,\"workers\":%d,\"hash\":\"%016llx\",\"ms\":[",
                argv[2],k,m,n,nth,(unsigned long long)hash);
    for (int i=0; i<repeat; ++i) std::printf("%s%.6f",i ? "," : "",duration[i]);
    std::puts("]}");
    ggml_threadpool_free(pool);
    ggml_free(ctx);
    ggml_backend_buffer_free(buf);
    ggml_free(wc);
    return 0;
}
