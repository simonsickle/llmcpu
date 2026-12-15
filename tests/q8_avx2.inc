// Detect the linked b13171 convention independently of the dispatcher.
static bool q8_signed_reference() {
    block_q8_0 w{},x{};
    w.d=x.d=0x3c00;
    w.qs[0]=-1;
    x.qs[0]=-128;
    float y=0;
    stock_q8(32,&y,0,&w,0,&x,0,1);
    return y==128.f;
}

// Run in fresh processes for each combination of the two switches.
static void check_q8_avx2() {
    if (llmcpu_vnni()) {
        std::fprintf(stderr,"Set LLMCPU_VNNI=0 to exercise the AVX2 Q8_0 paths.\n");
        std::exit(2);
    }
    const char * stock=std::getenv("LLMCPU_STOCK");
    const bool enabled=(!stock || std::strcmp(stock,"1")) &&
                       !std::getenv("LLMCPU_NO_PAIRS") && !std::getenv("LLMCPU_NO_SGEMM");
    const auto active=[&](const char * name) {
        const char * value=std::getenv(name);
        return enabled && (!value || !std::strcmp(value,"1"));
    };
    const bool one=active("LLMCPU_Q8_ONE_AVX2"), prompt=active("LLMCPU_Q8_PROMPT_AVX2");
    constexpr auto q=GGML_TYPE_Q8_0;
    static_assert(sizeof(block_q8_0)==34 && offsetof(block_q8_0,qs)==2);
    ggml_compute_params p{};
    p.nth=1;
    {
        std::vector<block_q8_0> w(16*257), x(4*257);
        std::vector<float> out(4*16,-333.f);
        auto reject=[&](int m, int n, int k, int lda, int ldb, int ldc, const void * packed=nullptr) {
            if (llmcpu_dense_packed(&p,m,n,k,w.data(),lda,x.data(),ldb,out.data(),ldc,
                                    q,q,GGML_TYPE_F32,packed) ||
                std::any_of(out.begin(),out.end(),[](float v){return v!=-333.f;})) {
                std::fprintf(stderr,"Unexpected AVX2 Q8_0 dispatch for m=%d n=%d k=%d\n",m,n,k);
                std::exit(2);
            }
        };
        p.use_ref=true;
        reject(16,1,16,16,16,16);
        reject(16,4,16,16,16,16);
        p.use_ref=false;
        reject(15,1,16,16,16,16);
        reject(16,1,15,15,15,16);
        reject(16,1,16,17,16,16);
        reject(16,2,16,16,16,16);
        reject(16,3,16,16,16,16);
        reject(15,4,8,8,8,16);
        reject(16,4,7,8,8,16);
        for (int n : {1,4}) {
            reject(16,n,257,257,257,16);
            reject(16,n,16,15,16,16);
            reject(16,n,16,16,15,16);
            reject(16,n,16,16,16,15);
            reject(16,n,16,16,16,16,w.data());
            p.nth=5;
            reject(16,n,16,16,16,16);
            p.nth=1;
        }
    }
    std::mt19937 gen(1374);
    auto test=[&](int k, int n, int m, int nth, bool negative_limit, bool last_only=false) {
        const int lda=n==1 ? k : k+1, ldb=k+3, ldc=m+7;
        std::vector<block_q8_0> a((m-1)*lda+k+1), b((n-1)*ldb+k+1);
        auto * w=a.data()+1;
        auto * x=b.data()+1;
        for (auto * v : {&a,&b}) {
            for (auto & block : *v) {
                block.d=uint16_t((gen()&0x8000) | (gen()%0x7c00));
                for (auto & code : block.qs) code=int8_t(int(gen()%256)-128);
                block.qs[0]=block.qs[1]=-128;
            }
            v->back().d=1;
            v->back().qs[31]=-128;
        }
        if (!negative_limit || last_only) {
            for (auto & block : b) for (auto & code : block.qs)
                if (code==-128) code=-127;
            // Ignore stride padding, but inspect even the final byte of
            // a one- or two-column remainder before writing any scores.
            if (n>1) x[k].qs[0]=-128;
            if (last_only) b.back().qs[31]=-128;
        }
        // Exercise signed zero, exact cancellation and the PSIGNB -128 corner.
        x[0].d=x[1].d=0x3c00;
        for (int i=0; i<k; ++i) {
            w[i].d=i%2 ? 0x8000 : 0;
            auto & cancel=w[lda+i];
            cancel.d=i%2 ? 0xbc00 : 0x3c00;
            std::fill_n(cancel.qs,32,0);
            if (i<2) cancel.qs[0]=cancel.qs[1]=-128;
            w[2*lda+i]=cancel;
            w[2*lda+i].d=i ? 0 : 0x7bff;
        }
        const bool expected=(n==1 ? one : prompt) && (!negative_limit || !q8_signed_reference());
        std::vector<float> result(n*ldc+2,-59.f), ref=result;
        p.nth=nth;
        for (p.ith=0; p.ith<p.nth; ++p.ith) {
            if (llmcpu_dense(&p,m,n,k,w,lda,x,ldb,result.data()+1,ldc,q,q,GGML_TYPE_F32)!=expected) {
                std::fprintf(stderr,"Incorrect AVX2 Q8_0 dispatch for m=%d n=%d k=%d\n",m,n,k);
                std::exit(2);
            }
        }
        if (expected) {
            for (int t=0; t<n; ++t) for (int r=0; r<m; ++r)
                stock_q8(k*32,ref.data()+1+t*ldc+r,0,w+r*lda,0,x+t*ldb,0,1);
#ifdef LLMCPU_SGEMM
            std::vector<float> base(result.size(),-59.f);
            p.nth=1;
            p.ith=0;
            if (llamafile_sgemm(&p,m,n,k,w,lda,x,ldb,base.data()+1,ldc,q,q,GGML_TYPE_F32)!=(n>1))
                std::exit(2);
            if (n>1) compare("AVX2 Q8_0 llamafile",k,base,result);
#endif
        }
        compare("AVX2 Q8_0",k,ref,result);
    };
    for (bool edge : {false,true}) {
        for (int k : {16,31,32,33,90,96,256}) for (int nth : {1,3,13}) test(k,1,52,nth,edge);
        for (int k : {8,32,90,96,97,128,129,256})
            for (int n : {4,5,6,7,8,9,10,11,12,13,14,15,16,17,35,64})
                test(k,n,n==17 ? 263 : n==16 ? 128 : 37,n==17 ? 1 : 3,edge);
    }
    for (int n : {9,10}) test(32,n,37,3,true,true);
    std::printf("AVX2 Q8_0 checks passed. GEMV %s, prompt %s.\n",
                one ? "exact" : "disabled",prompt ? "exact" : "disabled");
}

// Simulate unequal claims after GGML sets its shared counter to nth.
// The first worker consumes all remaining work before the others start.
static void check_q8_one() {
    using Plan=llmcpu::Q8RowPlan;
    for (auto * invalid : {"", "0", "16", "33", "128k", "-32", "4097", "999999999999"})
        if (Plan::parse_grain(invalid)) std::exit(2);
    if (Plan::parse_grain("128")!=128 || Plan::parse_grain("96")!=96) std::exit(2);
    for (int step : {4,8}) for (int nth : {1,2,3,7,16,127}) for (int grain : {0,32,40,96,128,4096}) {
        for (int m : {4*nth,4*nth+4,2*nth*grain-4,2*nth*grain,2*nth*grain+4,151936,INT32_MAX-3}) {
            if (m<4*nth) continue;
            const Plan plan(m,nth,step,grain);
            const bool queued=grain && nth>1 && m>=2*nth*grain;
            if (plan.jobs%nth || (plan.jobs>nth)!=queued || plan.jobs>INT32_MAX-nth) std::exit(2);
            int next=0;
            for (int j=0; j<plan.jobs; ++j) {
                if (plan.jobs>100000 && j==3) {
                    j=plan.jobs-3;
                    next=plan[j-1].first+plan[j-1].rows;
                }
                const auto r=plan[j];
                if (r.first!=next || r.rows%4 || r.rows<4 ||
                    (queued && (r.first%step || r.rows<16 || r.rows>grain))) std::exit(2);
                next+=r.rows;
            }
            if (next!=m) std::exit(2);
        }
    }
    auto selected=[](const char * name, bool def) {
        const auto * text=std::getenv(name);
        return text ? !std::strcmp(text,"1") : def;
    };
    const bool allowed=!selected("LLMCPU_STOCK",false) && !std::getenv("LLMCPU_NO_PAIRS") &&
        !std::getenv("LLMCPU_NO_SGEMM") && (llmcpu_vnni() || selected("LLMCPU_Q8_ONE_AVX2",true));
    const bool regular=!std::getenv("LLMCPU_NO_OFFSETS") && !std::getenv("LLMCPU_NO_GROUPS") &&
                       !std::getenv("LLMCPU_STREAM_ROWS");
    const int grain=Plan::parse_grain(std::getenv("LLMCPU_Q8_ONE_GRAIN"));
    auto opts=ggml_threadpool_params_default(1);
    auto pool=ggml_threadpool_new(&opts);
    ggml_compute_params p{};
    p.threadpool=pool;
    p.nth=3;
    std::mt19937 rng(86710);
    for (int m : {64,764,768,772,1024}) for (int k : {31,32,90}) {
        std::vector<block_q8_0> w(size_t(m)*k), x(k);
        for (auto & b:w) {
            b.d=uint16_t((rng()&0x8000)|(0x1000+rng()%0x2100));
            for (auto & v:b.qs) v=int8_t(rng());
            b.qs[0]=b.qs[1]=-128;
        }
        for (auto & b:x) {
            b.d=uint16_t(0x1400+rng()%0x1600);
            for (auto & v:b.qs) v=int8_t(int(rng()%255)-127);
            b.qs[0]=b.qs[1]=127;
        }
        w[k-1].qs[31]=-127;
        for (bool bad : {false,true}) {
            if (bad) x.back().qs[31]=-128;
            const bool active=allowed && (llmcpu_vnni() || !bad || !q8_signed_reference());
            std::vector<float> ref(m+2,-9.375f),out=ref;
            if (active) for (int i=0; i<m; ++i)
                stock_q8(k*32,ref.data()+1+i,0,w.data()+i*k,0,x.data(),0,1);
            ggml_threadpool_chunk_set(pool,p.nth);
            for (p.ith=p.nth-1; p.ith>=0; --p.ith) {
                if (llmcpu_dense(&p,m,1,k,w.data(),k,x.data(),k,out.data()+1,m,
                        GGML_TYPE_Q8_0,GGML_TYPE_Q8_0,GGML_TYPE_F32)!=active) std::exit(2);
            }
            compare("Q8_0 GEMV queue",k,ref,out);
            const bool wide=llmcpu_avx512();
            const bool eligible=active && !ggml_is_numa() && (!llmcpu_vnni() ||
                (regular && (wide || (!bad && selected("LLMCPU_Q8_ONE_VNNI",true)))));
            const Plan plan(m,p.nth,wide ? 8 : 4,eligible ? grain : 0);
            const int claims=ggml_threadpool_chunk_add(pool,0);
            if (claims!=p.nth+(plan.jobs>p.nth ? plan.jobs : 0)) std::exit(2);
        }
    }
    ggml_threadpool_free(pool);
    std::puts("Q8_0 singleton row plans, shared counter and signed-byte fallbacks passed.");
}
