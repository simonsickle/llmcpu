// Ordinary Q4_0 and Q5_0 rows use the x86 vec_dot FP32 reduction.
// Validate it independently of the existing interleaved Q4_0x8 GEMV.
template<class Block>
static void check_raw_4050() {
    constexpr bool five=sizeof(Block)==sizeof(block_q5_0);
    constexpr auto type=five ? GGML_TYPE_Q5_0 : GGML_TYPE_Q4_0;
    const auto strip=five ? llmcpu_q50raw_strip : llmcpu_q40raw_strip;
    std::mt19937 gen(430879);
    const auto enabled=[](const char * key) {
        const char * s=std::getenv(key);
        return s && !std::strcmp(s,"1");
    };
    const char * stream=std::getenv("LLMCPU_STREAM_ROWS");
    const auto flag=five ? "LLMCPU_RAW_Q50" : "LLMCPU_RAW_Q40";
    const bool active=(!std::getenv(flag) || enabled(flag)) && !enabled("LLMCPU_STOCK") &&
        !std::getenv("LLMCPU_NO_SGEMM") && !std::getenv("LLMCPU_NO_PAIRS") &&
        (!five || (!llmcpu_avx512() && !std::getenv("LLMCPU_NO_GROUPS") && !std::getenv("LLMCPU_NO_OFFSETS") &&
                   (!stream || !(std::atoi(stream)&2))));
    if ((five ? llmcpu_use_q50raw() : llmcpu_use_q40raw())!=active) std::exit(2);
    const auto dot=five ? stock_q5 : ggml_get_type_traits_cpu(type)->vec_dot;
    const auto quantize=ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
    const unsigned saved=_mm_getcsr();
    const auto fill=[&](Block & w) {
        w.d=uint16_t((gen()&0x8000)|(gen()%0x4900));
        if constexpr (five) for (auto & b : w.qh) b=uint8_t(gen());
        for (auto & q : w.qs) q=uint8_t(gen());
    };
    size_t total=0;
    for (int blocks : {4,5,6,7,9,15,16,17,18,19,32,48,64,80,128,256,513}) {
        const int k=blocks*32, pitch=blocks+1;
        const int m=16+blocks%7;
        const size_t stride=pitch*sizeof(Block);
        std::vector<Block> w(m*pitch);
        std::vector<block_q8_0> x(blocks);
        std::vector<float> ref(m+2),out(m+2);
        for (auto & b : w) fill(b);
        for (int t=0; t<4; ++t) {
            for (auto & b : x) {
                b.d=uint16_t((gen()&0x8000)|(gen()%0x4700));
                for (auto & q : b.qs) q=int8_t(t==0 ? -127 : t==1 ? 127 : t==2 ? 0 : int(gen()%255)-127);
            }
            for (int i=0; i<blocks; ++i) {
                if constexpr (five) {
                    std::memset(w[i].qh,0,sizeof(w[i].qh));
                    std::memset(w[pitch+i].qh,255,sizeof(w[i].qh));
                    auto & isolated=w[2*pitch+i];
                    std::memset(isolated.qh,0,sizeof(isolated.qh));
                    isolated.qh[(i/8)%4]=uint8_t(1u<<(i%8));
                }
                std::memset(w[i].qs,0,sizeof(w[i].qs));
                std::memset(w[pitch+i].qs,255,sizeof(w[i].qs));
            }
            auto run=[&](int width,size_t step,int rows) {
                return strip(width,reinterpret_cast<const char *>(w.data()),step,
                                            x.data(),out.data()+1,rows);
            };
            std::fill(ref.begin(),ref.end(),-37.f);
            std::fill(out.begin(),out.end(),-37.f);
            if (run(0,stride,m) || run(k-1,stride,m) || run(k,blocks*sizeof(Block)-1,m) ||
                run(k,SIZE_MAX,m) || run(k,stride,3) || run(INT32_MAX-31,stride,m)) std::exit(2);
            compare(five ? "Q5_0 raw shape guard" : "Q4_0 raw shape guard",blocks,ref,out);
            for (int idx : {0,k-1}) {
                auto & q=x[idx/32].qs[idx%32];
                const auto value=q;
                q=-128;
                if (run(k,stride,m)) std::exit(2);
                compare(five ? "Q5_0 raw signed guard" : "Q4_0 raw signed guard",blocks,ref,out);
                q=value;
            }
            for (unsigned rounding : {0u,0x2000u,0x4000u,0x6000u}) {
                _mm_setcsr(0x1f80 | rounding);
                if (run(k,stride,m)!=active) std::exit(2);
                if (active) {
                    for (int row=0; row<m; ++row)
                        dot(k,ref.data()+1+row,0,w.data()+row*pitch,0,x.data(),0,1);
                    total+=m;
                }
                _mm_setcsr(saved);
                compare(five ? "Q5_0 raw GEMV" : "Q4_0 raw GEMV",blocks,ref,out);
                std::fill(out.begin(),out.end(),-37.f);
            }
        }
    }
    // Exercise the real GGML row tickets, including the -128 fallback
    // and the separate scale pass for ggml_mul_mat_ext.
    for (int mode : {0,1,2}) {
        constexpr int blocks=35, pitch=blocks+1, m=131, width=blocks*32;
        std::vector<Block> w(m*pitch);
        std::vector<block_q8_0> x(blocks);
        std::vector<float> input(width),scale(m),ref(m+2,-17.f),out(ref);
        for (auto & b : w) fill(b);
        for (float & f : input) f=float(int(gen()%4097)-2048)/2049.f;
        quantize(input.data(),x.data(),width);
        if (mode==2) {
            x.back().qs[31]=-128;
            for (int i=0; i<m; ++i) {
                auto & last=w[i*pitch+blocks-1];
                if constexpr (five) last.qh[3]&=127;
                last.qs[15]&=15;
            }
        }
        auto * ctx=ggml_init({ggml_tensor_overhead()*8+ggml_graph_overhead_custom(16,false)*2,nullptr,true});
        if (!ctx) std::exit(2);
        auto * a=ggml_new_tensor_2d(ctx,type,width,m);
        auto * b=ggml_new_tensor_2d(ctx,mode ? GGML_TYPE_Q8_0 : GGML_TYPE_F32,width,1);
        auto * s=ggml_new_tensor_1d(ctx,GGML_TYPE_F32,m);
        a->data=w.data();
        a->nb[1]=pitch*sizeof(Block);
        a->nb[2]=a->nb[3]=m*a->nb[1];
        b->data=mode ? static_cast<void *>(x.data()) : static_cast<void *>(input.data());
        s->data=scale.data();
        for (int i=0; i<m; ++i) {
            scale[i]=float(int(gen()%1024)-512)/513.f;
            dot(width,ref.data()+1+i,0,w.data()+pitch*i,0,x.data(),0,1);
            ref[1+i]*=scale[i];
        }
        auto * y=ggml_mul_mat_ext(ctx,a,b,s,nullptr);
        auto * graph=ggml_new_graph_custom(ctx,16,false);
        y->data=out.data()+1;
        ggml_build_forward_expand(graph,y);
        for (int workers : {1,3}) {
            auto plan=ggml_graph_plan(graph,workers,nullptr);
            std::vector<uint8_t> scratch(plan.work_size+64);
            plan.work_data=reinterpret_cast<uint8_t *>((uintptr_t(scratch.data())+63)&~uintptr_t(63));
            std::fill(out.begin(),out.end(),-17.f);
            if (ggml_graph_compute(graph,&plan)!=GGML_STATUS_SUCCESS) std::exit(2);
            compare(five ? "Q5_0 raw GGML scaled" : "Q4_0 raw GGML scaled",blocks,ref,out);
        }
        ggml_free(ctx);
    }
    std::printf("%zu prepared Q%d_0 scores and scaled singleton graphs match stock.\n",total,five ? 5 : 4);
}

static void check_q40raw() { check_raw_4050<block_q4_0>(); }
static void check_q50raw() { check_raw_4050<block_q5_0>(); }

// A prequantized singleton or padded matrix goes to vec_dot. Contiguous
// prompts can instead use b13171 SGEMM, whose PSIGNB always wraps -128.
// On a native AVX-VNNI-INT8 build those two references differ.
template<class Block>
static void check_q8_input(ggml_type type, ggml_vec_dot_t dot) {
    constexpr int m=20, k=5, width=32*k;
    for (int n : {1,2,5,12,16,33}) for (int pad : {0,1}) {
        auto * ctx=ggml_init({1u<<20,nullptr,false});
        if (!ctx) std::exit(2);
        auto * a=ggml_new_tensor_2d(ctx,type,width,m);
        auto * b=ggml_new_tensor_2d(ctx,GGML_TYPE_Q8_0,width+32*pad,n);
        auto * x=pad ? ggml_view_2d(ctx,b,width,n,b->nb[1],0) : b;
        std::memset(a->data,0,ggml_nbytes(a));
        std::memset(b->data,0,ggml_nbytes(b));
        auto * w=static_cast<Block *>(a->data);
        auto * q=static_cast<block_q8_0 *>(b->data);
        // Zero codes already mean -8 for Q4_0 and -16 for Q5_0.
        for (int i=0; i<m; ++i) {
            auto & last=w[i*k+k-1];
            last.d=uint16_t(i%2 ? 0xbc00 : 0x3c00);
            if constexpr (sizeof(Block)==sizeof(block_q8_0)) last.qs[31]=-128;
        }
        for (int j=0; j<n; ++j) {
            auto & last=q[j*(k+pad)+k-1];
            last.d=0x3c00;
            last.qs[31]=int8_t(j==n-1 ? -128 : j+1);
        }
        std::vector<float> ref(m*n);
#ifdef LLMCPU_SGEMM
        if (n>1 && !pad) {
            ggml_compute_params params{};
            params.nth=1;
            if (!llamafile_sgemm(&params,m,n,k,w,k,q,k,ref.data(),m,type,GGML_TYPE_Q8_0,GGML_TYPE_F32))
                std::exit(2);
        } else
#endif
        for (int j=0; j<n; ++j) for (int i=0; i<m; ++i)
            dot(width,&ref[j*m+i],0,w+i*k,0,q+j*(k+pad),0,1);
        auto * y=ggml_mul_mat(ctx,a,x);
        auto * graph=ggml_new_graph_custom(ctx,8,false);
        ggml_build_forward_expand(graph,y);
        if (ggml_graph_compute_with_ctx(ctx,graph,1)!=GGML_STATUS_SUCCESS ||
                std::memcmp(y->data,ref.data(),ref.size()*sizeof(float))) {
            std::fprintf(stderr,"Wrong prequantized %s graph, tokens %d, padding %d\n",ggml_type_name(type),n,pad);
            std::exit(2);
        }
        ggml_free(ctx);
    }
}

static void check_q8_inputs() {
    check_q8_input<block_q4_0>(GGML_TYPE_Q4_0,ggml_get_type_traits_cpu(GGML_TYPE_Q4_0)->vec_dot);
    check_q8_input<block_q5_0>(GGML_TYPE_Q5_0,stock_q5);
    check_q8_input<block_q8_0>(GGML_TYPE_Q8_0,stock_q8);
    std::puts("Contiguous and padded Q8_0 inputs match the original vector and matrix kernels.");
}

#ifdef LLMCPU_SGEMM
// The oracle is the linked SGEMM, including wrapping PSIGNB at -128
// even on native builds whose singleton dot instead multiplies directly.
template<class Block>
static void check_prompt256() {
    constexpr bool five=sizeof(Block)==sizeof(block_q5_0);
    constexpr auto type=five ? GGML_TYPE_Q5_0 : GGML_TYPE_Q4_0;
    const auto prompt=five ? llmcpu_q50_prompt256 : llmcpu_q40_prompt256;
    constexpr int k=9,m=20,n=8,lda=k+1,ldb=k+3,ldc=m+7;
    std::vector<Block> w(m*lda);
    std::vector<block_q8_0> x(n*ldb);
    const std::vector<float> empty(ldc*n+2,-911.25f);
    auto result=empty,ref=empty;
    llmcpu_row v[n];
    for (int j=0; j<n; ++j)
        v[j]={reinterpret_cast<const char *>(x.data()+ldb*j),result.data()+1+ldc*j};
    auto panel=[&](int blocks,size_t stride,int rows,int count) {
        return prompt(blocks,reinterpret_cast<const char *>(w.data()),stride,rows,v,count);
    };
    const size_t stride=lda*sizeof(w[0]);
    if (panel(0,stride,m,n) || panel(513,stride,m,n) || panel(k,stride,m,2) ||
        panel(k,stride,m,65) || panel(k,k*sizeof(w[0])-1,m,n) || panel(k,SIZE_MAX,m,n) ||
        panel(k,stride,3,n) || panel(k,stride,257,n) || panel(257,stride,m,n)) std::exit(2);
    compare("Q4_0/Q5_0 prompt256 panel guard",k,empty,result);
    ggml_compute_params p{};
    p.nth=1;
    auto matrix=[&](int rows,int count,int width,int sw,int sx,int sy,const void * extra=nullptr) {
        return llmcpu_dense_packed(&p,rows,count,width,w.data(),sw,x.data(),sx,result.data()+1,sy,
                                   type,GGML_TYPE_Q8_0,GGML_TYPE_F32,extra);
    };
    const bool active=five ? llmcpu_use_q50_prompt256() : llmcpu_use_q40_prompt256();
    // The pre-existing VNNI row kernels can still handle small or disabled Q5_0.
    const bool prior=five && llmcpu_vnni();
    if (!active) {
        if (panel(k,stride,m,n) || (!llmcpu_avx512() && !prior && matrix(m,n,k,lda,ldb,ldc))) std::exit(2);
        compare("Q4_0/Q5_0 prompt256 disabled",k,empty,result);
        return;
    }
    if (llmcpu_avx512() || !(five ? llmcpu_use_q50raw() : llmcpu_use_q40raw()) || std::getenv("LLMCPU_NO_OFFSETS") ||
        std::getenv("LLMCPU_NO_GROUPS")) std::exit(2);
    if (matrix(m,n,k,lda,ldb,ldc,w.data()) ||
        (!prior && (matrix(m,1,k,lda,ldb,ldc) || matrix(m,4,k,lda,ldb,ldc) || matrix(m,7,k,lda,ldb,ldc))) ||
        matrix(m-1,n,k,lda,ldb,ldc) || (!prior && matrix(12,n,k,lda,ldb,ldc)) ||
        matrix(12,n,k,k-1,ldb,ldc) || matrix(12,n,k,lda,ldb,ldc,w.data()) ||
        matrix(m,n,k,k-1,ldb,ldc) || matrix(m,n,k,lda,k-1,ldc) || matrix(m,n,k,lda,ldb,m-1) ||
        matrix(m,n,7,lda,ldb,ldc) || matrix(m,n,513,513,513,ldc)) std::exit(2);
    p.use_ref=true;
    if (matrix(m,n,k,lda,ldb,ldc)) std::exit(2);
    p.use_ref=false;
    compare("Q4_0/Q5_0 prompt256 shape guard",k,empty,result);

    // Signed zeros and exact cancellation also exercise the direction
    // of the FP32 rounding. An unsigned-zero-point shortcut must decline
    // the *whole* affected panel before any output or padding changes.
    for (int r=0; r<m; ++r) for (int i=0; i<k; ++i) {
        auto & a=w[r*lda+i];
        a.d=r<2 ? uint16_t(r ? 0x8000 : 0) : uint16_t(i%2 ? 0xbc00 : 0x3c00);
        for (int j=0; j<16; ++j)
            a.qs[j]=uint8_t(r==2 ? 0 : r==3 ? 255 : r==4 ? (five ? 0 : 0x88) : (i+r*19+j*17));
        if constexpr (five) {
            const int bit=(r*k+i)%32;
            std::memset(a.qh,r==3 || r==4 ? 255 : 0,4);
            if (r>=5) a.qh[bit/8]=uint8_t(1u<<(bit%8));
        }
    }
    for (int t=0; t<n; ++t) for (int i=0; i<k; ++i) {
        auto & a=x[t*ldb+i];
        a.d=t==0 ? 1 : 0x3c00;
        for (int j=0; j<32; ++j) a.qs[j]=int8_t(t==0 ? -127 : t==1 ? 127 : ((j+t)%3-1)*127);
    }
    const unsigned saved=_mm_getcsr();
    for (unsigned mode=0; mode<4; ++mode) {
        _mm_setcsr(0x1f80|(mode<<13));
        for (bool bad : {false,true}) {
            x[(n-1)*ldb+k-1].qs[31]=bad ? -128 : 127;
            if (!llamafile_sgemm(&p,m,n,k,w.data(),lda,x.data(),ldb,ref.data()+1,ldc,
                                 type,GGML_TYPE_Q8_0,GGML_TYPE_F32)) std::exit(2);
            std::fill(result.begin(),result.end(),empty[0]);
            const int used=panel(k,stride,m,n);
            if (used!=(bad ? 0 : n)) std::exit(2);
            compare("Q4_0/Q5_0 prompt256 panel",k,used ? ref : empty,result);
            std::fill(result.begin(),result.end(),empty[0]);
            if (!matrix(m,n,k,lda,ldb,ldc)) std::exit(2);
            compare("Q4_0/Q5_0 prompt256 signed",k,ref,result);
        }
    }
    // Exercise the complete 3x8 transpose and a late -128 in its last
    // group. A declined call must leave every earlier token untouched.
    const char * mode256=std::getenv("LLMCPU_AVX512");
    if (llmcpu_vnni() && mode256 && !std::strcmp(mode256,"256") && llmcpu::detect().evex()) {
        constexpr int tokens=32;
        llmcpu_row inputs[tokens];
        std::vector<block_q8_0> panel_x(tokens*ldb);
        std::vector<float> out(tokens*ldc+2,-91.75f), expected(out), guard(out);
        for (int t=0; t<tokens; ++t) {
            for (int i=0; i<k; ++i) {
                auto & b=panel_x[t*ldb+i];
                b.d=uint16_t((t%2 ? 0x8000 : 0) | (0x1000+t*111));
                for (int j=0; j<32; ++j) b.qs[j]=int8_t((i*71+t*53+j*31)%255-127);
            }
            inputs[t]={reinterpret_cast<const char *>(panel_x.data()+t*ldb),out.data()+1+t*ldc};
        }
        for (unsigned mode=0; mode<4; ++mode) {
            _mm_setcsr(0x1f80|(mode<<13));
            std::fill(out.begin(),out.end(),guard[0]);
            if (!llamafile_sgemm(&p,m,tokens,k,w.data(),lda,panel_x.data(),ldb,expected.data()+1,
                                 ldc,type,GGML_TYPE_Q8_0,GGML_TYPE_F32)) std::exit(2);
            if (prompt(k,reinterpret_cast<const char *>(w.data()),stride,m,inputs,tokens)!=tokens)
                std::exit(2);
            compare("Q4_0/Q5_0 prompt256 EVEX transpose",k,expected,out);
        }
        panel_x[(tokens-1)*ldb+k-1].qs[31]=-128;
        std::fill(out.begin(),out.end(),guard[0]);
        if (prompt(k,reinterpret_cast<const char *>(w.data()),stride,m,inputs,tokens)) std::exit(2);
        compare("Q4_0/Q5_0 prompt256 EVEX decline",k,guard,out);
    }
    _mm_setcsr(saved);
    for (int cols : {8,9,10,11,12,13,14,15,16,17,23,24,31,32,33,63,64,65})
        check_matrix<Block>(68,cols,19,3,false);
    for (int blocks : {8,9,18,28,48,127,128,129,255,256,257,280,447,448,449,511,512}) {
        check_matrix<Block>(20,13,blocks,1,false);
        check_matrix<Block>(20,13,blocks,1,false,true);
    }
    std::printf("Q%d_0 256-bit prompt, padded SGEMM tails, -128 and directed rounding match.\n",five ? 5 : 4);
}

static void check_q40_large() {
    if (!llmcpu_use_q40_large()) {
        if (llmcpu_q40_prompt512(280,nullptr,5040,64,nullptr,16)) std::exit(2);
        return;
    }
    if (!llmcpu_avx512() || !llmcpu_use_q40raw()) std::exit(2);
    ggml_compute_params p{};
    p.nth=1;
    struct Case { int k,m,n; };
    const unsigned saved=_mm_getcsr();
    for (const auto test : {Case{129,16,16},Case{163,20,32},Case{184,24,48},Case{256,32,16},
                            Case{257,60,16},Case{280,64,64},Case{344,68,32},Case{512,96,64},
                            Case{257,100,64},Case{512,128,64}}) {
        const int k=test.k,m=test.m,n=test.n;
        const int lda=k+3,ldb=k+1,ldc=m+5;
        const size_t stride=lda*sizeof(block_q4_0);
        std::vector<block_q4_0> w(m*lda);
        std::vector<block_q8_0> x(n*ldb);
        std::vector<float> empty(n*ldc+2,-312.5f), got=empty,want=empty;
        llmcpu_row v[64];
        for (int i=0; i<m; ++i) for (int j=0; j<k; ++j) {
            auto & a=w[i*lda+j];
            // Both signs of zero, subnormals, cancellation and finite scales.
            a.d=uint16_t(i<2 ? i<<15 : ((i+j)%2<<15) | (1+(j*91+i*127)%0x4800));
            for (int t=0;t<16;++t) a.qs[t]=i==2 ? 0x88 : i==3 ? 0 : uint8_t(i*153+j*139+t*41);
        }
        for (int i=0; i<n; ++i) {
            v[i]={reinterpret_cast<const char *>(x.data()+i*ldb),got.data()+1+i*ldc};
            for (int j=0; j<k; ++j) {
                auto & a=x[i*ldb+j];
                a.d=uint16_t(i ? (((i%3==1)<<15) | (1+(j*83+i*73)%0x4800)) : 1);
                for (int t=0; t<32; ++t)
                    a.qs[t]=int8_t(i==0 ? 127 : i==1 ? -127 : (j*61+t*43+i*11)%255-127);
            }
        }
        auto panel=[&](int b,size_t pitch,int rows,int count) {
            return llmcpu_q40_prompt512(b,reinterpret_cast<const char *>(w.data()),pitch,rows,v,count);
        };
        if (panel(k,stride,m,15) || panel(k,stride,m,65) || panel(k,stride,15,n) ||
            panel(k,stride,129,n) || panel(k,k*18-1,m,n) || panel(513,stride,m,n) ||
            panel(k,SIZE_MAX,m,n) || panel(k,0,m,n) ||
            llmcpu_q40_prompt512(k,nullptr,stride,m,v,n) ||
            llmcpu_q40_prompt512(k,reinterpret_cast<const char *>(w.data()),stride,m,nullptr,n)) std::exit(2);
        compare("Q4_0 large panel guards",k,empty,got);
        int accepted=0;
        for (unsigned round=0; round<4; ++round) {
            _mm_setcsr(0x1f80|(round<<13));
            for (bool bad : {false,true}) {
                const int index=(bad ? accepted-1 : n-1)*ldb+k-1;
                const int8_t original=x[index].qs[31];
                if (bad) x[index].qs[31]=-128;
                std::fill(got.begin(),got.end(),empty[0]);
                if (!llamafile_sgemm(&p,m,n,k,w.data(),lda,x.data(),ldb,want.data()+1,ldc,
                                     GGML_TYPE_Q4_0,GGML_TYPE_Q8_0,GGML_TYPE_F32)) std::exit(2);
                const int used=panel(k,stride,m,n);
                if (bad) {
                    if (used) std::exit(2);
                    compare("Q4_0 large panel decline",k,empty,got);
                } else {
                    if (used!=(m<=96 && n>=32 ? 32 : 16)) std::exit(2);
                    accepted=used;
                    auto expected=want;
                    std::fill(expected.begin()+1+used*ldc,expected.end(),empty[0]);
                    compare("Q4_0 large panel",k,expected,got);
                }
                std::fill(got.begin(),got.end(),empty[0]);
                if (!llmcpu_dense_packed(&p,m,n,k,w.data(),lda,x.data(),ldb,got.data()+1,ldc,
                                         GGML_TYPE_Q4_0,GGML_TYPE_Q8_0,GGML_TYPE_F32,nullptr)) std::exit(2);
                compare("Q4_0 large matrix",k,want,got);
                x[index].qs[31]=original;
            }
        }
    }
    _mm_setcsr(saved);
    for (int n : {15,16,17,29,31,32,33,63,64,65,128}) check_matrix<block_q4_0>(68,n,280,3,false);
    for (int m : {180,188,216,224,228,236,364,400}) check_matrix<block_q4_0>(m,48,129,3,false);
    // Trigger both single- and double-group paths at the gated shape.
    check_matrix<block_q4_0>(1536,48,280,3,false);
    check_matrix<block_q4_0>(1536,48,280,3,false,true);
    std::puts("Q4_0 large prompts match the linked matrix at all four rounding modes.");
}

static void check_q40_prompt256() {
    check_prompt256<block_q4_0>();
    check_q40_large();
}
static void check_q50_prompt256() { check_prompt256<block_q5_0>(); }
#endif
