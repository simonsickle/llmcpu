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
