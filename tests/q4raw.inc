#include <xmmintrin.h>

// Check complete strips, independent output guards and the last
// panel that fits. Every failed call must leave all scores untouched.
template<int N>
static void check_q4_split() {
    constexpr bool four=N==4;
    constexpr int limit=four ? 121 : 209;
    const char * mode=std::getenv(four ? "LLMCPU_Q4_FOUR" : "LLMCPU_Q4_TWO");
    const bool selected=mode && (four ? !std::strcmp(mode,"1") :
                                  !std::strcmp(mode,"split") || !std::strcmp(mode,"t0_2"));
    const bool enabled=selected && llmcpu_avx512() && !std::getenv("LLMCPU_NO_SGEMM") &&
                       llmcpu_use_pairs(GGML_TYPE_Q4_K,256,sizeof(block_q4_K),8,N);
    std::mt19937 gen(four ? 233 : 213);
    const unsigned saved=_mm_getcsr();
    constexpr int rows=68, pitch=rows+3;
    for (int k : {1,2,3,6,10,35,38,limit,limit+1}) {
        std::vector<block_q4_K> w(rows*k);
        std::vector<block_q8_K> x(N*k);
        for (auto & b : w) {
            const uint16_t scale[]={uint16_t(0x2400+gen()%2048),uint16_t(0x1800+gen()%2048)};
            std::memcpy(&b,scale,sizeof(scale));
            for (auto & v : b.scales) v=uint8_t(gen());
            for (auto & v : b.qs) v=uint8_t(gen());
        }
        for (auto & b : x) {
            b.d=float(int(gen()%2049)-1024)/512.f;
            for (auto & v : b.qs) v=int8_t(gen());
            for (auto & v : b.bsums) v=int16_t(gen());
        }
        std::memset(w[0].qs,255,sizeof(w[0].qs));
        std::memset(w[0].scales,255,sizeof(w[0].scales));
        std::memset(x[0].qs,128,sizeof(x[0].qs));
        std::memset(x[k].qs,127,sizeof(x[k].qs));
        if constexpr (four) {
            x[2*k].d=-0.f;
            std::fill_n(x[3*k].bsums,16,int16_t(-32768));
        }
        const auto * weights=reinterpret_cast<const char *>(w.data());
        const size_t stride=k*sizeof(block_q4_K);
        for (unsigned rounding : {0u,0x2000u,0x4000u,0x6000u}) for (int m : {8,12,rows}) {
            _mm_setcsr((saved&~0x6000u)|rounding);
            std::vector<float> ref(N*pitch,-17.f), out=ref;
            llmcpu_row v[N];
            for (int j=0; j<N; ++j)
                v[j]={reinterpret_cast<const char *>(x.data()+j*k),out.data()+(N-1-j)*pitch+1};
            const int width=k*256;
            auto run=[&](int64_t length,size_t step,int64_t nr,int n) {
                return four ? llmcpu_q4_four(length,weights,step,nr,v,n) :
                              llmcpu_q4_two(length,weights,step,nr,v,n);
            };
            if (run(0,stride,m,N) || run(width+1,stride,m,N) || run(width,stride+1,m,N) ||
                run(width,SIZE_MAX,m,N) || run(width,stride,INT64_MAX,N) || run(width,stride,4,N) ||
                run(width,stride,m-1,N) || run(width,stride,m,N-1) || run(width,stride,m,N+1)) std::exit(2);
            // Even a one-float overlap at the end of the first output
            // must be detected before the kernel sees the last input.
            const auto last=v[N-1];
            v[N-1].input=reinterpret_cast<const char *>(v[0].output+m-1);
            if (run(width,stride,m,N)) std::exit(2);
            v[N-1]=last;
            v[N-1].output=v[0].output+m-1;
            if (run(width,stride,m,N)) std::exit(2);
            v[N-1].output=reinterpret_cast<float *>(v);
            if (run(width,stride,m,N)) std::exit(2);
            v[N-1].output=reinterpret_cast<float *>(w.data());
            if (run(width,stride,m,N)) std::exit(2);
            v[N-1].output=reinterpret_cast<float *>(UINTPTR_MAX-3);
            if (run(width,stride,m,N)) std::exit(2);
            v[N-1]=last;
            compare(four ? "Q4_K four declined" : "Q4_K two declined",k,ref,out);
            const bool use=enabled && k<=limit;
            if (run(width,stride,m,N)!=use) std::exit(2);
            if (use) for (int j=0;j<N;++j) for (int i=0;i<m;++i)
                stock_q4raw(width,ref.data()+1+(N-1-j)*pitch+i,0,w.data()+i*k,0,v[j].input,0,1);
            compare(four ? "Q4_K four complete inputs" : "Q4_K two complete inputs",k,ref,out);
        }
        _mm_setcsr(saved);
    }
}

// Exercise the GGUF layout directly. The Q4_Kx8 CPU repacker has its
// own arithmetic and is deliberately absent from this reference.
template<ggml_type Type, class Block>
static void check_raw_q45(decltype(stock_q4raw) * reference) {
    constexpr bool q5=Type==GGML_TYPE_Q5_K;
    constexpr auto bytes=sizeof(Block);
    std::mt19937 gen(6983);
    const auto dot=ggml_get_type_traits_cpu(Type)->vec_dot;
    const auto quantize=ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float;
    const bool fast=llmcpu_use_pairs(Type,256,bytes,16,4);
    const auto * stock=std::getenv("LLMCPU_STOCK");
    const auto * setting=std::getenv(q5 ? "LLMCPU_RAW_Q5" : "LLMCPU_RAW_Q4");
    if (fast!=(!std::getenv("LLMCPU_NO_PAIRS") &&
              (!setting || !std::strcmp(setting,"1")) && (!stock || std::strcmp(stock,"1"))) ||
        llmcpu_use_pairs(Type,255,bytes,16,1) ||
        llmcpu_use_pairs(Type,256,bytes-1,16,1) ||
        llmcpu_use_pairs(Type,256,bytes,7,4) ||
        llmcpu_use_pairs(Type,256,bytes,16,0) ||
        llmcpu_use_pairs(Type,256,SIZE_MAX,16,1)) std::exit(2);
    auto fill=[&](Block & b) {
        const uint16_t scale[]={uint16_t((gen()&0x8000) | (gen()%0x3400)),
                                uint16_t((gen()&0x8000) | (gen()%0x3400))};
        std::memcpy(&b,scale,sizeof(scale));
        for (auto & x : b.scales) x=uint8_t(gen());
        if constexpr (q5) for (auto & x : b.qh) x=uint8_t(gen());
        for (auto & x : b.qs) x=uint8_t(gen());
    };
    if constexpr (!q5) {
        // Exercise all group widths, the boundaries between panel
        // capacities, and a padded final strip with a single input.
        const char * mode=std::getenv("LLMCPU_Q4_RAW_BATCH");
        const bool enabled=mode && !std::strcmp(mode,"1") && !llmcpu_avx512() &&
                           !std::getenv("LLMCPU_NO_SGEMM") && fast;
        const unsigned saved=_mm_getcsr();
        std::mt19937 sample(219);
        constexpr int rows=9, pitch=rows+2;
        for (int k : {1,4,35,128,129,170,171,256,257}) {
            const int width=k*256;
            const size_t stride=(k+1)*sizeof(Block);
            std::vector<Block> w((k+1)*rows);
            std::vector<block_q8_K> x(k*8);
            for (auto & b : w) {
                const uint16_t d[]={uint16_t(0x2400+sample()%2048),uint16_t(0x1800+sample()%2048)};
                std::memcpy(&b,d,sizeof(d));
                for (auto & v : b.scales) v=uint8_t(sample());
                for (auto & v : b.qs) v=uint8_t(sample());
            }
            const uint16_t zero[]={0x8000,0};
            for (int i=0; i<k; ++i) std::memcpy(&w[i],zero,sizeof(zero));
            std::memset(w[k+1].qs,255,sizeof(w[k+1].qs));
            std::memset(w[k+1].scales,255,sizeof(w[k+1].scales));
            for (auto & b : x) {
                b.d=float(int(sample()%2049)-1024)/512.f;
                for (auto & v : b.qs) v=int8_t(sample());
                for (auto & v : b.bsums) v=int16_t(sample());
            }
            for (int j=0; j<8; ++j) {
                auto & b=x[j*k];
                std::memset(b.qs,j%2 ? 127 : 128,sizeof(b.qs));
                std::fill_n(b.bsums,16,int16_t(j%2 ? 32767 : -32768));
            }
            x[2*k].d=-0.f;
            const auto * weights=reinterpret_cast<const char *>(w.data());
            for (unsigned rounding : {0u,0x2000u,0x4000u,0x6000u}) {
                _mm_setcsr((saved&~0x6000u)|rounding);
                std::vector<float> want(8*pitch,-17.f), out=want;
                llmcpu_row v[8];
                for (int j=0; j<8; ++j)
                    v[j]={reinterpret_cast<const char *>(x.data()+j*k),out.data()+(7-j)*pitch+1};
                auto run=[&](int64_t length,size_t step,int64_t m,int n) {
                    return llmcpu_q4_batch(length,weights,step,m,v,n);
                };
                if (run(width+1,stride,rows,2) || run(width,k*bytes-1,rows,2) ||
                    run(width,SIZE_MAX,rows,2) || run(width,stride,INT64_MAX,2) ||
                    run(width,stride,7,2) || run(width,stride,rows,1) ||
                    run(width,stride,rows,9)) std::exit(2);
                // A conflict with the very last input must decline
                // without emitting the scores for the earlier groups.
                const auto last=v[7];
                v[7].input=reinterpret_cast<const char *>(v[0].output+rows-1);
                if (run(width,stride,rows,8)) std::exit(2);
                v[7]=last;
                v[7].output=v[0].output+rows-1;
                if (run(width,stride,rows,8)) std::exit(2);
                v[7]=last;
                compare("Q4_K grouped decline",k,want,out);
                for (int n=2; n<=8; ++n) {
                    std::fill(out.begin(),out.end(),-17.f);
                    const bool use=enabled && k<=256;
                    if (run(width,stride,rows,n)!=use) std::exit(2);
                    if (use) for (int j=0; j<n; ++j) for (int i=0; i<rows; ++i)
                        reference(width,want.data()+(7-j)*pitch+1+i,0,w.data()+i*(k+1),0,v[j].input,0,1);
                    compare("Q4_K grouped narrow",k,want,out);
                }
            }
            _mm_setcsr(saved);
        }
    }
    // Panel capacity, splitting, scalar tails and pitches with padding.
    constexpr int order[]={7,0,3,5,2,1,4,6};
    for (int k : {1,2,4,6,10,16,35,60,61,128,209,210,512,513}) {
        const int pitch=k+1, rows=k>60 ? 11 : 35, ldc=rows+5;
        std::vector<Block> w(pitch*rows);
        std::vector<block_q8_K> x(pitch*8);
        for (auto & b : w) fill(b);
        for (auto & v : w.at(0).scales) v=255;
        if constexpr (q5) for (auto & v : w.at(0).qh) v=255;
        for (auto & v : w.at(0).qs) v=255;
        for (auto & b : x) {
            b.d=float(int(gen()%2049)-1024)/(q5 ? 483.f : 512.f);
            for (auto & v : b.qs) v=int8_t(gen());
            for (auto & v : b.bsums) v=int16_t(gen());
        }
        std::memset(x[7*pitch+k-1].qs,128,sizeof(x[0].qs));
        if constexpr (q5) {
            // Exercise all dense x4 tails, both output guards and a padded fallback.
            const unsigned saved=_mm_getcsr();
            for (unsigned round : {0u,0x2000u,0x4000u,0x6000u}) {
                _mm_setcsr((saved&~0x6000u)|round);
                if (fast) for (int step : {k,pitch}) for (int m=8; m<=11; ++m) {
                    std::vector<float> want(rows+2,-7.f), got=want;
                    llmcpu_row v{reinterpret_cast<const char *>(x.data()+7*pitch),got.data()+1};
                    for (int i=0; i<m; ++i)
                        reference(k*256,want.data()+i+1,0,w.data()+i*step,0,v.input,0,1);
                    llmcpu_matrix_rows(Type,k*256,reinterpret_cast<const char *>(w.data()),
                                       step*bytes,m,&v,1,true);
                    compare("Q5_K dense singleton",k,want,got);
                }
            }
            _mm_setcsr(saved);
        }
        for (int n=1; n<=8; ++n) {
            std::vector<float> want(8*ldc+1,-7.f), got=want;
            llmcpu_row inputs[8];
            for (int j=0; j<n; ++j) {
                const int col=1+order[7-j]*ldc;
                inputs[j]={reinterpret_cast<const char *>(x.data()+order[j]*pitch),got.data()+col};
                for (int i=0; i<rows; ++i) {
                    reference(k*256,want.data()+col+i,0,w.data()+i*pitch,0,inputs[j].input,0,1);
                    dot(k*256,got.data()+col+i,0,w.data()+i*pitch,0,inputs[j].input,0,1);
                }
            }
            compare(q5 ? "Q5_K raw dot" : "Q4_K raw dot",k,want,got);
            if (fast) {
                std::fill(got.begin(),got.end(),-7.f);
                llmcpu_pairs(Type,k*256,reinterpret_cast<const char *>(w.data()),
                             pitch*sizeof(Block),rows,inputs,n);
                compare(q5 ? "Q5_K raw panel" : "Q4_K raw panel",k,want,got);
            }
        }
    }
    // Test the live graph dispatch, including GGML activation quantization,
    // partial final panels, multiple workers, and scattered expert IDs.
    int graphs=0;
    for (int tokens : {1,2,5,8,13,32}) for (bool routed : {false,true}) {
        constexpr int blocks=4, width=blocks*256, rows=76, experts=5;
        const int slots=routed ? 2 : 1;
        auto * ctx=ggml_init({4u<<20,nullptr,false});
        auto * w=ggml_new_tensor_3d(ctx,Type,width,rows,routed ? experts : 1);
        auto * x=routed ? ggml_new_tensor_3d(ctx,GGML_TYPE_F32,width,slots,tokens) :
                         ggml_new_tensor_2d(ctx,GGML_TYPE_F32,width,tokens);
        auto * ids=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,slots,tokens);
        auto * weights=static_cast<Block *>(w->data);
        for (int i=0; i<blocks*rows*(routed ? experts : 1); ++i) fill(weights[i]);
        std::vector<float> want(rows*slots*tokens);
        for (int t=0; t<tokens; ++t) for (int s=0; s<slots; ++s) {
            const int id=t*slots+s, expert=s==0 ? 0 : 1+t%(experts-1);
            static_cast<int32_t *>(ids->data)[id]=expert;
            auto * f=static_cast<float *>(x->data)+id*width;
            for (int i=0; i<width; ++i) f[i]=float(int(gen()%1025)-512)/512.f;
            block_q8_K in[blocks];
            quantize(f,in,width);
            for (int r=0; r<rows; ++r)
                reference(width,want.data()+id*rows+r,0,weights+(expert*rows+r)*blocks,0,in,0,1);
        }
        auto * out=routed ? ggml_mul_mat_id(ctx,w,x,ids) : ggml_mul_mat(ctx,w,x);
        auto * graph=ggml_new_graph_custom(ctx,16,false);
        ggml_build_forward_expand(graph,out);
        for (int workers : {1,3,4}) {
            // Ordered verification uses the singleton reduction even at
            // eight or more inputs, where ordinary prompts use tiled GEMM.
            llmcpu_set_verify({32,tokens,15});
            auto plan=ggml_graph_plan(graph,workers,nullptr);
            std::vector<uint8_t> scratch(plan.work_size);
            plan.work_data=scratch.data();
            std::memset(out->data,0x7f,ggml_nbytes(out));
            if (ggml_graph_compute(graph,&plan)!=GGML_STATUS_SUCCESS ||
                    ggml_nbytes(out)!=want.size()*sizeof(float)) std::exit(2);
            llmcpu_set_verify({});
            auto * data=static_cast<float *>(out->data);
            compare(q5 ? (routed ? "Q5_K raw experts" : "Q5_K raw dense") :
                         (routed ? "Q4_K raw experts" : "Q4_K raw dense"),tokens,want,{data,data+want.size()});
            ++graphs;
        }
        ggml_free(ctx);
    }
    std::printf("Raw Q%d_K dots, panels and %d full GGML graphs match stock.\n",q5 ? 5 : 4,graphs);
}

static void check_raw_q4() {
    check_raw_q45<GGML_TYPE_Q4_K,block_q4_K>(stock_q4raw);

    check_q4_split<2>();
    check_q4_split<4>();

    // Dense singletons exercise a different entry than experts or
    // prompt tails. Compare every bit, including both output guards.
    if (!llmcpu_use_pairs(GGML_TYPE_Q4_K,256,sizeof(block_q4_K),8,1)) return;
    const unsigned saved=_mm_getcsr();
    std::mt19937 gen(131);
    constexpr int rows=11;
    for (int blocks : {1,2,4,6,10,35,38,64,512,513}) {
        std::vector<block_q4_K> w(rows*(blocks+1));
        std::vector<block_q8_K> x(blocks);
        for (auto & b : w) {
            const uint16_t d[]={uint16_t(0x2400+gen()%2048),uint16_t(0x1800+gen()%2048)};
            std::memcpy(&b,d,sizeof(d));
            for (auto & v : b.scales) v=uint8_t(gen());
            for (auto & v : b.qs) v=uint8_t(gen());
        }
        const uint16_t zero[]={0x8000,0};
        for (int i=0; i<blocks; ++i) std::memcpy(&w[i],zero,sizeof(zero));
        std::memset(w[blocks].scales,255,sizeof(w[0].scales));
        std::memset(w[blocks].qs,255,sizeof(w[0].qs));
        for (auto & b : x) {
            b.d=float(int(gen()%2049)-1024)/512.f;
            for (auto & v : b.qs) v=int8_t(gen());
            for (auto & v : b.bsums) v=int16_t(gen());
        }
        std::memset(x[0].qs,128,sizeof(x[0].qs));
        x[0].bsums[0]=x[0].bsums[1]=32767;
        x[0].bsums[2]=x[0].bsums[3]=-32768;
        for (unsigned mode : {0u,0x2000u,0x4000u,0x6000u}) for (int pitch : {blocks,blocks+1}) {
            _mm_setcsr((saved&~0x6000u)|mode);
            for (int m=8; m<=rows; ++m) {
                std::vector<float> expected(rows+2,-7.f), out=expected;
                for (int r=0; r<m; ++r)
                    stock_q4raw(blocks*256,expected.data()+1+r,0,w.data()+r*pitch,0,x.data(),0,1);
                llmcpu_row v{reinterpret_cast<const char *>(x.data()),out.data()+1};
                llmcpu_matrix_rows(GGML_TYPE_Q4_K,blocks*256,reinterpret_cast<const char *>(w.data()),
                                   pitch*sizeof(block_q4_K),m,&v,1,true);
                compare("Q4_K dense singleton",blocks,expected,out);
            }
        }
        _mm_setcsr(saved);
    }
}

// Exercise first selection under a non-default MXCSR and repeated
// calls with all four rounding modes. The two-block minimum is
// intentionally sensitive to the linked stock compiler's contraction.
static void check_raw_q5() {
    const unsigned saved=_mm_getcsr();
    const unsigned initial=0x1f80 | _MM_ROUND_DOWN | 0x8040 | 0x21;
    _mm_setcsr(initial);
    const bool panels=llmcpu_use_pairs(GGML_TYPE_Q5_K,512,352,8,4);
    const unsigned after=_mm_getcsr();
    _mm_setcsr(saved);
    if (after!=initial) std::exit(2);

    constexpr int blocks=2, rows=8;
    block_q5_K w[rows*blocks]{};
    block_q8_K x[blocks]{};
    const uint16_t unit=0x3c00;
    for (auto & b : w) {
        std::memcpy(reinterpret_cast<char *>(&b)+2,&unit,sizeof(unit));
        b.scales[4]=1;
    }
    for (auto & b : x) b.qs[0]=b.bsums[0]=3;
    x[0].d=1.f;
    x[1].d=-0x1.000002p0f;
    // Force wraparound in both signs, the top of every high-bit
    // plane and a nontrivial dmin scaling in the remaining rows.
    x[0].bsums[2]=32767;
    x[0].bsums[3]=32767;
    x[1].bsums[6]=-32768;
    x[1].bsums[7]=-32768;
    x[1].qs[255]=-128;
    for (int i=blocks; i<rows*blocks; ++i) {
        auto & b=w[i];
        const uint16_t scales[]={uint16_t(0x1101+i),uint16_t(0x2d55+i)};
        std::memcpy(&b,scales,sizeof(scales));
        std::memset(b.scales,255,sizeof(b.scales));
        std::memset(b.qs,255,sizeof(b.qs));
        std::memset(b.qh,255,sizeof(b.qh));
    }
    const auto dot=ggml_get_type_traits_cpu(GGML_TYPE_Q5_K)->vec_dot;
    for (unsigned round : {0u,0x2000u,0x4000u,0x6000u}) {
        std::vector<float> want(4*rows), got(4*rows);
        llmcpu_row vectors[4];
        _mm_setcsr(0x1f80 | round);
        for (int j=0; j<4; ++j) {
            vectors[j]={reinterpret_cast<const char *>(x),got.data()+j*rows};
            for (int i=0; i<rows; ++i) {
                stock_q5raw(512,want.data()+j*rows+i,0,w+i*blocks,0,x,0,1);
                dot(512,got.data()+j*rows+i,0,w+i*blocks,0,x,0,1);
            }
        }
        compare("Q5_K scalar minimum",blocks,want,got);
        if (panels) for (int count : {1,4}) {
            std::fill_n(got.begin(),rows*count,-7.f);
            llmcpu_pairs(GGML_TYPE_Q5_K,512,reinterpret_cast<const char *>(w),
                         blocks*sizeof(block_q5_K),rows,vectors,count);
            compare("Q5_K prepared minimum",blocks,want,got);
            if (count==1) {
                std::fill_n(got.begin(),rows,-7.f);
                llmcpu_matrix_rows(GGML_TYPE_Q5_K,512,reinterpret_cast<const char *>(w),
                                   blocks*sizeof(block_q5_K),rows,vectors,1,true);
                compare("Q5_K dense minimum",blocks,want,got);
            }
        }
        _mm_setcsr(saved);
    }
    check_raw_q45<GGML_TYPE_Q5_K,block_q5_K>(stock_q5raw);
}
