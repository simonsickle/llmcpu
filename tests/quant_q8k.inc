extern "C" void stock_q8k_quant(const float *, void *, int64_t);

// Compare the public type-trait entry against the x86 symbol linked
// beside it. Preserve all bits of the destination, including the prior
// bsums in zero blocks and the sentinels around unaligned rows.
static void check_q8k_quant() {
    const auto quantize = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float;
    const unsigned saved = _mm_getcsr();
    std::mt19937 gen(6187);
    for (int blocks : {1,2,3,8,14,32}) {
        std::vector<float> storage(256*blocks+1);
        auto * x=storage.data()+1;
        std::vector<block_q8_K> expected(blocks+2),actual(blocks+2);
        for (unsigned env=0; env<16; ++env) {
            _mm_setcsr((saved&~0xe040u)|((env&12)<<11)|((env&2)?0x8000u:0u)|((env&1)?0x40u:0u));
            for (int run=0; run<16; ++run) {
                for (int b=0; b<blocks; ++b) {
                    float * p=x+256*b;
                    for (int i=0; i<256; ++i) p[i]=float(int(gen()%65537)-32768)/32768.f;
                    switch ((b+run)%16) {
                        case 0: for (int j=0; j<256; ++j) p[j]=j%2 ? 0.f : -0.f; break;
                        case 1: p[0]=2.f; p[255]=-2.f; break;
                        case 2: p[15]=-3.f; p[16]=3.f; break;
                        case 3: p[127]=4.f; p[128]=-4.f; break;
                        case 4: p[239]=-5.f; p[255]=5.f; break;
                        case 5: for (int j=0; j<256; ++j) p[j]=std::abs(p[j]); break;
                        case 6: for (int j=0; j<256; ++j) p[j]=-std::abs(p[j]); break;
                        case 7: p[0]=1.f; p[1]=-0x1.83060cp-7f; p[2]=-p[1]; break;
                        case 8: p[253]=std::numeric_limits<float>::max(); break;
                        case 9: p[6]=std::numeric_limits<float>::denorm_min(); break;
                        case 10:
                            p[0]=127.f;
                            for (int j=1; j<256; ++j) p[j]=(j%2 ? -1.f : 1.f)*(float(j%127)+0.5f);
                            break;
#ifdef NDEBUG
                        // Debug GGML asserts the range of nearest_int.
                        case 11: p[13]=std::numeric_limits<float>::quiet_NaN(); break;
                        case 12: p[5]=std::numeric_limits<float>::infinity(); break;
                        case 13: std::fill_n(p,256,std::numeric_limits<float>::denorm_min()); break;
#endif
                    }
                }
                std::memset(expected.data(),0xa7,expected.size()*sizeof(block_q8_K));
                actual=expected;
                stock_q8k_quant(x,expected.data()+1,256*blocks);
                quantize(x,actual.data()+1,256*blocks);
                if (std::memcmp(expected.data(),actual.data(),expected.size()*sizeof(block_q8_K))) {
                    std::fprintf(stderr,"Q8_K conversion differs at blocks=%d, mode=%u, run=%d\n",blocks,env,run);
                    std::exit(2);
                }
            }
        }
    }
    _mm_setcsr(saved);
    std::puts("Q8_K activation scales, codes and block sums match the linked reference.");
}

// Process one activation row per call as in GGML. The two orders keep a
// cold data set or a change in clock speed from favoring one kernel.
static void bench_q8k_quant() {
    const auto quantize=ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float;
    std::mt19937 gen(959);
    for (int k : {1024,1536,2560,4096}) for (int rows : {1,128}) {
        const int blocks=k/256, iterations=32768/(rows*blocks);
        std::vector<float> x(size_t(k)*rows);
        for (auto & v : x) v=(float(int(gen()%65537)-32768))/16384.f;
        std::vector<block_q8_K> y(size_t(blocks)*rows), reference=y;
        for (int r=0; r<rows; ++r) stock_q8k_quant(x.data()+r*k,reference.data()+r*blocks,k);
        auto measure=[&](ggml_from_float_t fn) {
            const auto start=std::chrono::steady_clock::now();
            for (int j=0; j<iterations; ++j) for (int r=0; r<rows; ++r)
                fn(x.data()+r*k,y.data()+r*blocks,k);
            const auto end=std::chrono::steady_clock::now();
            if (std::memcmp(y.data(),reference.data(),y.size()*sizeof(y[0]))) std::exit(2);
            return std::chrono::duration<double,std::nano>(end-start).count()/(iterations*rows*blocks);
        };
        std::vector<double> stock, selected, paired;
        for (int run=0; run<8; ++run) {
            if (run%2==0) stock.push_back(measure(stock_q8k_quant));
            selected.push_back(measure(quantize));
            if (run%2) stock.push_back(measure(stock_q8k_quant));
            paired.push_back(stock.back()/selected.back());
        }
        auto middle=[](std::vector<double> & a) {
            std::sort(a.begin(),a.end());
            return (a[3]+a[4])*0.5;
        };
        std::printf("Q8_K K=%d rows=%d ns/block stock=%.3f selected=%.3f paired=%.3fx\n",
                    k,rows,middle(stock),middle(selected),middle(paired));
    }
}
