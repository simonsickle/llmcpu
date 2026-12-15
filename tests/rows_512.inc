// Force the AVX-512 row dispatch through a non-monotone route. The padded
// row pitch is independent of the distance between parallel read streams.
template<class Block>
static void check_streamed_rows() {
    constexpr bool q8 = sizeof(Block) == sizeof(block_q8_0);
    const auto stock = q8 ? stock_q8 : stock_q5;
    const auto type = q8 ? GGML_TYPE_Q8_0 : GGML_TYPE_Q5_0;
    constexpr int order[] = {5,0,7,2,3,6,1,4};
    std::mt19937 gen(38587);
    for (int m : {16,20,68}) for (int k : {1,3,36,90,256,280,512,513,544,896,1536,1537}) {
        // Wide K can split a group across the worker's private panel.
        // 512 Q8 blocks fill it for eight inputs. 513 must split.
        // 1536 blocks fill it for one token, 1537 must fall back.
        if (k>256 && m!=20) continue;
        const int pitch = k+1, ldc = m+3;
        std::vector<Block> w(m*pitch);
        std::vector<block_q8_0> x(8*pitch);
        for (int r=0; r<m; ++r) for (int b=0; b<k; ++b) {
            auto & block = w[r*pitch+b];
            block.d = uint16_t((r%2 ? 0x8000 : 0) | (0x1800 + gen()%0x1400));
            if constexpr (q8) {
                for (auto & v : block.qs) v = r%3 == 0 ? -128 : r%3 == 1 ? 127 : int8_t(gen());
            } else {
                for (auto & v : block.qs) v = uint8_t(gen());
                // Every fifth-bit position is exercised, including the
                // boundary between the two independent 32-bit masks.
                const uint32_t high = uint32_t(1) << ((r+b)%32);
                std::memcpy(block.qh,&high,sizeof high);
            }
        }
        for (auto & b : x) {
            b.d = uint16_t(0x1000 + gen()%0x1800);
            for (auto & v : b.qs) v = int8_t(int(gen()%255)-127);
        }
        for (int count=1; count<=8; ++count) {
            llmcpu_row inputs[8];
            std::vector<float> ref(8*ldc+1,-77.f), out = ref;
            for (int t=0; t<count; ++t)
                inputs[t] = {reinterpret_cast<const char *>(x.data()+order[t]*pitch),
                             out.data()+1+order[7-t]*ldc};
            auto verify = [&] {
                std::fill(out.begin(),out.end(),-77.f);
                for (int t=0; t<count; ++t) for (int r=0; r<m; ++r)
                    stock(k*32, ref.data()+1+order[7-t]*ldc+r, 0, w.data()+r*pitch,
                          0, inputs[t].input, 0, 1);
                llmcpu_pairs(type, k*32, reinterpret_cast<const char *>(w.data()),
                             pitch*sizeof(Block), m, inputs, count);
                compare("AVX-512 streamed rows",k,ref,out);
            };
            verify();
            // The last input and last block must still force fallback.
            // With negative weights, signed-byte negation of -128 wraps.
            auto & last = x[order[count-1]*pitch+k-1];
            const auto saved = last;
            std::memset(last.qs,128,sizeof last.qs);
            verify();
            last = saved;
        }
    }
}

// Four consecutive groups, nonmonotone vector order and a four-row tail.
// A -128 in the last group must leave every earlier destination untouched.
template<class Block=block_q8_0>
static void check_q8_prompt512() {
    constexpr bool q4 = sizeof(Block)==sizeof(block_q4_0);
    constexpr bool q5 = sizeof(Block)==sizeof(block_q5_0);
    const auto stock = q4 ? ggml_get_type_traits_cpu(GGML_TYPE_Q4_0)->vec_dot : q5 ? stock_q5 : stock_q8;
    const auto prompt = q4 ? llmcpu_q40_prompt512 : q5 ? llmcpu_q50_prompt512 : llmcpu_q8_prompt512;
    constexpr int n=64, m=20, k=32, pitch=k+1, ldc=m+3;
    std::mt19937 gen(42838);
    std::vector<Block> w(m*pitch);
    std::vector<block_q8_0> x(n*pitch);
    std::vector<float> ref(n*ldc+2,-73.f), actual=ref;
    for (auto & b : w) {
        b.d = uint16_t((gen()&0x8000) | (0x1400+gen()%0x1800));
        for (auto & v : b.qs) v = int8_t(gen());
        if constexpr (q5) for (auto & v : b.qh) v = uint8_t(gen());
    }
    if constexpr (q5) for (int b=0; b<32; ++b) {
        const uint32_t bit=uint32_t(1)<<b;
        std::memcpy(w[b].qh,&bit,sizeof(bit));
    }
    for (auto & b : x) {
        b.d = uint16_t(0x1400+gen()%0x1800);
        for (auto & v : b.qs) v = int8_t(int(gen()%255)-127);
    }
    if constexpr (!q4 && !q5) w[0].qs[0] = -128;
    llmcpu_row vectors[n];
    for (int j=0; j<n; ++j) {
        const auto * input = reinterpret_cast<const char *>(x.data()+(j*17%n)*pitch);
        const int dst = 1+(n-1-j)*ldc;
        vectors[j] = {input,actual.data()+dst};
        for (int i=0; i<m; ++i)
            stock(k*32,ref.data()+dst+i,0,w.data()+i*pitch,0,input,0,1);
    }
    auto run = [&] {
        return prompt(k,reinterpret_cast<const char *>(w.data()),pitch*sizeof(w[0]),m,vectors,n);
    };
    const bool active = q4 ? llmcpu_use_q40raw() : q5 ? llmcpu_use_q50_prompt() :
                        !std::getenv("LLMCPU_NO_Q8_TILE16") &&
                        !std::getenv("LLMCPU_NO_OFFSETS") && !std::getenv("LLMCPU_NO_GROUPS") &&
                        !llmcpu_transpose_enabled(8);
    if (run() != (active ? n : 0)) std::exit(2);
    if (active) compare(q4 ? "Q4_0 sixteen tokens" : q5 ? "Q5_0 sixteen tokens" : "Q8_0 sixteen tokens",k,ref,actual);
    std::fill(actual.begin(),actual.end(),-73.f);
    x[((n-1)*17%n)*pitch+k-1].qs[31] = -128;
    if (run() || std::any_of(actual.begin(),actual.end(),[](float f) { return f != -73.f; }))
        std::exit(2);
}

// Force an exact zero in every quartet. Check both signs of each scale
// since multiplying by -1 can hide a wrong sign at zero.
template<class Block>
static void check_row_zeros() {
    constexpr bool q8=sizeof(Block)==sizeof(block_q8_0);
    constexpr int k=32, n=16, m=16;
    constexpr bool q4=sizeof(Block)==sizeof(block_q4_0);
    const auto type=q8 ? GGML_TYPE_Q8_0 : q4 ? GGML_TYPE_Q4_0 : GGML_TYPE_Q5_0;
    const auto stock=q4 ? ggml_get_type_traits_cpu(type)->vec_dot : q8 ? stock_q8 : stock_q5;
    std::vector<Block> w(m*k);
    std::vector<block_q8_0> x(n*k);
    std::vector<float> out(m*n);
    llmcpu_row vectors[n];
    for (int j=0; j<n; ++j)
        vectors[j]={reinterpret_cast<const char *>(x.data()+k*j),out.data()+m*j};
    const unsigned saved=_mm_getcsr();
    for (unsigned mode=0; mode<4; ++mode) for (int sign=0; sign<4; ++sign) {
        _mm_setcsr((saved&~_MM_ROUND_MASK)|(mode<<13));
        for (auto & b:w) {
            b.d=uint16_t(sign&1 ? 0xbc00 : 0x3c00);
            if constexpr (q8) {
                for (int i=0; i<32; ++i) b.qs[i]=int8_t(i%2 ? -1 : 1);
            } else if constexpr (q4) {
                for (int i=0; i<16; ++i) b.qs[i]=uint8_t(i%2 ? 0x77 : 0x99);
            } else {
                std::memset(b.qh,0x55,sizeof b.qh);
                for (int i=0; i<16; ++i) b.qs[i]=uint8_t(i%2 ? 0xff : 0x11);
            }
        }
        for (auto & b:x) {
            b.d=uint16_t(sign&2 ? 0xbc00 : 0x3c00);
            std::memset(b.qs,127,sizeof b.qs);
        }
        float expected;
        stock(k*32,&expected,0,w.data(),0,x.data(),0,1);
        if (expected!=0.f) std::exit(2);
        const auto * weights=reinterpret_cast<const char *>(w.data());
        for (int count : {1,2,3,4,5,6,7,8,n}) {
            std::fill(out.begin(),out.end(),-73.f);
            if (count==n) {
                if (!llmcpu_avx512() || std::getenv("LLMCPU_NO_GROUPS") || std::getenv("LLMCPU_NO_OFFSETS") ||
                    (q8 && (std::getenv("LLMCPU_NO_Q8_TILE16") || llmcpu_transpose_enabled(8))) ||
                    (!q4 && !q8 && !llmcpu_use_q50_prompt())) continue;
                const auto prompt=q4 ? llmcpu_q40_prompt512 : q8 ? llmcpu_q8_prompt512 : llmcpu_q50_prompt512;
                if (prompt(k,weights,k*sizeof(Block),m,vectors,n)!=n) std::exit(2);
            } else if (!q4 && !q8 && count>=5 && llmcpu_use_q50_prompt()) {
                if (llmcpu_q50_prompt512(k,weights,k*sizeof(Block),m,vectors,count)!=count) std::exit(2);
            } else {
                llmcpu_pairs(type,k*32,weights,k*sizeof(Block),m,vectors,count);
            }
            for (int i=0; i<count*m; ++i)
                if (std::memcmp(out.data()+i,&expected,sizeof(float))) {
                    std::fprintf(stderr,"Q%d_0 zero mismatch, rounding=%u signs=%d columns=%d\n",
                                 q8 ? 8 : q4 ? 4 : 5,mode,sign,count);
                    std::exit(2);
                }
        }
        if ((_mm_getcsr()&_MM_ROUND_MASK)!=(mode<<13)) std::exit(2);
    }
    _mm_setcsr(saved);
}
