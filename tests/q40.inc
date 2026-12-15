// Compare the actual repacked GEMV, including the signed-byte corner
// case, rather than a dequantized approximation of the same weights.
static void check_q40(bool bench) {
    std::mt19937 random(308754);
    size_t tested=0;
    auto exercise=[&](int blocks, int tiles, bool timed) {
        std::vector<block_q4_0x8> w(blocks*tiles);
        std::vector<block_q8_0> x(blocks);
        std::vector<uint8_t> prepared(blocks*40+2,0x3c);
        std::vector<float> ref(tiles*8+2,-53.f), out(ref);
        for (auto & row : w) {
            for (auto & code : row.qs) code=int8_t(random());
            for (auto & scale : row.d) scale=uint16_t(random()%0x6200 | (random()&0x8000));
        }
        const auto input=prepared.data()+1;
        const auto stock=[&] { stock_q40(blocks*32,ref.data()+1,0,w.data(),x.data(),1,tiles*8); };
        const auto start=[&] { return llmcpu_prepare_q40(blocks,input,x.data()); };
        const auto dot=[&] { llmcpu_q40(blocks,out.data()+1,w.data(),input,tiles); };
        const auto dispatch=[&] {
            ggml_gemv_q4_0_8x8_q8_0(blocks*32,out.data()+1,0,w.data(),x.data(),1,tiles*8);
        };
        for (int test=0; test<(timed ? 1 : 12); ++test) {
            for (auto & row : x) {
                row.d=uint16_t(random()%0x4b00);
                for (auto & code : row.qs)
                    code=int8_t(timed || test>=3 ? int(random()%255)-127 : (test==0 ? 127 : test==1 ? -127 : 0));
            }
            if (start() || prepared.front()!=0x3c || prepared.back()!=0x3c) std::exit(1);
            for (int k=0; k<blocks; ++k) {
                int bias=0x4b400000;
                for (auto value : x[k].qs) bias-=8*value;
                const float d=ggml_fp16_to_fp32(x[k].d);
                if (std::memcmp(input+40*k,x[k].qs,32) || std::memcmp(input+40*k+32,&d,4) ||
                    std::memcmp(input+40*k+36,&bias,4)) std::exit(1);
            }
            stock();
            dot();
            compare("Q4_0 packed",blocks,ref,out);
            std::fill(out.begin(),out.end(),-53.f);
            dispatch();
            compare("Q4_0 dispatch",blocks,ref,out);
            if (test==2) {
                // All activations are zero. Narrow VNNI cannot unbias
                // cancellation to +0 with round-down in MXCSR.
                const unsigned saved=_mm_getcsr();
                _mm_setcsr((saved&~_MM_ROUND_MASK)|_MM_ROUND_DOWN);
                if (!start()) std::exit(1);
                stock();
                std::fill(out.begin(),out.end(),-53.f);
                dispatch();
                _mm_setcsr(saved);
                compare("Q4_0 zero under round-down",blocks,ref,out);
            }
            tested+=tiles*8;
        }
        if (timed) {
            const int repeat=std::max(2,65000/(tiles*blocks));
            const double ns=1e6/(repeat*tiles);
            const auto baseline=time_it(stock, repeat);
            const auto once=time_it(dot, repeat);
            const auto both=time_it([&] { start(); dot(); }, repeat);
            std::printf("Q4_0 K=%d tiles=%d, ns/tile, stock %.1f prepared %.1f including preparation %.1f\n",
                        32*blocks,tiles,ns*baseline,ns*once,ns*both);
        }
        for (auto index : {0,blocks*32-1}) {
            x[index/32].qs[index%32]=-128;
            if (!start()) std::exit(1);
            stock();
            dispatch();
            compare("Q4_0 exceptional",blocks,ref,out);
            x[index/32].qs[index%32]=0;
        }
    };
    for (int n : {1,2,3,4,5,7,8,15,16,19,32,57,64,72,80,96,128,256})
        for (int t : {1,2,3,7,16,51}) exercise(n,t,false);
    std::printf("%zu Q4_0 scores match, including guards and separate -128 fallback tests.\n",tested);
    if (bench) for (int t : {1,2,8,64,256,2048,8192}) exercise(64,t,true);
}
