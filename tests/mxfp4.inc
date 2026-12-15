// Compare every lane with the x86 decoder from the same GGML build.
// Each Q8_0 vector and destination has its own offset and padding.
extern "C" {
void stock_mxfp4(int, float *, size_t, const void *, const void *, int, int);
#ifndef LLMCPU_TEST_AVX2_ONLY
void llmcpu_mxfp4_512(int, float *, const void *, const void *, int);
llmcpu_route_fn llmcpu_mxfp4_route2_512, llmcpu_mxfp4_route3_512, llmcpu_mxfp4_route4_512;
#endif
}

static void check_mxfp4() {
    static_assert(sizeof(block_mxfp4x8)==136 && offsetof(block_mxfp4x8,qs)==8);
    static_assert(sizeof(block_q8_0)==34 && offsetof(block_q8_0,qs)==2);
    std::mt19937 random(7163);
    for (int blocks : {1,2,3,7,32,45,89,90,91,128}) for (int pattern=0; pattern<4; ++pattern) {
        const int tiles = 1+blocks%5;
        const int cols = tiles*8;
        const int stride = cols+17;
        std::vector<block_mxfp4x8> w(tiles*blocks);
        int exponent = 0;
        for (auto & b : w) {
            for (auto & e : b.e) e=uint8_t(111+random()%19);
            for (auto & code : b.qs) code=pattern==1 ? 0xff : uint8_t(random());
            if (pattern==2) {
                const uint8_t edge[] = {0,1,2,3,127,253,254,255};
                std::memcpy(b.e,edge,sizeof edge);
            }
            if (pattern==3) for (auto & e : b.e) e=uint8_t(exponent++);
        }
        std::vector<block_q8_0> x(4*(blocks+3));
        for (auto & b : x) {
            b.d = pattern==2 ? 0x0100 : uint16_t(0x1800+random()%0x1000);
            for (auto & q : b.qs) q=pattern==1 ? -128 : int8_t(random());
        }
        std::vector<float> expected(4*stride+9,-987.f), actual=expected;
        auto input=[&](int j){ return x.data()+j*(blocks+3)+1; };
        auto offset=[&](int j){ return ((j+1)*3%4)*stride+j+1; };
        auto compare_all=[&](int count) {
            if (std::memcmp(actual.data(),expected.data(),expected.size()*sizeof(float))) {
                std::fprintf(stderr,"MXFP4 mismatch at blocks=%d pattern=%d inputs=%d\n",blocks,pattern,count);
                std::exit(2);
            }
        };
        for (int j=0; j<4; ++j) {
            stock_mxfp4(32*blocks,expected.data()+offset(j),stride,w.data(),input(j),1,cols);
            ggml_gemv_mxfp4_8x8_q8_0(32*blocks,actual.data()+offset(j),stride,w.data(),input(j),1,cols);
        }
        compare_all(1);
        // Exercise the actual ggml adapter. The gate/up projection shares
        // one input across slots. The down projection has a distinct input
        // per slot. Preserve the outer tiles and every gap between outputs.
        if (tiles>=3 && !pattern) {
            struct Position { int i1, i2; };
            const Position rows[]={{1,3},{0,2},{1,1},{1,4},{0,1},{0,3},{1,0},{0,4},{1,2}};
            const size_t in_bytes=(blocks+3)*sizeof(block_q8_0);
            const int token_stride=2*stride+5;
            auto inputs=x;
            inputs.resize((blocks+3)*10);
            for (size_t i=x.size(); i<inputs.size(); ++i) inputs[i]=x[(i+1)%x.size()];
            for (int slots : {1,2}) for (int count=1; count<=9; ++count) {
                std::vector<float> wanted(5*token_stride+7,-197.f);
                auto got=wanted;
                const int done=llmcpu_mx_routed(rows,count,blocks*32,8,cols-8,
                    reinterpret_cast<const char *>(w.data()),blocks*17,
                    reinterpret_cast<const char *>(inputs.data()+1),slots,in_bytes,in_bytes*slots,
                    got.data()+3,sizeof(float)*stride,sizeof(float)*token_stride);
                const bool active=count>=2 && llmcpu_mx_route_kernel(2);
                if (done!=(active ? count : 0)) std::exit(2);
                for (int j=0; j<done; ++j) {
                    const auto & p=rows[j];
                    stock_mxfp4(32*blocks,wanted.data()+3+p.i1*stride+p.i2*token_stride+8,stride,
                        w.data()+blocks,inputs.data()+1+(p.i1%slots+p.i2*slots)*(blocks+3),1,cols-16);
                }
                if (std::memcmp(got.data(),wanted.data(),wanted.size()*sizeof(float))) {
                    std::fprintf(stderr,"MXFP4 adapter mismatch at blocks=%d slots=%d count=%d\n",
                                 blocks,slots,count);
                    std::exit(2);
                }
            }
        }
#ifndef LLMCPU_TEST_AVX2_ONLY
        if (!llmcpu_avx512()) continue;
        std::fill(actual.begin(),actual.end(),-987.f);
        for (int j=0; j<4; ++j)
            llmcpu_mxfp4_512(blocks,actual.data()+offset(j),w.data(),input(j),tiles);
        compare_all(1);
        for (int count : {2,3,4}) {
            auto kernel = count==2 ? llmcpu_mxfp4_route2_512 :
                          count==3 ? llmcpu_mxfp4_route3_512 : llmcpu_mxfp4_route4_512;
            actual=expected;
            for (int j=0; j<count; ++j) std::fill_n(actual.data()+offset(j),cols,-987.f);
            for (int i=0; i<tiles; ++i) {
                llmcpu_four group{};
                for (int j=0; j<count; ++j) {
                    group.input[j]=input(j);
                    group.out[j]=actual.data()+offset(j)+8*i;
                }
                kernel(blocks,&group,w.data()+blocks*i);
            }
            compare_all(count);
        }
#endif
    }
    std::puts("MXFP4 packed products and scattered expert outputs match stock.");
}
