// Exercise these entries directly even on a VNNI machine. The trap build
// can omit the assembly and retain just the stock dispatch comparisons.
#ifndef LLMCPU_TEST_AVX2_ONLY
extern "C" {
llmcpu_route_fn llmcpu_q4k_route2_avx2, llmcpu_q4k_route3_avx2;
llmcpu_route_fn llmcpu_q4k_route4_avx2, llmcpu_q4k_route4_avx2_prepared;
void llmcpu_q4k_avx2(int, float *, const void *, const void *, int);
void llmcpu_q4k_quad_avx2(int, float *, const void *, const void *, int, void *);
void llmcpu_q4k_quad_avx2_prepared(int, float *, const void *, const void *, int, void *);
}
#endif

static void check_avx2_q4() {
    std::mt19937 gen(443);
    for (int blocks : {1, 2, 9, 20, 35, 68, 129}) for (int tiles : {1, 5})
    for (int pattern : {0, -128, 127}) {
        const int width = blocks*256, rows = tiles*8, pitch = rows+13;
        std::vector<block_q4_Kx8> w(tiles*blocks);
        std::vector<block_q8_K> v(4*blocks);
        std::vector<block_q8_Kx4> x(5*blocks);
        for (auto & b : w) {
            for (int j=0; j<8; ++j) {
                b.d[j] = uint16_t((gen()&0x8000) | (0x1000+gen()%0x1400));
                b.dmin[j] = uint16_t((gen()&0x8000) | (0x0800+gen()%0x1400));
            }
            for (auto & s : b.scales) s = uint8_t(gen());
            for (auto & q : b.qs) q = pattern ? 255 : uint8_t(gen());
        }
        auto code = [&] { return int8_t(pattern ? pattern : int(gen()%256)-128); };
        auto scale = [&] { return float(int(gen()%1024)-512)/32768.f; };
        for (auto & b : v) {
            b.d = scale();
            for (int j=0; j<256; ++j) {
                b.qs[j] = code();
                b.bsums[j/16] += b.qs[j];
            }
        }
        for (auto & b : x) {
            for (auto & d : b.d) d = scale();
            for (int j=0; j<1024; ++j) {
                b.qs[j] = code();
                b.bsums[(j/256)*16+(j/8%4)*4+j/64%4] += b.qs[j];
            }
        }
        // Misaligned output with guards between rows and at both ends.
        std::vector<float> ref(pitch+6,-197.f);
        auto out = ref;
        stock_q4k(width,ref.data()+3,pitch,w.data(),v.data(),1,rows);
        ggml_gemv_q4_K_8x8_q8_K(width,out.data()+3,pitch,w.data(),v.data(),1,rows);
        compare("Q4_K single dispatch",blocks,ref,out);
#ifndef LLMCPU_TEST_AVX2_ONLY
        std::fill_n(out.data()+3,rows,88888.f);
        llmcpu_q4k_avx2(blocks,out.data()+3,w.data(),v.data(),tiles);
        compare("Q4_K AVX2",blocks,ref,out);
        std::vector<llmcpu_header> headers(blocks);
        // Routed products keep GEMV rounding. Scatter the outputs and
        // leave unused pointer slots null to catch accidental tail reads.
        for (int count : {2, 3, 4}) {
            const int order[] = {2, 0, 3, 1};
            ref.assign(4*pitch+6,-197.f);
            for (int j=0; j<count; ++j)
                stock_q4k(width,ref.data()+3+order[j]*pitch,pitch,w.data(),v.data()+blocks*j,1,rows);
            for (bool prepared : {false,true}) {
                if (prepared && count != 4) continue;
                const auto dot = count == 2 ? llmcpu_q4k_route2_avx2 :
                                 count == 3 ? llmcpu_q4k_route3_avx2 :
                                 prepared ? llmcpu_q4k_route4_avx2_prepared : llmcpu_q4k_route4_avx2;
                out.assign(ref.size(),-197.f);
                llmcpu_four group{};
                for (int j=0; j<count; ++j) group.input[j] = v.data()+blocks*j;
                for (int i=0; i<tiles; ++i) {
                    for (int j=0; j<count; ++j) group.out[j] = out.data()+3+i*8+order[j]*pitch;
                    const auto * weights = w.data()+i*blocks;
                    if (prepared) {
                        llmcpu_q4k_headers(blocks,headers.data(),weights);
                        group.first = headers.data();
                        group.end = group.first+blocks;
                    }
                    dot(blocks,&group,weights);
                }
                compare("Q4_K AVX2 routed",blocks,ref,out);
            }
        }
        struct alignas(32) Scratch {
            float partial[64];
            const llmcpu_header * header;
            alignas(32) float scales[64];
        } scratch;
        static_assert(offsetof(Scratch, header) == 256 && offsetof(Scratch, scales) == 288);
        scratch.header = headers.data();
#endif
        for (int tokens : {4, 12, 20}) {
            ref.assign(tokens*pitch+6,-197.f);
            out = ref;
            stock_q4k_batch(width,ref.data()+3,pitch,w.data(),x.data(),tokens,rows);
            ggml_gemm_q4_K_8x8_q8_K(width,out.data()+3,pitch,w.data(),x.data(),tokens,rows);
            compare("Q4_K batch dispatch",blocks,ref,out);
#ifndef LLMCPU_TEST_AVX2_ONLY
            for (bool prepared : {false,true}) {
                const auto dot = prepared ? llmcpu_q4k_quad_avx2_prepared : llmcpu_q4k_quad_avx2;
                for (int j=0; j<tokens; ++j) std::fill_n(out.data()+3+j*pitch,rows,88888.f);
                for (int i=0; i<tiles; ++i) {
                    const auto * weights = w.data()+i*blocks;
                    if (prepared) llmcpu_q4k_headers(blocks,headers.data(),weights);
                    for (int j=0; j<tokens; j+=4)
                        dot(blocks,out.data()+3+i*8+j*pitch,weights,x.data()+j/4*blocks,pitch,&scratch);
                }
                compare("Q4_K AVX2 quad",blocks,ref,out);
            }
#endif
        }
    }
    std::puts("Q4_K single and batched products match stock, including signed extremes and padded rows.");
}
