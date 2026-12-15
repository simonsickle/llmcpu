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
