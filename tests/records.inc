extern "C" void llmcpu_split_pack(int, void *, const void *);
extern "C" void llmcpu_q4k_split(int, float *, const void *, const void *, int);
extern "C" void llmcpu_record_pack(int, void *, const void *);
extern "C" void llmcpu_q4k_records(int, float *, const void *, const void *, int);

// Vary each byte over its full domain. The surrounding bytes stay
// nonzero so a shuffle that reads the overlap cannot pass silently.
static void check_scale_fields() {
    block_q4_Kx8 w{};
    std::memset(&w, 0xa5, sizeof w);
    llmcpu_header header;
    for (int slot=0; slot<96; ++slot) {
        for (int v=0; v<256; ++v) {
            w.scales[slot] = uint8_t(v);
            llmcpu_q4k_headers(1, &header, &w);
            uint16_t values[4][3][16];
            std::memcpy(values, header.expanded+64, sizeof values);
            for (int pair=0; pair<4; ++pair) {
                for (int half=0; half<2; ++half) {
                    const auto * p = w.scales+pair*24+half*12;
                    for (int lane=0; lane<8; ++lane) {
                        constexpr int order[8]={0,1,4,5,2,3,6,7};
                        const int r=order[lane], i=r%4;
                        const int s=r<4 ? p[i]&63 : ((p[i]>>6)<<4) | (p[i+8]&15);
                        const int m=r<4 ? p[i+4]&63 : ((p[i+4]>>6)<<4) | (p[i+8]>>4);
                        GGML_ASSERT(values[pair][half][lane*2] == s);
                        GGML_ASSERT(values[pair][half][lane*2+1] == s);
                        GGML_ASSERT(values[pair][2][lane*2+half] == m);
                    }
                }
            }
        }
        w.scales[slot] = 0xa5;
    }
    std::puts("Q4_K scale and minimum fields match at all 96 byte positions and 256 values.");
}

// Independent unpack of ggml's original 12-byte scale/minimum records.
// The packing and dot-product kernels must not hide each other's mistakes.
static void check_records(int blocks, int tiles, const std::vector<block_q4_Kx8> & src,
                          const std::vector<block_q8_K> & x, const std::vector<float> & ref) {
    const size_t size = src.size()*sizeof(src[0]);
    constexpr int offset = 13;
    std::vector<uint8_t> bytes(size+64, 0xa5);
    auto want = bytes;
    std::memcpy(want.data()+offset, src.data(), size);
    for (size_t i=0; i<src.size(); ++i) {
        auto out = want.data()+offset+i*sizeof(src[0])+offsetof(block_q4_Kx8,scales);
        for (int pair=0; pair<4; ++pair) {
            const auto * p = src[i].scales + 24*pair;
            for (int k=0; k<8; ++k) {
                const int row = (k&1) + ((k&2)<<1) + ((k&4)>>1);
                auto field = [row](const uint8_t * s, bool minimum) -> uint32_t {
                    const int j = row & 3;
                    const int h = s[j + (minimum ? 4 : 0)];
                    if (row < 4) return h & 63;
                    return ((h >> 6) << 4) | ((s[8+j] >> (minimum ? 4 : 0)) & 15);
                };
                const uint32_t v = field(p,false) | (field(p,true)<<6) |
                    (field(p+12,true)<<12) | (field(p+12,false)<<18);
                std::memcpy(out+24*pair+3*k, &v, 3);
            }
        }
    }
    auto original = src;
    llmcpu_record_pack(blocks*tiles,bytes.data()+offset,src.data());
    GGML_ASSERT(!std::memcmp(original.data(),src.data(),size));
    GGML_ASSERT(bytes == want);
    auto actual = ref;
    std::fill(actual.begin()+1,actual.end()-1,-456.0f);
    llmcpu_q4k_records(blocks,actual.data()+1,bytes.data()+offset,x.data(),tiles);
    compare("Q4_K 24-bit records",blocks,ref,actual);

    // Each byte now describes two output rows at a common input
    // coordinate. Verify the byte permutation independently of the dot.
    for (size_t i=0; i<src.size(); ++i) {
        auto * p = want.data()+offset+i*sizeof(src[0])+offsetof(block_q4_Kx8,qs);
        for (int j=0; j<1024; j+=64) {
            for (int k=0; k<32; ++k) {
                const unsigned a=p[j+k], b=p[j+k+32];
                p[j+k]    = uint8_t((a&15) | (b<<4));
                p[j+k+32] = uint8_t((a>>4) | (b&240));
            }
        }
    }
    std::fill(bytes.begin(),bytes.end(),0xa5);
    llmcpu_split_pack(blocks*tiles,bytes.data()+offset,src.data());
    GGML_ASSERT(!std::memcmp(original.data(),src.data(),size));
    GGML_ASSERT(bytes == want);
    std::fill(actual.begin()+1,actual.end()-1,-456.0f);
    llmcpu_q4k_split(blocks,actual.data()+1,bytes.data()+offset,x.data(),tiles);
    compare("Q4_K paired nibbles",blocks,ref,actual);
}
