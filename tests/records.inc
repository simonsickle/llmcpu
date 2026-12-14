extern "C" void llmcpu_record_pack(int, void *, const void *);
extern "C" void llmcpu_q4k_records(int, float *, const void *, const void *, int);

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
}
