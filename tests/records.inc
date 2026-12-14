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

// One pinned worker. Each sample traverses every weight in the selected
// layout and overwrites every output. In particular a 72 MiB run must
// advance beyond its first expert, even if the working set fits in RAM.
bool pin_record_worker(const char * mask);
static int bench_record_layouts(int argc, char ** argv) {
    if (argc!=3 || !llmcpu_vnni() || !pin_record_worker(argv[2])) return 2;
    ggml_cpu_init();
    struct alignas(64) Slot { block_q4_Kx8 block; };
    static_assert(sizeof(Slot)==1152);
    constexpr int orders[6][3]={{0,1,2},{1,2,0},{2,0,1},{2,1,0},{0,2,1},{1,0,2}};
    const auto mask=std::strtoull(argv[2],nullptr,16);
    std::printf("{\"mask\":\"0x%llx\",\"kernels\":[\"original\",\"records\",\"split\"],\"cases\":[",mask);
    bool first=true;
    for (int blocks : {2,8,9,20,68}) for (int kib : {0,576,8192,73728}) {
        const int tiles=kib ? kib*1024/(blocks*int(sizeof(Slot))) : 4;
        const int count=tiles*blocks, rows=tiles*8;
        const int bytes=int(sizeof(Slot))*count;
        const int reps=((16<<20)+bytes-1)/bytes;
        std::vector<Slot> w[3];
        for (auto & view:w) view.resize(count);
        for (auto & tile:w[0]) {
            auto & b=tile.block;
            randomize(&b,sizeof b);
            for (int i=0; i<8; ++i) {
                b.d[i]=0x1800+(rng()%0x1800);
                b.dmin[i]=0x1400+(rng()%0x1800);
            }
        }
        llmcpu_record_pack(count,w[1].data(),w[0].data());
        llmcpu_split_pack(count,w[2].data(),w[0].data());
        std::vector<block_q8_K> x(blocks);
        for (auto & b:x) {
            randomize(b.qs,sizeof b.qs);
            b.d=((int)(rng()%2000)-1000)/65536.f;
            for (int j=0; j<16; ++j) {
                int sum=0;
                for (int k=0; k<16; ++k) sum+=b.qs[16*j+k];
                b.bsums[j]=int16_t(sum);
            }
        }
        std::vector<float> ref(rows+2,1234.5f), out=ref;
        stock_q4k(256*blocks,ref.data()+1,rows,w[0].data(),x.data(),1,rows);
        uint64_t hash=UINT64_C(14695981039346656037);
        for (int i=1; i<=rows; ++i) {
            uint32_t word;
            std::memcpy(&word,&ref[i],4);
            hash=(hash^word)*UINT64_C(1099511628211);
        }
        std::printf("%s{\"width\":%d,\"tiles\":%d,\"bytes\":%d,\"sweeps\":%d,"
                    "\"output\":\"%016llx\",\"rounds\":[",first?"":",",256*blocks,tiles,
                    bytes,reps,(unsigned long long)hash);
        first=false;
        using Clock=std::chrono::steady_clock;
        for (int round=0; round<12; ++round) {
            const auto & order=orders[round%6];
            long long ns[3]={};
            for (int mode:order) {
                auto dot=mode==0 ? llmcpu_q4k : mode==1 ? llmcpu_q4k_records : llmcpu_q4k_split;
                auto run=[&] { dot(blocks,out.data()+1,w[mode].data(),x.data(),tiles); };
                std::fill(out.begin()+1,out.end()-1,-1e20f);
                run();
                compare("Q4_K record warm-up",blocks,ref,out);
                const auto start=Clock::now();
                for (int i=0; i<reps; ++i) run();
                ns[mode]=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
                compare("Q4_K timed records",blocks,ref,out);
            }
            std::printf("%s{\"order\":[%d,%d,%d],\"ns\":[%lld,%lld,%lld]}",
                        round?",":"",order[0],order[1],order[2],ns[0],ns[1],ns[2]);
        }
        std::printf("]}");
        std::fflush(stdout);
    }
    std::puts("]}");
    return 0;
}
