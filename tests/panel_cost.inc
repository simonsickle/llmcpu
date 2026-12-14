// Compare two ways to reuse weight rows and one way to reuse inputs.
// Every timed sweep starts from the same unmodified blocks on both cores.
static int bench_panel_cost(int argc,char ** argv) {
    if (argc!=3 || !llmcpu_vnni() || !pin_record_worker(argv[2])) return 2;
    ggml_cpu_init();
    constexpr int rows=64;
    constexpr int orders[6][3]={{0,1,2},{1,2,0},{2,0,1},{2,1,0},{0,2,1},{1,0,2}};
    struct alignas(32) Panel { uint8_t data[288]; };
    struct alignas(32) Activation { uint8_t data[96]; };
    struct alignas(32) Partial { float sums[64]; };
    const auto mask=std::strtoull(argv[2],nullptr,16);
    std::printf("{\"mask\":\"0x%llx\",\"kernels\":[\"ordered\",\"diagonal\",\"inputs\"],\"cases\":[",mask);
    bool first_case=true;
    for (int width : {512,1152,2048,2304,4096,8192}) for (int n : {8,16,32,64}) {
        const int blocks=width/32, step=blocks*int(sizeof(block_q8_0));
        const int reps=std::max(1,(1<<20)/(blocks*rows*n));
        std::vector<block_q8_0> weights(rows*blocks), x(n*blocks);
        for (auto * values : {&weights, &x}) {
            randomize(values->data(),values->size()*sizeof(block_q8_0));
            for (auto & b:*values) {
                b.d=(rng()&0x8000) | (0x1000+rng()%0x2400);
                if (values==&x) for (auto & q:b.qs) if (q==-128) q=-127;
            }
        }
        std::vector<float> ref(n*rows+2,-861.f), out=ref;
        std::vector<llmcpu_row> vectors(n);
        for (int t=0;t<n;++t) {
            const auto * input=x.data()+t*blocks;
            vectors[t]={reinterpret_cast<const char *>(input),out.data()+1+t*rows};
            for (int i=0;i<rows;++i)
                stock_q8(width,ref.data()+1+t*rows+i,0,weights.data()+i*blocks,0,input,0,1);
        }
        std::vector<Panel> packed(blocks);
        std::vector<Activation> inputs(n*blocks);
        std::vector<Partial> partial(n);
        auto run=[&](int mode) {
            if (mode==2) {
                const int front=rows-(1600+step-1)/step;
                for (int t=0;t<n;t+=8) {
                    GGML_ASSERT(!llmcpu_prepare_q8_transpose(blocks,inputs.data(),vectors.data()+t,8));
                    float * ends[8];
                    for (int j=0;j<8;++j) ends[j]=vectors[t+j].output+front;
                    llmcpu_q8_transpose8_ahead(blocks,ends,weights.data(),inputs.data(),front);
                    for (int j=0;j<8;++j) ends[j]=vectors[t+j].output+rows;
                    llmcpu_q8_transpose8(blocks,ends,weights.data()+front*blocks,inputs.data(),rows-front);
                }
                return;
            }
            const auto pack=mode ? llmcpu_diagonal_w8 : llmcpu_prompt_w8;
            const auto dot=mode ? llmcpu_prompt_diagonal : llmcpu_prompt_ordered;
            for (int t=0;t<n;++t)
                GGML_ASSERT(!llmcpu_prepare32_mantissa(blocks,inputs.data()+t*blocks,vectors[t].input,128));
            for (int i=0;i<rows;i+=8) {
                pack(blocks,packed.data(),weights.data()+i*blocks,step);
                if (mode && blocks>=160) {
                    for (int first=0;first<blocks;first+=96) {
                        const int length=std::min(96,blocks-first);
                        const size_t flags=(first!=0) | ((first+length==blocks)<<1);
                        for (int t=0;t<n;++t)
                            llmcpu_prompt_carry(length,vectors[t].output+i,packed.data()+first,
                                                inputs.data()+t*blocks+first,partial[t].sums,flags);
                    }
                } else {
                    for (int t=0;t<n;++t)
                        dot(blocks,vectors[t].output+i,packed.data(),inputs.data()+t*blocks);
                }
            }
        };
        uint64_t hash=UINT64_C(14695981039346656037);
        for (int i=1;i<=n*rows;++i) {
            uint32_t word;
            std::memcpy(&word,&ref[i],4);
            hash=(hash^word)*UINT64_C(1099511628211);
        }
        std::printf("%s{\"width\":%d,\"rows\":%d,\"tokens\":%d,\"sweeps\":%d,"
                    "\"output\":\"%016llx\",\"rounds\":[",first_case?"":",",width,rows,n,reps,
                    (unsigned long long)hash);
        first_case=false;
        using Clock=std::chrono::steady_clock;
        for (int round=0;round<12;++round) {
            const auto & order=orders[round%6];
            long long ns[3]={};
            for (int mode:order) {
                std::fill(out.begin()+1,out.end()-1,-1e20f);
                run(mode);
                compare("panel warm-up",blocks,ref,out);
                const auto start=Clock::now();
                for (int i=0;i<reps;++i) run(mode);
                ns[mode]=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
                compare("timed panel",blocks,ref,out);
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
