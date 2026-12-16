// Replace time_cases in the published MXFP4 triple probe. Every input
// group has distinct activations. Sixteen sets rotate across strips, as
// a single expert can apply the same inputs to many separate output rows.
void time_cases(int argc, char **argv) {
    require(argc==10,"time K rows inputs banks pairs visits input_step seed");
    const int width=number(argv[2],2880,2880), rows=number(argv[3],64,128);
    const int positions=number(argv[4],16,128), groups=positions/n;
    const int banks=number(argv[5],512,512), pairs=number(argv[6],12,12);
    const int visits=number(argv[7],512,512), step=number(argv[8],1,4);
    const int seed=number(argv[9],20201,20216), cpu=one_cpu();
    constexpr int ring=16;
    const int blocks=width/32;
    const size_t stride=blocks*17, matrix=rows*stride, in_pitch=34*blocks*step;
    const size_t in_bytes=positions*in_pitch, out_pitch=rows+3, out_size=positions*out_pitch+1;
    require((rows==64 || rows==128) && (step==1 || step==4) && !(positions&(positions-1)) &&
            triple::allowed(blocks,stride,rows,n),"shape or dispatch");
    const size_t storage=matrix*banks+64+in_bytes*ring+2*out_size*banks*sizeof(float)
                        +sizeof(llmcpu_row)*banks*positions+sizeof scratch;
    require(storage<size_t(400)*1024*1024,"data limit 400 MiB");
    rng=uint32_t(seed);
    std::vector<char> matrices(matrix*banks+64), inputs(in_bytes*ring);
    char *weights=matrices.data()+((64-uintptr_t(matrices.data())%64)%64);
    std::vector<float> outputs(out_size*banks,empty), refs=outputs;
    std::vector<llmcpu_row> vec(banks*positions);
    constexpr int order[n]={0,5,11,7,14,6,3,12,10,2,15,9,1,4,8,13};
    for (int p=0;p<ring*positions;++p) make_input(inputs.data()+p*in_pitch,blocks,0);
    for (int b=0;b<banks;++b) {
        auto *w=weights+b*matrix;
        make_weights(w,blocks,rows,stride,0);
        auto *set=inputs.data()+order[b%ring]*in_bytes;
        for (int g=0;g<groups;++g) for (int j=0;j<n;++j) {
            const auto *x=set+(n*g+order[j])*in_pitch;
            const auto offset=b*out_size+(n*g+order[n-1-j])*out_pitch+1;
            vec[b*positions+n*g+j]={x,outputs.data()+offset};
            oracle(blocks,w,stride,rows,x,refs.data()+offset);
        }
    }
    const u64 scores=u64(banks)*positions*rows;
    std::printf("{\"kind\":\"plan\",\"cpu\":%d,\"width\":%d,\"rows\":%d,\"inputs\":%d,"
                "\"banks\":%d,\"pairs\":%d,\"visits\":%d,\"input_step\":%d,\"seed\":%d,"
                "\"groups\":%d,\"ring\":%d,\"weight_bytes\":%zu,\"input_span\":%zu,"
                "\"original_panel\":%zu,\"triple_panel\":%zu,\"reference_scores\":%llu}\n",
                cpu,width,rows,positions,banks,pairs,visits,step,seed,groups,ring,matrix*banks,
                in_bytes*ring,size_t(blocks/2)*(128*8+64),triple::bytes(blocks,n),scores);
    auto run=[&](bool candidate) {
        std::fill(outputs.begin(),outputs.end(),empty);
        const auto t0=nanos();
        bool valid=true;
        for (int b=0;b<banks;++b) {
            const auto *w=weights+b*matrix;
            for (int g=0;g<groups;++g) {
                const auto *v=vec.data()+b*positions+n*g;
                valid&=candidate ? triple::product(blocks,w,stride,rows,v,n,scratch,sizeof scratch) :
                                     original(blocks,w,stride,rows,v);
            }
        }
        const auto ns=nanos()-t0;
        require(valid && ns>0,"benchmark fallback");
        match(outputs.data(),refs.data(),refs.size(),scores,candidate ? "triple" : "original");
        return ns;
    };
    run(false);
    run(true);
    for (int i=0;i<pairs;++i) {
        const bool triple_first=(i^(i>>1)^(i>>2)^seed)&1;
        u64 elapsed[2];
        elapsed[triple_first]=run(triple_first);
        elapsed[!triple_first]=run(!triple_first);
        require(one_cpu()==cpu,"CPU changed");
        std::printf("{\"kind\":\"pair\",\"id\":%d,\"first\":\"%s\",\"original_ns\":%llu,"
                    "\"triple_ns\":%llu}\n",i+1,triple_first ? "triple" : "original",elapsed[0],elapsed[1]);
        std::fflush(stdout);
    }
    require(compared==2*scores*(pairs+1),"score coverage");
    std::printf("{\"kind\":\"pass\",\"checked_scores\":%llu}\n",compared);
}
