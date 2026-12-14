static void check_consensus() {
    using Tokens=std::vector<int32_t>;
    for (size_t n=0; n<=97; ++n) {
        Tokens a(n+1), b(n+2);
        for (size_t i=0; i<n; ++i) a[i+1]=b[i+2]=int32_t(i*179);
        for (size_t shared=0; shared<=n; ++shared) {
            if (shared<n) b[n+1-shared] ^= 1;
            if (llmcpu_equal_suffix(a.data()+a.size(),b.data()+b.size(),n) != shared) {
                std::fprintf(stderr,"suffix comparison failed, length %zu tail %zu\n",n,shared);
                std::exit(1);
            }
            if (shared<n) b[n+1-shared] ^= 1;
        }
    }
    const auto propose=[](const Tokens & p,size_t limit=16) {
        const auto m=llmcpu::consensus(p,2,{},limit);
        if (m.start>p.size() || m.count>p.size()-m.start || m.count>limit) std::exit(1);
        return Tokens(p.begin()+m.start,p.begin()+m.start+m.count);
    };
    if (!propose({}).empty() || !propose({1,2,3,4,1}).empty() ||
        !propose({1,2,3,4,1,2,4,3,1}).empty() ||
        propose({1,2,3,4,1,2,3,5,1}) != Tokens{3} ||
        propose({1,2,3,4,1,2,3,4,100,1}) != Tokens{3,4} ||
        propose({1,2,3,4,1,2,3,4,100,1},1) != Tokens{3} ||
        !propose({1,2,3,4,1,2,3,4,100,1},0).empty() ||
        propose({1,2,7,4,1,2,7,5,1,2,7,8,1,2,8,7,1}) != Tokens{7} ||
        propose({0,1,2,4,9,1,2,7,0,1}) != Tokens{4}) {
        std::fprintf(stderr,"quorum or short-match rule failed\n");
        std::exit(1);
    }
    // At the second column there is a majority among the three surviving
    // matches but only two of the original four agree on both tokens.
    if (propose({1,2,5,6,1,2,5,6,1,2,5,7,1,2,8,6,100,1}) != Tokens{5})
        std::exit(1);
    const Tokens ids{0,1,2,3,4,5,6,7,8,9,0,1};
    for (size_t limit=0; limit<=31; ++limit) {
        Tokens neural{3,4};
        const size_t n=llmcpu::extend_neural(ids,2,neural,limit);
        if (n != (limit>2 ? std::min<size_t>(3,limit-2) : 0) ||
            !std::equal(neural.begin(),neural.end(),ids.begin()+3)) std::exit(1);
    }
    for (Tokens neural : {Tokens{}, Tokens(8,2), Tokens{2,3}, Tokens{3,4,9}}) {
        const auto before=neural;
        if (llmcpu::extend_neural(ids,2,neural,31) || neural!=before) std::exit(1);
    }
    std::puts("AVX2 common suffix, prefix quorum, speculation limits and neural extension passed.");
}
