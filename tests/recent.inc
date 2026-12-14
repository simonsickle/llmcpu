static void check_score_gap() {
    std::mt19937 rng(17731);
    auto check=[](int n,const float * scores) {
        float best=-INFINITY, next=-INFINITY;
        bool invalid=false;
        for (int j=0;j<n;++j) {
            invalid |= std::isnan(scores[j]);
            if (scores[j]>best) {
                next=best;
                best=scores[j];
            } else next=std::max(next,scores[j]);
        }
        const float want=!invalid && std::isfinite(best) && std::isfinite(next) ? best-next : -1.f;
        GGML_ASSERT(llmcpu_score_gap(n,scores)==want);
    };
    for (int n=0;n<=257;++n) {
        std::vector<float> values(n+2,-INFINITY);
        auto * data=values.data()+1;
        check(n,data);
        if (!n) continue;
        data[n-1]=-3.f;
        check(n,data);
        for (int t=0;t<8;++t) {
            for (int i=0;i<n;++i) data[i]=int(rng()%1201)-600.f;
            check(n,data);
        }
        for (int j=0;j<n;++j) {
            const auto saved=data[j];
            data[j]=std::numeric_limits<float>::quiet_NaN();
            check(n,data);
            data[j]=INFINITY;
            check(n,data);
            data[j]=saved;
        }
    }
    for (int n : {200058,201024,248320}) {
        std::vector<float> data(n,-INFINITY);
        data[1]=4.5f;
        for (int index : {33,64,4096,n-1}) {
            data[index]=5.f;
            check(n,data.data());
            data[index]=4.5f;
            check(n,data.data());
            data[index]=-INFINITY;
        }
    }
    std::puts("Target score margins match scalar scans, ties, masks, NaNs and partial vectors.");
}

static void check_recent_pages() {
    check_score_gap();
    using Recent=llmcpu::RecentHistory;
    std::mt19937 r(711);
    Recent history;
    for (int n : {2048, 5440, 200058, 248320, 1048576}) for (int keep : {0,8,512,4096}) {
        if (n<keep+1536) continue;
        if (n%8 && history.reset(n,keep)) std::exit(2);
        if (!history.reset(n,keep,n%8!=0)) std::exit(2);
        std::vector<float> logits(n+1);
        Recent::Page want,got;
        want.fill(INT32_MIN);
        for (int i=0; i<n; i++) {
            const float v=i%307==0 ? -INFINITY : float(int(r()%100001)-70000)*.00023f;
            logits[i+1]=v;
            if (i<keep || i>=n-512) continue;
            const int offset=i-keep;
            auto & best=want[offset%1024];
            const auto id=Recent::key(v,offset/1024);
            if (id>best) best=id;
        }
        history.collect(logits.data()+1,got);
        if (got!=want) std::exit(2);
        std::vector<int> ordered;
        for (int i=0; i<1024; ++i) ordered.push_back(i);
        std::sort(ordered.begin(),ordered.end(),[&](int a,int b) {
            return want[a]==want[b] ? a>b : want[a]>want[b];
        });
        history.observe(logits.data()+1);
        std::vector<int32_t> prompt={-1,n-1,n+2,keep+17,keep+17,0};
        auto ids=history.build(prompt,keep+19);
        if (ids.observations!=1) std::exit(2);
        std::vector<bool> chosen(n,false);
        std::fill_n(chosen.begin(),keep,true);
        std::fill_n(chosen.end()-512,512,true);
        chosen[0]=chosen[keep+17]=chosen[keep+19]=true;
        for (int i=0; i<Recent::picks; ++i) {
            const int c=ordered[i];
            chosen[keep+c+(want[c]&1023)*1024]=true;
        }
        for (int group : {1,8}) {
            if (n%group) {
                if (!ids.tiled.empty()) std::exit(2);
                continue;
            }
            int pos=0;
            for (int j=0; j<n; j+=group) {
                if (!std::count(chosen.begin()+j,chosen.begin()+j+group,true)) continue;
                if (pos>=ids.count(group) || ids.row(pos++,group)!=j) std::exit(2);
            }
            if (ids.count(group)!=pos || ids.row(pos,group)!=n) std::exit(2);
        }
        if (!history.reset(n,keep,n%8!=0) || history.build({},-1).count(1)!=keep+512) std::exit(2);
    }
    // A mask can remove every entry in a column or every candidate
    // outside the fixed prefix. Do not back-fill the missing choices.
    if (!history.reset(8192,512)) std::exit(2);
    std::vector<float> pruned(8192,-INFINITY);
    history.observe(pruned.data());
    if (!history.build({},-1).single.empty()) std::exit(2);
    pruned[4097]=1.f;
    pruned[4097+1024]=2.f;
    pruned[7679]=-std::numeric_limits<float>::max();
    pruned[6304]=std::numeric_limits<float>::infinity();
    history.observe(pruned.data());
    auto filtered=history.build({3840,3840},4033);
    if (filtered.single!=std::vector<int>({3840,4033,5121,7679}) ||
        filtered.tiled!=std::vector<int>({3840,4032,5120,7672})) std::exit(2);
    for (int i=0; i<Recent::rounds; ++i) {
        std::fill(pruned.begin(),pruned.end(),-INFINITY);
        history.observe(pruned.data());
    }
    if (!history.build({},-1).single.empty()) std::exit(2);
    // A capped target applies tanh after the projection. The mask
    // becomes a finite floor, including on a partial Inkling page.
    if (!history.reset(8197,512,true)) std::exit(2);
    const float floor=-30.12531f;
    pruned.assign(8197,floor);
    history.observe(pruned.data(),floor);
    if (!history.build({},-1).single.empty()) std::exit(2);
    pruned[7684]=0.f;
    pruned[7319]=std::nextafter(floor,0.f);
    history.observe(pruned.data(),floor);
    if (history.build({},-1).single!=std::vector<int>({7319,7684})) std::exit(2);
    history.reset(8192,0);
    std::vector<float> scores(8192,-10.f);
    for (int i=0; i<=Recent::rounds; ++i) {
        scores[6200]=i==0 ? 100.f : -50.f;
        history.observe(scores.data());
    }
    const auto rows=history.build({},-1);
    if (rows.observations!=Recent::rounds || std::binary_search(rows.single.begin(),rows.single.end(),6200)) std::exit(2);
    if (history.reset(2048,1024) || history.reset(16384,7) || history.reset(1048584,0)) std::exit(2);
    std::puts("Recent MTP page selection, partial pages, tiled boundaries, expiry and reset match the scalar oracle.");
}
