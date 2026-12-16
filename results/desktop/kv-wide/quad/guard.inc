#include <cstdio>
#include <random>
#include <vector>

namespace {
void check(bool ok, const char * label) {
    if (!ok) {
        std::fprintf(stderr,"FAIL quad guard %s\n",label);
        std::exit(2);
    }
}
void match(const std::vector<float> & a,const std::vector<float> & b,const char * label) {
    check(a.size()==b.size(),"guard vector sizes");
    for (size_t i=0;i<a.size();++i) if (std::memcmp(&a[i],&b[i],sizeof(float))) {
        std::fprintf(stderr,"FAIL quad guard %s at %zu %a vs %a\n",label,i,a[i],b[i]);
        std::exit(2);
    }
}
}

extern "C" int quad_guard(int on) {
    ggml_cpu_init();
    check(!quad_mode(-2,1) && !quad_mode(-1,1) && !quad_mode(3,0) && !quad_mode(1,2),
          "invalid mode");
    for (int mode=0;mode<3;++mode) check(quad_mode(mode,1)==on,"dispatch");
    if (!on) {
        std::puts("PASS four-head dispatch disabled");
        return 0;
    }
    using namespace quad;
    constexpr int capacity=4352, workers=3, record=width+2, stride=record*workers+7;
    int chunks=0, shapes=0;
    uint64_t compared=0, score_rows=0;
    std::mt19937 rng(20261216);
    auto sample=[&] { return (int(rng()%2049)-1024)/512.f; };
    for (int layout=0;layout<2;++layout) {
        auto * ctx=ggml_init({28u<<20,nullptr,false});
        check(ctx,"arena");
        auto * q=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,width+3,1,heads);
        q->ne[0]=width;
        auto * m=ggml_new_tensor_1d(ctx,GGML_TYPE_F16,capacity);
        auto matrix=[&](int pad) {
            auto * t=ggml_new_tensor_3d(ctx,GGML_TYPE_F16,width+pad,
                         layout?groups:capacity,layout?capacity:groups);
            if (layout) {
                std::swap(t->ne[1],t->ne[2]);
                std::swap(t->nb[1],t->nb[2]);
            }
            t->ne[0]=width;
            return t;
        };
        auto * k=matrix(layout?5:2);
        auto * v=matrix(layout?3:7);
        auto * mp=static_cast<ggml_fp16_t *>(m->data);
        ggml_tensor dst{};
        dst.type=GGML_TYPE_F32;
        dst.src[0]=q; dst.src[1]=k; dst.src[2]=v; dst.src[3]=m;
        dst.ne[0]=width; dst.ne[1]=heads; dst.ne[2]=dst.ne[3]=1;
        dst.nb[0]=4; dst.nb[1]=4*width; dst.nb[2]=dst.nb[3]=4*width*heads;
        const float params[]={1.f/std::sqrt(float(width)),0.f,0.f};
        std::memcpy(dst.op_params,params,sizeof(params));
        alignas(64) float scratch[4096]{};
        ggml_compute_params p{};
        p.nth=workers; p.wdata=scratch; p.wsize=sizeof(scratch);

        // Poison masked KV locations. Include wholly masked chunks, runs of all
        // lengths 1..49, ties, uniform queries, and alternating running maxima.
        struct Fixture {int columns, visible, pattern;};
        constexpr Fixture fixtures[]={{2304,2049,0},{2304,2304,1},{3584,3584,2},
                                      {3840,3585,3},{4096,4096,4},{4096,2060,5}};
        for (const auto & f:fixtures) {
            const int cols=f.columns;
            k->ne[1]=v->ne[1]=m->ne[0]=cols;
            for (int h=0;h<heads;++h) {
                auto * qh=reinterpret_cast<float *>(static_cast<char *>(q->data)+h*q->nb[2]);
                for (int j=0;j<width;++j) qh[j]=f.pattern==2 ? -0.f :
                    (f.pattern==4 ? (j==0 ? (h%2?2.f:-1.f) : 0.f) : sample());
            }
            for (int i=0;i<cols;++i) {
                bool hidden=i>=f.visible || (f.pattern==3 && i<1664) ||
                    (f.pattern==0 && i>=423 && i<501);
                mp[i]=hidden?0xfc00:0;
            }
            if (f.pattern==1) {
                for (int last=1,run=1;run<=49;++run,last+=run+1) mp[last]=0xfc00;
            }
            for (int g=0;g<groups;++g) for (int i=0;i<cols;++i) {
                auto at=[&](ggml_tensor * t) {
                    return reinterpret_cast<ggml_fp16_t *>(static_cast<char *>(t->data)+
                                                           g*t->nb[2]+i*t->nb[1]);
                };
                auto * x=at(k), * y=at(v);
                for (int j=0;j<width;++j) {
                    float key=f.pattern==4 ? (j==0 ? (i%2 ? i : -i)/128.f : 0.f) : sample();
                    x[j]=mp[i]?0x7e00:ggml_fp32_to_fp16(key);
                    y[j]=mp[i]?0x7e00:ggml_fp32_to_fp16((i+j)%97?sample():-0.f);
                }
            }
            p.ith=0;
            check(eligible(&p,&dst),"fixture admission");
            ++shapes;
            auto reject=[&](const char * label) { check(!eligible(&p,&dst),label); };
            p.use_ref=true; reject("reference"); p.use_ref=false;
            for (int count:{1,2,4}) {p.nth=count; reject("workers");}
            p.nth=workers;
            mp[2048]=0xfc00; reject("only padding at 2049"); mp[2048]=0;
            for (int bad:{2048,4352}) {
                k->ne[1]=v->ne[1]=m->ne[0]=bad; reject("range");
                k->ne[1]=v->ne[1]=m->ne[0]=cols;
            }
            for (int slot=4;slot<=7;++slot) {
                dst.src[slot]=m; reject("optional operand"); dst.src[slot]=nullptr;
            }
            dst.src[3]=nullptr; reject("missing mask"); dst.src[3]=m;
            q->ne[2]=16; reject("old pairing"); q->ne[2]=heads;
            v->ne[2]=7; reject("different groups"); v->ne[2]=groups;
            q->ne[1]=2; reject("prefill"); q->ne[1]=1;
            dst.op_params[2]=0x3f800000; reject("softcap"); dst.op_params[2]=0;
            dst.op_params[1]=0x3f800000; reject("slope"); dst.op_params[1]=0;
            check(eligible(&p,&dst),"restored fixture");

            std::vector<float> plain(stride*heads+19,3.75f), paired=plain, quad4=plain, fast=plain;
            const int span=(cols+workers-1)/workers;
            for (int w=0;w<workers;++w) {
                const int begin=w*span, end=std::min(begin+span,cols), at=5+w*record;
                p.ith=w;
                p.use_ref=true;
                check(!llmcpu_kv_chunk(&p,&dst,begin,end,plain.data()+at,stride,false),"plain");
                p.use_ref=false;
                check(kvwide_mode(1,1),"paired gate");
                check(llmcpu_kv_chunk(&p,&dst,begin,end,paired.data()+at,stride,true),"paired");
                uint64_t pair_hits[4]{}, rows[2]{}, quiet[2]{};
                kvwide_counts(pair_hits);
                check(chunk<true>(&dst,begin,end,quad4.data()+at,stride,rows),"quad");
                check(chunk<false>(&dst,begin,end,fast.data()+at,stride,quiet),"quad quiet");
                const uint64_t visible=std::count(mp+begin,mp+end,0), expected=groups*visible;
                check(rows[0]==expected && rows[1]==expected && !quiet[0] && !quiet[1] &&
                      !pair_hits[0] && !pair_hits[1] && pair_hits[2]==2*expected && pair_hits[3]==2*expected,
                      "masked row coverage");
                match(plain,paired,"pair partial");
                match(plain,quad4,"counted partial");
                match(plain,fast,"uncounted partial");
                score_rows+=rows[0];
                compared+=heads*record;
                ++chunks;
            }
            uint64_t counts[2]{};
            mp[2048]=ggml_fp32_to_fp16(-1.f);
            check(!chunk<true>(&dst,2048,2049,quad4.data(),stride,counts),"finite mask");
            mp[2048]=0;
            auto * x=reinterpret_cast<ggml_fp16_t *>(static_cast<char *>(k->data)+2048*k->nb[1]);
            x[0]=0x7e00;
            check(!chunk<true>(&dst,2048,2049,quad4.data(),stride,counts),"nonfinite key");
            check(!chunk<true>(&dst,-1,0,quad4.data(),stride,counts),"negative index");
            check(!chunk<true>(&dst,1,2,quad4.data(),record-1,counts),"short record");
        }
        ggml_free(ctx);
    }
    check(shapes==12 && chunks==36 && compared==149760,"full guard");
    std::printf("PASS four-head attention %d layouts and masks, %d chunks, %llu FP32 per arm, %llu rows\n",
                shapes,chunks,(unsigned long long)compared,(unsigned long long)score_rows);
    return 0;
}
