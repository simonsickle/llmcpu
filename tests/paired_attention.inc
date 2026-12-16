#include "prefetch_attention.inc"

// Exercise the real split path with the controls from grouped_attention.inc.
// Compare partial maxima, sums and every value before the thread reduction.
static void check_paired_ranges(bool extended, int only_layout=-1, int heads=16, bool medium=false) {
    const char * mid=std::getenv("LLMCPU_KV512_MID");
    const bool use_mid=mid && !std::strcmp(mid,"1");
    const char * flag=std::getenv("LLMCPU_KV512");
    const char * extra=std::getenv("LLMCPU_KV512_LONG");
    const bool active=flag && !std::strcmp(flag,"1") && llmcpu_avx512() && llmcpu_use_f32() &&
                      (!extended || (extra && !std::strcmp(extra,"1")));
    constexpr int width=128, groups=8;
    GGML_ASSERT(heads==16 || heads==32);
    const int capacity=extended ? 8448 : 4352;
    auto * ctx=ggml_init({(extended ? 40u : 24u)<<20,nullptr,false});
    GGML_ASSERT(ctx);
    auto * q=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,width,1,heads);
    auto * k=ggml_new_tensor_3d(ctx,GGML_TYPE_F16,width,groups,capacity);
    auto * v=ggml_new_tensor_3d(ctx,GGML_TYPE_F16,width,groups,capacity);
    auto * m=ggml_new_tensor_1d(ctx,GGML_TYPE_F16,capacity);
    std::mt19937 rng(51879);
    auto sample=[&] { return (int(rng()%2049)-1024)/512.f; };
    for (int i=0; i<width*heads; ++i) static_cast<float *>(q->data)[i]=sample();
    for (auto * x : {k,v}) {
        auto * data=static_cast<ggml_fp16_t *>(x->data);
        for (int i=0; i<width*groups*capacity; ++i)
            data[i]=ggml_fp32_to_fp16(i%97 ? sample() : -0.0f);
        std::swap(x->ne[1],x->ne[2]);
        std::swap(x->nb[1],x->nb[2]);
    }
    ggml_tensor dst{};
    dst.type=GGML_TYPE_F32;
    dst.src[0]=q;
    dst.src[1]=k;
    dst.src[2]=v;
    dst.ne[0]=width; dst.ne[1]=heads; dst.ne[2]=dst.ne[3]=1;
    dst.nb[0]=4; dst.nb[1]=4*width; dst.nb[2]=dst.nb[3]=4*width*heads;

    struct Case {
        int columns, visible;
        bool masked, capped, eligible;
        int hole=-1, layout=0;
        ggml_fp16_t hole_value=0xfc00;
    };
    constexpr Case middle[]={
        {1024,1024,true,false,false},
        {1025,1024,true,false,false},
        {1025,1025,true,false,true},
        {1280,1024,true,false,false},
        {1280,1025,true,false,true},
        {1536,1529,true,false,true},
        {2048,1025,true,false,true},
        {2048,2048,true,false,true},
        {2048,2048,false,false,false},
        {2048,2048,true,true,false},
        {2048,2048,true,false,false,1024},
        {2048,2048,true,false,false,1024,0,0x8000},
        {2048,2048,true,false,false,1024,0,0xbc00},
        {2048,2048,true,false,true,1023},
        {2048,2048,true,false,true,1025},
        {1792,1792,true,false,true,1025,1},
        {1792,1792,true,false,true,1025,2},
        {1792,1792,true,false,true,1025,3},
        {2049,2048,true,false,false},
        {2049,2049,true,false,true},
    };
    constexpr Case regular[]={
        {768,517,true,false,false},
        {2048,2048,true,false,true},
        {2304,2048,true,false,false},
        {2304,2049,true,false,true},
        {2304,2304,false,false,false},
        {2304,2304,true,true,false},
        {3584,3584,true,false,true},
        {3840,3585,true,false,true},
        {4096,2048,true,false,false},
        {4096,2049,true,false,true}, // entire trailing chunks can be masked
        {4096,4096,true,false,true},
        {4352,4096,true,false,false}, // padding beyond the original limit
    };
    constexpr Case longer[]={
        {4097,4096,true,false,false},
        {4097,4097,true,false,true},
        {4352,4097,true,false,true},
        {6144,6144,true,false,true},
        {8192,4096,true,false,false},
        {8192,4097,true,false,true}, // entire trailing chunks can be masked
        {8192,8192,true,false,true},
        {8192,8192,true,true,false},
        {8192,8192,false,false,false},
        {8192,8192,true,false,false,2048},
        {8192,8192,true,false,false,4096},
        {8192,8192,true,false,true,4095},
        {8192,8192,true,false,true,4097},
        {8193,8193,true,false,false},
        {8448,8192,true,false,false},
        {8192,8192,true,false,true,4095,1},
        {8192,8192,true,false,true,4095,2},
        {8192,8192,true,false,true,4095,3},
    };
    // The second pair of queries shares the first pair's KV head. Check the
    // visibility bit patterns at both thresholds and the extended limit.
    constexpr Case four_per_key[]={
        {2049,2049,true,false,true},
        {2304,2304,true,false,false,2048},
        {2304,2304,true,false,false,2048,0,0x8000}, // negative zero
        {2304,2304,true,false,false,2048,0,0xbc00}, // finite additive mask
        {4096,4096,true,false,true,2047},
        {4096,4096,true,false,true,2049},
        {4097,4097,true,false,false,4096,0,0x8000},
        {4352,4352,true,false,false,4096,0,0xbc00},
    };
    constexpr Case four_long[]={
        {4352,4352,true,false,true},
        {8191,8191,true,false,true,4098},
        {8192,8192,true,false,false,2048,0,0x8000},
        {8192,8192,true,false,false,2048,0,0xbc00},
        {8192,8192,true,false,false,4096,0,0x8000},
        {8192,8192,true,false,false,4096,0,0xbc00},
    };
    const auto * cases=medium ? middle : extended ? longer : regular;
    const int common=medium ? int(std::size(middle)) :
                     extended ? int(std::size(longer)) : int(std::size(regular));
    const auto * four=extended ? four_long : four_per_key;
    const int extra_count=extended ? int(std::size(four_long)) : int(std::size(four_per_key));
    const int count=common+(heads==32 ? extra_count : 0);
    alignas(64) float scratch[4096];
    int chunks=0, selected=0;
    for (int workers=1; workers<=5; ++workers) for (int j=0; j<count; ++j) {
        const auto & c=j<common ? cases[j] : four[j-common];
        if (only_layout>=0 && only_layout!=c.layout) continue;
        const bool enabled=c.columns<=2048 ? use_mid && heads==16 && workers==3 :
                           heads==32 ? workers==3 : workers<=4;
        k->ne[1]=v->ne[1]=m->ne[0]=c.columns;
        // The extra allocation permits independent K and V position strides.
        k->nb[1]=2*width*groups+((c.layout&1) ? 34 : 0);
        v->nb[1]=2*width*groups+((c.layout&2) ? 62 : 0);
        GGML_ASSERT(c.columns*k->nb[1]<=k->nb[3] && c.columns*v->nb[1]<=v->nb[3]);
        dst.src[3]=c.masked ? m : nullptr;
        const float params[]={1.f/std::sqrt(float(width)),0.f,c.capped ? 5.f : 0.f};
        std::memcpy(dst.op_params,params,sizeof(params));
        auto * mask=static_cast<ggml_fp16_t *>(m->data);
        for (int i=0; i<c.columns; ++i) {
            // Include a masked interior span, a short final tile and masked padding.
            const bool gap=!extended && i>=423 && i<501;
            mask[i]=ggml_fp32_to_fp16(i>=c.visible || gap ? -INFINITY : 0.f);
        }
        if (c.hole>=0) mask[c.hole]=c.hole_value;
        const int chunk=(c.columns+workers-1)/workers;
        const int record=width+2, stride=record*workers;
        std::vector<float> base(stride*heads+9,3.f), result=base;
        for (int worker=0; worker<workers; ++worker) {
            ggml_compute_params p{};
            p.ith=worker; p.nth=workers;
            p.wdata=scratch; p.wsize=sizeof(scratch);
            const int begin=worker*chunk, end=std::min(begin+chunk,c.columns);
            const int at=worker*record+5;
            p.use_ref=true;
            const bool ref=llmcpu_kv_chunk(&p,&dst,begin,end,base.data()+at,stride,false);
            p.use_ref=false;
            const bool used=llmcpu_kv_chunk(&p,&dst,begin,end,result.data()+at,stride,false);
            if (ref || used!=(active && enabled && c.eligible) ||
                    std::memcmp(base.data(),result.data(),base.size()*sizeof(float))) {
                std::fprintf(stderr,"Paired KV mismatch with %d heads at case %d, %d columns, %d visible, worker %d of %d\n",
                             heads,j,c.columns,c.visible,worker,workers);
                std::exit(1);
            }
            selected+=used;
            ++chunks;
        }
    }
    ggml_free(ctx);
    std::printf("%s KV matched all %d chunks, %d used AVX-512.\n",
                heads==32 ? (extended ? "Four-query long" : "Four-query") :
                (extended ? "Long" : "Paired"),chunks,selected);
}

static void check_paired_attention() {
    check_paired_ranges(false);
    check_paired_ranges(false,-1,16,true);
    check_paired_ranges(true);
    for (int layout=0; layout<4; ++layout) check_prefetch_attention(layout);
    check_paired_ranges(false,-1,32);
    check_paired_ranges(true,-1,32);
    for (int layout=0; layout<4; ++layout) check_prefetch_attention(layout,32);
    check_other_kv_heads();
}
