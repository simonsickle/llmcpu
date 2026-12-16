// Scalar oracle written in terms of the b13171 FP32 reduction, independently
// of AVX-512 packing. Build without reassociation or implicit contraction.
static float dot(const ggml_fp16_t * key,const float * q) {
    float part[4][8]{};
    for (int x=0;x<D;++x) {
        auto & acc=part[(x/8)%4][x%8];
        acc=std::fma(_cvtsh_ss(key[x]),q[x],acc);
    }
    float sum[8];
    for (int i=0;i<8;++i)
        sum[i]=(part[0][i]+part[1][i])+(part[2][i]+part[3][i]);
    for (int i=0;i<4;++i) sum[i]=sum[i]+sum[i+4];
    return (sum[0]+sum[2])+(sum[1]+sum[3]);
}

static void oracle() {
    using namespace kv512::look;
    constexpr int block=48;
    using Scores=std::array<float,2*block+16>;
    using Sums=std::array<float,2*D+16>;
    constexpr ggml_fp16_t limits[]={0,0x8000,1,0x8001,0x03ff,0x83ff,0x0400,0x8400,
                                     0x7bff,0xfbff,0x3c00,0xbc00};
    int scores_checked=0, values_checked=0;
    for (int pitch16:{1024,259}) for (int kind=0;kind<5;++kind) {
        // Permit unaligned inputs and an odd stride. All typed pointers
        // still have their required natural alignment.
        std::vector<ggml_fp16_t> keys(1+(block-1)*pitch16+D), vals(keys.size());
        alignas(64) float queries[2*D+1];
        float * q=queries+1;
        kv_step steps[block]{};
        uint32_t seed=uint32_t(kind+77);
        auto gen=[&]() {
            seed^=seed<<13; seed^=seed>>17; seed^=seed<<5;
            return seed;
        };
        auto fp16=[&]() -> ggml_fp16_t {
            if (kind==3) return limits[gen()%12];
            if (kind==2) return ggml_fp16_t(gen()&0x8000);
            if (kind==4) return ggml_fp16_t((gen()&0x83ff)|0x3800);
            return ggml_fp16_t((gen()&0x8fff)|0x3000);
        };
        for (int x=0;x<2*D;++x) {
            const float sample=float(int(gen()%2000003)-1000001)/1000003.f;
            q[x]=kind==1 ? (x%2 ? -1.0000001f : 1.f) :
                 kind==2 ? (x%2 ? -0.f : 0.f) : sample;
        }
        for (int i=0;i<block;++i) {
            auto * k=keys.data()+1+i*pitch16;
            auto * v=vals.data()+1+i*pitch16;
            for (int x=0;x<D;++x) { k[x]=fp16(); v[x]=fp16(); }
            if (kind==1)
                for (int x=1;x<D;x+=2) k[x]=k[x-1];
            auto & t=steps[i];
            t.value=reinterpret_cast<const char *>(v);
            for (int h=0;h<2;++h) {
                const bool changed=kind==4 || (i+h)%5==0;
                t.changed|=changed;
                t.scale[h]=changed ? (i ? .637f+.11f*h : 0.f) : 1.f;
                t.add[h]=changed ? 1.f : (i%3 ? .3257f+.174f*h : 0.f);
            }
        }
        Scores expected;
        expected.fill(-53.75f);
        Sums start;
        start.fill(7.125f);
        for (int x=0;x<2*D;++x)
            start[7+x]=kind==2 ? -0.f : float(int(gen()%109)-54)/19.f;
        Sums sums=start;
        for (int n=1;n<=block;++n) {
            const int i=n-1;
            const auto & t=steps[i];
            for (int h=0;h<2;++h) {
                expected[3+2*i+h]=dot(keys.data()+1+i*pitch16,q+h*D);
                for (int x=0;x<D;++x) {
                    float & acc=sums[7+h*D+x];
                    if (t.changed) acc=acc*t.scale[h];
                    acc=std::fma(_cvtsh_ss(vals[1+i*pitch16+x]),t.add[h],acc);
                }
            }
            for (int arm=0;arm<4;++arm) {
                const size_t stride=2*size_t(pitch16);
                const auto & f=kv512::look::select(arm,stride,stride);
                const int plain=(arm==1 || arm==2) ? 1 : 0;
                need(&f==&table[stride==2048 ? arm : plain],"selection");
                need(&kv512::look::select(arm,2048,518)==&table[plain] &&
                     &kv512::look::select(arm,518,2048)==&table[plain],"different strides");
                Scores actual;
                actual.fill(-53.75f);
                Sums work=start;
                f.scores(n,actual.data()+3,reinterpret_cast<const char *>(keys.data()+1),q,stride);
                f.values(n,work.data()+7,steps);
                if (std::memcmp(expected.data(),actual.data(),expected.size()*sizeof(float)) ||
                    std::memcmp(sums.data(),work.data(),sums.size()*sizeof(float))) {
                    std::fprintf(stderr,"Oracle mismatch arm=%d n=%d bytes=%zu kind=%d\n",
                                 arm,n,stride,kind);
                    std::exit(1);
                }
            }
            scores_checked+=2*n;
            values_checked+=2*D;
        }
    }
    std::printf("PASS scalar oracle %d scores and %d value coordinates per arm\n",scores_checked,values_checked);
}

static void guards() {
    oracle();
    auto layer=std::make_unique<Layer>();
    constexpr int shapes[][3]={
        {2304,2049,0},{2304,2050,1},{2304,2304,2},{2560,2465,3},
        {3328,3295,1},{3584,3584,2},{3840,3585,0},{4096,2049,3},
        {4096,4096,0},{4096,4095,1},{4096,2732,3},{4096,2733,0},
        {2304,2051,4},{3840,3585,4},{4096,2049,4},{4096,4096,4}
    };
    int records=0;
    for (auto & c:shapes) {
        layer->set(c[0],c[1],records,c[2]);
        if (c[2]==4) {
            // Fragment the run into all possible 1..48 lengths. Nothing in
            // the skipped positions is valid for floating-point operations.
            for (int j=1,row=1;j<=48;++j,row+=j+1) {
                layer->mask[row]=0xfc00;
                for (int x=row*G*D;x<(row+1)*G*D;++x)
                    layer->key[x]=layer->value[x]=0x7e01;
            }
            layer->mask[1427]=0x8000;
            layer->mask[1451]=0xbc00;
            layer->mask[1473]=0x3000;
        }
        Part ref;
        ref.fill(-33.5f);
        std::array<Part,3> cmp;
        cmp.fill(ref);
        for (int worker=0;worker<workers;++worker) {
            need(layer->split(0,worker,ref),"reference");
            for (int arm=1;arm<4;++arm) {
                auto & x=cmp[arm-1];
                need(layer->split(arm,worker,x) && same(x,ref),"changed worker partials");
            }
            const int chunk=(c[0]+workers-1)/workers;
            for (int head=0;head<H;++head) {
                const auto * r=ref.data()+16+head*pitch+worker*step;
                if (worker*chunk>=c[1]) {
                    need(r[0]==-INFINITY && r[1]==0.f,"empty chunk");
                    for (int d=0;d<D;++d) need(r[2+d]==0.f,"empty sum");
                } else {
                    need(std::isfinite(r[0]) && r[1]>=1.f,"visible sum");
                    for (int d=0;d<D;++d) need(std::isfinite(r[2+d]),"visible coordinate");
                }
            }
            ++records;
        }
    }
    int declined=0;
    auto rejects=[&]() {
        for (int arm=0;arm<4;++arm) {
            Part x,y;
            x.fill(9.25f); y=x;
            need(!layer->split(arm,0,y) && same(x,y),"unexpected store");
            ++declined;
        }
    };
    layer->set(2048,2048,17,0);
    rejects();
    layer->set(2304,2049,17,0);
    layer->mask[2048]=0xfc00;
    rejects();
    layer->mask[2048]=0;
    const float cap_value=5.f;
    std::memcpy(layer->dst.op_params+2,&cap_value,sizeof(cap_value));
    rejects();
    layer->set(2304,2049,17,0);
    layer->q.ne[2]=14;
    rejects();
    layer->q.ne[2]=16;
    // A nonfinite score in the first pair declines before any writes.
    const auto first=layer->key[0];
    layer->key[0]=0x7e05;
    rejects();
    layer->key[0]=first;
    // A late decline may have emitted earlier pairs. Production overwrites
    // this worker's partials on fallback. Require the exact original write
    // footprint, including untouched columns, padding, and the last pair.
    Part original, expected;
    original.fill(9.25f);
    expected=original;
    need(layer->split(0,0,original),"clean late control");
    for (int h=0;h<H-2;++h) {
        const int offset=16+h*pitch;
        std::copy_n(original.data()+offset,step,expected.data()+offset);
    }
    const auto last=layer->key[(G-1)*D];
    layer->key[(G-1)*D]=0x7e05;
    for (int arm=0;arm<4;++arm) {
        Part out;
        out.fill(9.25f);
        need(!layer->split(arm,0,out) && same(out,expected),"late decline footprint");
        ++declined;
    }
    layer->key[(G-1)*D]=last;
    std::printf("PASS %d worker chunks, %d FP32 per arm, %d explicit declines\n",records,records*H*step,declined);
}
