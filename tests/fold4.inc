// Pack independent codes into standard GGUF rows and the upstream
// tiled kernel's inputs. The vector-dot path uses another FP32 order.
static void fold4_reference(tiled_ws & ref, block_q4_K * weights, block_q8_K * inputs,
                            int m, int n, int blocks, std::mt19937 & gen) {
    std::memset(&ref,0,sizeof(ref));
    auto & a=ref.src0;
    auto & y=ref.src1;
    for (int k=0; k<blocks; ++k) {
        for (int i=0; i<m; ++i) {
            auto & w=weights[i*blocks+k];
            w={};
            const uint16_t d[]={uint16_t((gen()&0x8000)|(0x1300+gen()%0x1600)),
                                uint16_t((gen()&0x8000)|(0x1500+gen()%0x1600))};
            std::memcpy(&w,d,sizeof(d));
            a.d[i]=ggml_fp16_to_fp32(d[0]);
            a.dmin[i]=ggml_fp16_to_fp32(d[1]);
            for (int s=0; s<8; ++s) {
                const int scale=i ? gen()%64 : 63, minval=i ? gen()%64 : 63;
                a.scales[8*i+s]=scale;
                a.mins[8*i+s]=minval;
                if (s<4) {
                    w.scales[s]=uint8_t(scale);
                    w.scales[s+4]=uint8_t(minval);
                } else {
                    w.scales[s-4]|=uint8_t((scale>>4)<<6);
                    w.scales[s]|=uint8_t((minval>>4)<<6);
                    w.scales[s+4]=uint8_t((scale&15)|((minval&15)<<4));
                }
                for (int j=0; j<32; ++j) {
                    const uint8_t code=i ? uint8_t(gen()%16) : 15;
                    a.q[i*256+s*32+j]=code;
                    w.qs[(s/2)*32+j]|=uint8_t(code<<(4*(s%2)));
                }
            }
        }
        for (int j=0; j<n; ++j) {
            auto & x=inputs[j*blocks+k];
            x={};
            y.d[j]=x.d=float(int(gen()%4097)-2048)/16383.f;
            for (int l=0; l<256; ++l) {
                y.q[j*256+l]=x.qs[l]=j<2 ? (j ? 127 : -128) : int8_t(gen());
                x.bsums[l/16]+=x.qs[l];
            }
            // The prequantized format can carry arbitrary signed sums.
            if (j==3) std::fill_n(x.bsums,16,INT16_MIN);
            if (j==4) std::fill_n(x.bsums,16,INT16_MAX);
            for (int s=0; s<16; ++s) y.bsums[s*TILED_TILE_ROWS+j]=x.bsums[s];
        }
        tiled_repack_src0<32>(&a,m,1,0,false);
        for (int j=0; j<n; j+=16) {
            tiled_repack_src1(&y,j,1,false);
            for (int i=0; i<m; i+=16)
                tiled_run_microtile<32,true,0,false>(a,y,i,j,1,0,ref.acc,TILED_TILE_ROWS);
        }
    }
}

static void check_fold4() {
    const auto * stock=std::getenv("LLMCPU_STOCK");
    const auto * raw=std::getenv("LLMCPU_RAW_Q4");
    const auto * fold=std::getenv("LLMCPU_FOLD4");
    const bool active=(!stock || std::strcmp(stock,"1")) && (!raw || !std::strcmp(raw,"1")) &&
                      (!fold || !std::strcmp(fold,"1"));
    if (llmcpu_use_fold4()!=active) std::exit(2);
#ifdef LLMCPU_TEST_AVX2_ONLY
    if (llmcpu_avx512() || llmcpu_vnni()) std::exit(2);
#endif
    if (!active) return;
    struct alignas(64) Slot { unsigned char data[TILED_WS_SLOT]; };
    auto ws=std::make_unique<Slot>();
    auto ref=std::make_unique<tiled_ws>();
    std::mt19937 gen(751);
    struct Shape { int rows, tokens, blocks; };
    for (Shape shape : {Shape{8,8,1},{16,13,3},{24,16,35},{40,17,6},{72,32,4},{96,37,9},
                        {128,64,1},{168,129,20},{200,255,3},{256,256,2}}) {
        const int m=shape.rows, n=shape.tokens, b=shape.blocks, pitch=m+5;
        std::vector<block_q4_K> weights(m*b);
        std::vector<block_q8_K> x(n*b);
        std::vector<float> out(pitch*n);
        fold4_reference(*ref,weights.data(),x.data(),m,n,b,gen);
        check_folded_graphs(GGML_TYPE_Q4_K,m,n,b,weights.data(),x.data(),*ref);
        check_folded_routes(llmcpu_fold4_routed,m,n,b,weights.data(),x.data(),*ref,ws->data);
        auto ctx=ggml_init({ggml_tensor_overhead()*5,nullptr,true});
        if (!ctx) std::exit(2);
        auto * w=ggml_new_tensor_2d(ctx,GGML_TYPE_Q4_K,256*b,m);
        auto * q=ggml_new_tensor_2d(ctx,GGML_TYPE_Q8_K,256*b,n);
        auto * f=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,256*b,n);
        auto * dst=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,m,n);
        w->data=weights.data();
        q->data=x.data();
        float dummy=0;
        f->data=&dummy; // GGML has already converted the floats into p.wdata.
        dst->data=out.data()+2;
        dst->nb[1]=pitch*sizeof(float);
        dst->src[0]=w;
        const size_t bytes=x.size()*sizeof(x[0]);
        for (auto * src : {q,f}) for (int tail : {0,2,16}) {
            dst->src[1]=src;
            ggml_compute_params p{};
            p.nth=7;
            p.wdata=src==f ? x.data() : nullptr;
            p.wsize=src==f ? bytes-1 : 0;
            std::fill(out.begin(),out.end(),-73.5f);
            auto run=[&](void * buf,size_t cap,int rows,int tokens) {
                return llmcpu_fold4_product(&p,dst,buf,cap,rows,tokens,tail);
            };
            if (run(ws->data,32,128,256) || run(ws->data+1,TILED_WS_SLOT-1,128,256) ||
                run(ws->data,TILED_WS_SLOT,24,32) || run(ws->data,TILED_WS_SLOT,96,17) ||
                (src==f && run(ws->data,TILED_WS_SLOT,128,256))) std::exit(2);
            if (src==f) p.wsize=bytes;
            dst->nb[1]=(m-1)*sizeof(float);
            if (run(ws->data,TILED_WS_SLOT,128,256)) std::exit(2);
            dst->nb[1]=pitch*sizeof(float);
            w->extra=&dummy;
            if (run(ws->data,TILED_WS_SLOT,128,256)) std::exit(2);
            w->extra=nullptr;
            w->nb[1]+=sizeof(block_q4_K);
            if (run(ws->data,TILED_WS_SLOT,128,256)) std::exit(2);
            w->nb[1]-=sizeof(block_q4_K);
            if (src==q) {
                q->nb[1]+=sizeof(block_q8_K);
                if (run(ws->data,TILED_WS_SLOT,128,256)) std::exit(2);
                q->nb[1]-=sizeof(block_q8_K);
            }
            for (float value : out) if (value!=-73.5f) std::exit(2);
            for (; p.ith<p.nth; ++p.ith) {
                const bool ok = tail==2 ? llmcpu_tiled4(&p,dst,ws->data,TILED_WS_SLOT) :
                    run(ws->data,TILED_WS_SLOT,tail ? 128 : 96,tail ? 256 : 48);
                if (!ok) std::exit(2);
            }
            for (int j=0; j<n; ++j) for (int i=-2; i<m+3; ++i) {
                const float expected=i>=0 && i<m ? ref->acc[i*TILED_TILE_ROWS+j] : -73.5f;
                if (std::memcmp(&out[j*pitch+i+2],&expected,sizeof(float))) {
                    std::fprintf(stderr,"fold4 mismatch M=%d N=%d blocks=%d at %d,%d\n",m,n,b,i,j);
                    std::exit(2);
                }
            }
        }
        ggml_free(ctx);
    }
    std::puts("Q4_K matches compiled tiled FP32 outputs with padded rows, extreme sums and partial tiles.");
}
