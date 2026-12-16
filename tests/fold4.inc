#include <xmmintrin.h>

// Pack independent codes into standard GGUF rows and the upstream
// tiled kernel's inputs. The vector-dot path uses another FP32 order.
enum class FoldSums { extreme, ordinary, last };

template<class Block>
static void fold4_reference(tiled_ws & ref, Block * weights, block_q8_K * inputs,
                            int m, int n, int blocks, std::mt19937 & gen, FoldSums sums) {
    constexpr bool five=sizeof(Block)==sizeof(block_q5_K);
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
                    uint8_t code=i ? uint8_t(gen()%(five ? 32 : 16)) : (five ? 31 : 15);
                    if constexpr (five) {
                        // Row zero reaches the AVX2 signed-word bound.
                        // Eight more rows isolate each high-bit plane.
                        if (i>=1 && i<=8) code=uint8_t((code&15) | (i-1==s ? 16 : 0));
                        w.qh[j]|=uint8_t((code>>4)<<s);
                    }
                    a.q[i*256+s*32+j]=code;
                    w.qs[(s/2)*32+j]|=uint8_t((code&15)<<(4*(s%2)));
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
            if (sums==FoldSums::extreme || (sums==FoldSums::last && k+1==blocks)) {
                if (j==3) std::fill_n(x.bsums,16,INT16_MIN);
                if (j==4) std::fill_n(x.bsums,16,INT16_MAX);
            }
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

template<class Block>
static void check_folded_45() {
    constexpr bool five=sizeof(Block)==sizeof(block_q5_K);
    constexpr auto type=five ? GGML_TYPE_Q5_K : GGML_TYPE_Q4_K;
    const auto route=five ? llmcpu_fold5_routed : llmcpu_fold4_routed;
    const auto product=five ? llmcpu_fold5_product : llmcpu_fold4_product;
    const auto tiled=five ? llmcpu_tiled5 : llmcpu_tiled4;
    struct alignas(64) Slot { unsigned char data[TILED_WS_SLOT]; };
    auto ws=std::make_unique<Slot>();
    auto ref=std::make_unique<tiled_ws>();
    // ggml's software half conversion subtracts 0.5f when decoding
    // zero. Under downward rounding that subtraction produces -0.
    // Isolate d and dmin in alternating rows of one complete tile.
    const unsigned saved_mxcsr=_mm_getcsr();
    for (unsigned mode : {0u,0x2000u,0x4000u,0x6000u}) {
        _mm_setcsr(0x1f80 | mode);
        std::memset(ref.get(),0,sizeof(*ref));
        Block w[16]{};
        block_q8_K x[16]{};
        for (int i=0; i<16; ++i) {
            const uint16_t zero=(i&2) ? 0x8000 : 0;
            const uint16_t d[]={(i&1) ? uint16_t(0x3c00) : zero, (i&1) ? zero : uint16_t(0xbc00)};
            std::memcpy(&w[i],d,sizeof(d));
            ref->src0.d[i]=ggml_fp16_to_fp32(d[0]);
            ref->src0.dmin[i]=ggml_fp16_to_fp32(d[1]);
            ref->src0.mins[i*8]=w[i].scales[4]=i&1;
            ref->src1.d[i]=x[i].d=(i&1) ? -1.f : 1.f;
            ref->src1.q[i*256]=x[i].qs[0]=-1;
            ref->src1.bsums[i]=x[i].bsums[0]=-1;
        }
        tiled_repack_src0<32>(&ref->src0,16,1,0,false);
        tiled_repack_src1(&ref->src1,0,1,false);
        tiled_run_microtile<32,true,0,false>(ref->src0,ref->src1,0,0,1,0,ref->acc,TILED_TILE_ROWS);
        check_folded_routes(route,16,16,1,w,x,*ref,ws->data);
        if constexpr (!five) {
            auto * ctx=ggml_init({ggml_tensor_overhead()*3,nullptr,true});
            if (!ctx) std::exit(2);
            auto * weights=ggml_new_tensor_2d(ctx,type,256,16);
            auto * inputs=ggml_new_tensor_2d(ctx,GGML_TYPE_Q8_K,256,16);
            auto * dst=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,16,16);
            float out[16][16];
            weights->data=w;
            inputs->data=x;
            dst->data=out;
            dst->src[0]=weights;
            dst->src[1]=inputs;
            ggml_compute_params params{};
            params.nth=1;
            if (!product(&params,dst,ws->data,TILED_WS_SLOT,128,256,0)) std::exit(2);
            for (int i=0; i<16; ++i) for (int j=0; j<16; ++j)
                if (std::memcmp(&out[j][i],&ref->acc[i*TILED_TILE_ROWS+j],sizeof(float))) std::exit(2);
            ggml_free(ctx);
        }
    }
    _mm_setcsr(saved_mxcsr);
    std::mt19937 gen(751);
    struct Shape { int rows, tokens, blocks; FoldSums sums=FoldSums::extreme; };
    for (Shape shape : {Shape{8,8,1},{16,13,3},{24,16,35},{40,17,6},{72,32,4},{96,37,9},
                        {128,64,1},{168,129,20},{200,255,3},{256,256,2},
                        {16,8,10,FoldSums::ordinary},{32,24,38,FoldSums::ordinary},
                        {64,37,10,FoldSums::ordinary},{128,127,6,FoldSums::ordinary},
                        {128,128,10,FoldSums::last},{128,255,6,FoldSums::ordinary}}) {
        if (five && shape.sums!=FoldSums::extreme) continue;
        const int m=shape.rows, n=shape.tokens, b=shape.blocks, pitch=m+5;
        std::vector<Block> weights(m*b);
        std::vector<block_q8_K> x(n*b);
        std::vector<float> out(pitch*n);
        fold4_reference(*ref,weights.data(),x.data(),m,n,b,gen,shape.sums);
        check_folded_graphs(type,m,n,b,weights.data(),x.data(),*ref);
        check_folded_routes(route,m,n,b,weights.data(),x.data(),*ref,ws->data);
        auto ctx=ggml_init({ggml_tensor_overhead()*5,nullptr,true});
        if (!ctx) std::exit(2);
        auto * w=ggml_new_tensor_2d(ctx,type,256*b,m);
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
                return product(&p,dst,buf,cap,rows,tokens,tail);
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
            w->nb[1]+=sizeof(Block);
            if (run(ws->data,TILED_WS_SLOT,128,256)) std::exit(2);
            w->nb[1]-=sizeof(Block);
            if (src==q) {
                q->nb[1]+=sizeof(block_q8_K);
                if (run(ws->data,TILED_WS_SLOT,128,256)) std::exit(2);
                q->nb[1]-=sizeof(block_q8_K);
            }
            for (float value : out) if (value!=-73.5f) std::exit(2);
            for (; p.ith<p.nth; ++p.ith) {
                const bool ok = tail==2 ? tiled(&p,dst,ws->data,TILED_WS_SLOT) :
                    run(ws->data,TILED_WS_SLOT,tail ? 128 : 96,tail ? 256 : 48);
                if (!ok) std::exit(2);
            }
            for (int j=0; j<n; ++j) for (int i=-2; i<m+3; ++i) {
                const float expected=i>=0 && i<m ? ref->acc[i*TILED_TILE_ROWS+j] : -73.5f;
                if (std::memcmp(&out[j*pitch+i+2],&expected,sizeof(float))) {
                    std::fprintf(stderr,"fold%d mismatch M=%d N=%d blocks=%d at %d,%d\n",five ? 5 : 4,m,n,b,i,j);
                    std::exit(2);
                }
            }
        }
        ggml_free(ctx);
    }
    std::printf("Q%d_K matches compiled tiled FP32 outputs with padded rows, extreme sums and partial tiles.\n",
                five ? 5 : 4);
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
    check_folded_45<block_q4_K>();
}

static void check_fold5() {
    const char * stock=std::getenv("LLMCPU_STOCK");
    const char * fold=std::getenv("LLMCPU_FOLD5");
    const bool active=(!stock || std::strcmp(stock,"1")) && (!fold || !std::strcmp(fold,"1"));
    if (llmcpu_use_fold5()!=active) std::exit(2);
    if (active) check_folded_45<block_q5_K>();
}
