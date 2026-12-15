#include <xmmintrin.h>

#include "slab8.hpp"

// Compare the folded integer identity against every legal code and scale,
// then compare complete FP32 outputs with the pinned, compiled ggml kernel.
extern "C" void llmcpu_fold6_eight(int, void *, const void *, void *);

static void make_fold6_block(block_q6_K & w, const uint8_t * codes, const int32_t * scales, ggml_fp16_t d) {
    w = {};
    for (int j=0; j<256; ++j) {
        const int h = j/128, g = (j/32)%4;
        w.ql[64*h+32*(g%2)+j%32] |= uint8_t((codes[j]&15)<<(4*(g/2)));
        w.qh[32*h+j%32] |= uint8_t((codes[j]>>4)<<(2*g));
    }
    for (int i=0; i<16; ++i) w.scales[i] = int8_t(scales[i]);
    w.d = d;
}

static void check_fold6_pairs() {
    alignas(64) int16_t tmp[8*256], words[128*48+48];
    block_q6_K w[8];
    int32_t scales[16];
    uint8_t q[256];
    for (int j=0; j<256; ++j) q[j] = uint8_t(j%64);
    for (int s=-128; s<128; ++s) {
        std::fill_n(scales,16,s);
        for (auto & r : w) make_fold6_block(r,q,scales,0x3c00);
        llmcpu_fold6_eight(sizeof(w[0]),words,w,tmp);
        for (int p=0; p<256; ++p) {
            const int j = (p&~24) | ((p&8)<<1) | ((p&16)>>1);
            for (int i=0; i<8; ++i)
                if (words[48*(p/2)+2*i+p%2] != (int(q[j])-32)*s) std::exit(2);
        }
    }
}

static void check_slab_zero() {
    // Reuse one buffer across columns, as in the eight-position DSpark
    // projection. The first real row leaves a nonzero sum in group zero.
    const auto quantize=ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float;
    const unsigned saved=_mm_getcsr();
    _mm_setcsr(0x1f80);
    const float first[QK_K]={-127.f,64.f,64.f};
    const float zero[QK_K]={};
    block_q8_K x{};
    llmcpu::Slab8 slab;
    quantize(first,&x,QK_K);
    slab.put(0,x);
    quantize(zero,&x,QK_K);
    for (int j=1; j<8; ++j) slab.put(j,x);
    bool ok=x.bsums[0]==1 && slab.input[0].bsums[0]==1 && slab.input[1].bsums[0]==0;
    if (llmcpu_vnni()) {
        // Centered weight -32. A stale +1 sum makes the later zero
        // products negative under downward rounding.
        block_q6_K w{};
        w.d=0x3c00;
        w.scales[0]=1;
        const float expected[8]={-32.f};
        float out[8];
        _mm_setcsr(0x1f80 | _MM_ROUND_DOWN);
        llmcpu_q6k_tiled8(1,out,&w,&slab);
        ok &= !std::memcmp(out,expected,sizeof(out));
    }
    _mm_setcsr(saved);
    if (!ok) std::exit(2);
}

static void check_fold6() {
    check_slab_zero();
    check_fold6_pairs();
    struct alignas(64) Slot { unsigned char data[TILED_WS_SLOT]; };
    auto ws = std::make_unique<Slot>();
    auto ref = std::make_unique<tiled_ws>();
    // Check the signed half zero through both weight loaders and the
    // separate eight-column projection used for selected vocabulary rows.
    const unsigned saved_mxcsr=_mm_getcsr();
    for (unsigned mode : {0u,0x2000u,0x4000u,0x6000u}) {
        _mm_setcsr(0x1f80 | mode);
        std::memset(ref.get(),0,sizeof(*ref));
        block_q6_K w[16]{};
        block_q8_K x[16]{};
        for (int i=0; i<16; ++i) {
            w[i].d=(i&1) ? 0x8000 : 0;
            ref->src0.d[i]=ggml_fp16_to_fp32(w[i].d);
            ref->src0.scales[i*16]=w[i].scales[0]=-1;
            ref->src1.d[i]=x[i].d=(i&1) ? -1.f : 1.f;
            ref->src1.q[i*256]=x[i].qs[0]=1;
            ref->src1.bsums[i]=x[i].bsums[0]=1;
        }
        tiled_repack_src0<16>(&ref->src0,16,1,32,true);
        tiled_repack_src1(&ref->src1,0,1,true);
        tiled_run_microtile<16,false,32,true>(ref->src0,ref->src1,0,0,1,0,ref->acc,TILED_TILE_ROWS);
        check_folded_routes(llmcpu_fold6_routed,16,16,1,w,x,*ref,ws->data);
        if (llmcpu_vnni()) {
            llmcpu::Slab8 slab;
            for (int j=0; j<8; ++j) slab.put(j,x[j]);
            for (int i=0; i<2; ++i) {
                float out[8];
                llmcpu_q6k_tiled8(1,out,w+i,&slab);
                if (std::memcmp(out,ref->acc+i*TILED_TILE_ROWS,sizeof(out))) std::exit(2);
            }
        }
    }
    _mm_setcsr(saved_mxcsr);
    std::mt19937 gen(9973);
    struct Case { int m, n, blocks, rows, tokens; };
    for (Case shape : {Case{8,1,1,24,4}, {16,3,3,48,16}, {24,7,68,24,4}, {8,8,1,24,8}, {24,8,9,24,8}, {32,17,9,48,64},
                       {40,16,2,48,16}, {72,32,6,72,32}, {48,33,1,48,16}, {56,37,20,24,12},
                       {96,128,3,96,128}, {192,256,1,192,256}, {200,255,9,192,256}, {248,136,2,96,64}}) {
        const int m=shape.m, n=shape.n, b=shape.blocks, pitch=m+5;
        std::vector<block_q6_K> weights(m*b);
        std::vector<block_q8_K> x(n*b);
        std::vector<float> output(pitch*n+4,-1234.5f);
        std::memset(ref.get(),0,sizeof(*ref));
        auto & a=ref->src0;
        auto & y=ref->src1;
        for (int k=0; k<b; ++k) {
            for (int i=0; i<m; ++i) {
                auto * codes=a.q+i*256;
                auto * scales=a.scales+i*16;
                for (int j=0; j<256; ++j) codes[j] = i<2 ? 63*i : uint8_t(gen()&63);
                for (int j=0; j<16; ++j) scales[j] = i<2 ? -128 : int8_t(gen());
                const uint16_t d=uint16_t((gen()&0x8000)|(0x1900+gen()%0x1800));
                a.d[i]=ggml_fp16_to_fp32(d);
                make_fold6_block(weights[i*b+k],codes,scales,d);
            }
            for (int i=0; i<n; ++i) {
                block_q8_K & t=x[i*b+k];
                y.d[i]=t.d=float(int(gen()%4001)-2000)/40003.f;
                for (int j=0; j<256; ++j) {
                    // Exercise unsigned activation codes 0 and 255 as well
                    // as exact cancellation of the AVX-512 bias at x=0.
                    y.q[256*i+j]=t.qs[j]=i==0 ? -128 : i==1 ? 127 : i==2 ? 0 : int8_t(gen());
                    t.bsums[j/16]+=t.qs[j];
                }
                for (int j=0; j<16; ++j) y.bsums[j*TILED_TILE_ROWS+i]=t.bsums[j];
            }
            tiled_repack_src0<16>(&a,m,1,32,true);
            for (int j=0; j<n; j+=16) {
                tiled_repack_src1(&y,j,1,true);
                for (int i=0; i<m; i+=16)
                    tiled_run_microtile<16,false,32,true>(a,y,i,j,1,0,ref->acc,256);
            }
        }
        check_folded_graphs(GGML_TYPE_Q6_K,m,n,b,weights.data(),x.data(),*ref);
        check_folded_routes(llmcpu_fold6_routed,m,n,b,weights.data(),x.data(),*ref,ws->data);
        // Reconstruct a noncontiguous selection in the order the
        // assembly emits it. Match the compiled reference epilogue.
        std::vector<llmcpu::Slab8> slabs(b);
        for (int j=0; llmcpu_vnni() && j+8<=n; j+=8) {
            for (int k=0; k<b; ++k) for (int t=0; t<8; ++t)
                slabs[k].put(t,x[(j+t)*b+k]);
            for (int i=0; i<m; ++i) {
                float values[10]={};
                values[0]=-713.f;
                values[9]=819.f;
                llmcpu_q6k_tiled8(b,values+1,weights.data()+i*b,slabs.data());
                if (values[0]!=-713.f || values[9]!=819.f ||
                    std::memcmp(values+1,ref->acc+i*256+j,8*sizeof(float))) {
                    std::fprintf(stderr,"Q6_K slab mismatch at row %d, input %d, K=%d\n",i,j,b*256);
                    std::exit(2);
                }
            }
        }
        ggml_context * ctx=ggml_init({ggml_tensor_overhead()*5,nullptr,true});
        if (!ctx) std::exit(2);
        auto * w=ggml_new_tensor_2d(ctx,GGML_TYPE_Q6_K,256*b,m);
        auto * q=ggml_new_tensor_2d(ctx,GGML_TYPE_Q8_K,256*b,n);
        auto * f=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,256*b,n);
        auto * dst=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,m,n);
        w->data=weights.data();
        q->data=x.data();
        float dummy=0;
        f->data=&dummy; // F32 has already been converted to the shared buffer.
        dst->data=output.data();
        dst->nb[1]=pitch*sizeof(float);
        dst->src[0]=w;
        ggml_compute_params p{};
        p.nth=7;
        const size_t bytes=x.size()*sizeof(x[0]);
        for (auto * src : {q,f}) for (int tail : {0,1,4}) {
            dst->src[1]=src;
            p.ith=0;
            p.wdata=src==f ? x.data() : nullptr;
            p.wsize=src==f ? bytes-1 : 0;
            std::fill(output.begin(),output.end(),-1234.5f);
            auto run=[&](void * buf,size_t cap,int rows,int tokens) {
                return llmcpu_fold6_product(&p,dst,buf,cap,rows,tokens,tail);
            };
            if (run(ws->data,32,24,4) || run(ws->data+1,TILED_WS_SLOT-1,24,4) ||
                run(ws->data,TILED_WS_SLOT,8,32) || run(ws->data,TILED_WS_SLOT,96,17) ||
                (src==f && run(ws->data,TILED_WS_SLOT,96,128))) std::exit(2);
            if (src==f) p.wsize=bytes;
            // A padded output is legal. A short output stride, padded
            // weights or padded direct Q8_K rows require ggml's fallback.
            const auto saved = dst->nb[1];
            dst->nb[1] = size_t(m-1)*sizeof(float);
            if (run(ws->data,TILED_WS_SLOT,96,128)) std::exit(2);
            dst->nb[1] = saved;
            w->nb[1] += sizeof(block_q6_K);
            if (run(ws->data,TILED_WS_SLOT,96,128)) std::exit(2);
            w->nb[1] -= sizeof(block_q6_K);
            if (src==q && n>1) {
                q->nb[1] += sizeof(block_q8_K);
                if (run(ws->data,TILED_WS_SLOT,96,128)) std::exit(2);
                q->nb[1] -= sizeof(block_q8_K);
            }
            for (float value : output) if (value != -1234.5f) std::exit(2);
            for (p.ith=0; p.ith<p.nth; ++p.ith)
                if (!run(ws->data,TILED_WS_SLOT,shape.rows,shape.tokens)) std::exit(2);
            for (int pos=0; pos<int(output.size()); ++pos) {
                const int i=pos%pitch, j=pos/pitch;
                const float expected=(i<m && j<n) ? ref->acc[i*256+j] : -1234.5f;
                if (std::memcmp(&output[pos],&expected,sizeof(float))) {
                    std::fprintf(stderr,"fold6 mismatch %dx%dx%d (%d,%d) %.9g vs %.9g\n",
                                 m,n,256*b,i,j,output[pos],expected);
                    std::exit(2);
                }
            }
        }
        ggml_free(ctx);
    }
    std::puts("Folded Q6_K matches all 16,384 code/scale pairs and tiled dense and routed outputs, including padded tails.");
    if (llmcpu_vnni()) std::puts("Q6_K eight-column slabs also match.");
}
