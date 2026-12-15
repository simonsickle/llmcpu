// Exercise the GGUF layout directly. The Q4_Kx8 CPU repacker has its
// own arithmetic and is deliberately absent from this reference.
static void check_raw_q4() {
    std::mt19937 gen(6983);
    const auto dot=ggml_get_type_traits_cpu(GGML_TYPE_Q4_K)->vec_dot;
    const auto quantize=ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float;
    const bool fast=llmcpu_use_pairs(GGML_TYPE_Q4_K,256,144,16,4);
    const auto * stock=std::getenv("LLMCPU_STOCK");
    const auto * setting=std::getenv("LLMCPU_RAW_Q4");
    if (fast!=(!std::getenv("LLMCPU_NO_PAIRS") &&
              (!setting || !std::strcmp(setting,"1")) && (!stock || std::strcmp(stock,"1"))) ||
        llmcpu_use_pairs(GGML_TYPE_Q4_K,255,144,16,1) ||
        llmcpu_use_pairs(GGML_TYPE_Q4_K,256,143,16,1) ||
        llmcpu_use_pairs(GGML_TYPE_Q4_K,256,144,7,4) ||
        llmcpu_use_pairs(GGML_TYPE_Q4_K,256,144,16,0) ||
        llmcpu_use_pairs(GGML_TYPE_Q4_K,256,SIZE_MAX,16,1)) std::exit(2);
    auto fill=[&](block_q4_K & b) {
        const uint16_t scale[]={uint16_t((gen()&0x8000) | (gen()%0x3400)),
                                uint16_t((gen()&0x8000) | (gen()%0x3400))};
        std::memcpy(&b,scale,sizeof(scale));
        for (auto & x : b.scales) x=uint8_t(gen());
        for (auto & x : b.qs) x=uint8_t(gen());
    };
    // Panel capacity, splitting, scalar tails and pitches with padding.
    constexpr int order[]={7,0,3,5,2,1,4,6};
    for (int k : {1,2,4,6,10,16,35,60,61,128,209,210,512,513}) {
        const int pitch=k+1, rows=k>60 ? 11 : 35, ldc=rows+5;
        std::vector<block_q4_K> w(pitch*rows);
        std::vector<block_q8_K> x(pitch*8);
        for (auto & b : w) fill(b);
        for (auto & v : w.at(0).scales) v=255;
        for (auto & v : w.at(0).qs) v=255;
        for (auto & b : x) {
            b.d=float(int(gen()%2049)-1024)/512.0f;
            for (auto & v : b.qs) v=int8_t(gen());
            for (auto & v : b.bsums) v=int16_t(gen());
        }
        std::memset(x[7*pitch+k-1].qs,128,sizeof(x[0].qs));
        for (int n=1; n<=8; ++n) {
            std::vector<float> want(8*ldc+1,-7.f), got=want;
            llmcpu_row inputs[8];
            for (int j=0; j<n; ++j) {
                const int col=1+order[7-j]*ldc;
                inputs[j]={reinterpret_cast<const char *>(x.data()+order[j]*pitch),got.data()+col};
                for (int i=0; i<rows; ++i) {
                    stock_q4raw(k*256,want.data()+col+i,0,w.data()+i*pitch,0,inputs[j].input,0,1);
                    dot(k*256,got.data()+col+i,0,w.data()+i*pitch,0,inputs[j].input,0,1);
                }
            }
            compare("Q4_K raw dot",k,want,got);
            if (fast) {
                std::fill(got.begin(),got.end(),-7.f);
                llmcpu_pairs(GGML_TYPE_Q4_K,k*256,reinterpret_cast<const char *>(w.data()),
                             pitch*sizeof(block_q4_K),rows,inputs,n);
                compare("Q4_K raw panel",k,want,got);
            }
        }
    }
    // Test the live graph dispatch, including GGML activation quantization,
    // partial final panels, multiple workers, and scattered expert IDs.
    int graphs=0;
    for (int tokens : {1,2,5,8,13,32}) for (bool routed : {false,true}) {
        constexpr int blocks=4, width=blocks*256, rows=76, experts=5;
        const int slots=routed ? 2 : 1;
        auto * ctx=ggml_init({4u<<20,nullptr,false});
        auto * w=ggml_new_tensor_3d(ctx,GGML_TYPE_Q4_K,width,rows,routed ? experts : 1);
        auto * x=routed ? ggml_new_tensor_3d(ctx,GGML_TYPE_F32,width,slots,tokens) :
                         ggml_new_tensor_2d(ctx,GGML_TYPE_F32,width,tokens);
        auto * ids=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,slots,tokens);
        auto * weights=static_cast<block_q4_K *>(w->data);
        for (int i=0; i<blocks*rows*(routed ? experts : 1); ++i) fill(weights[i]);
        std::vector<float> want(rows*slots*tokens);
        for (int t=0; t<tokens; ++t) for (int s=0; s<slots; ++s) {
            const int id=t*slots+s, expert=s==0 ? 0 : 1+t%(experts-1);
            static_cast<int32_t *>(ids->data)[id]=expert;
            auto * f=static_cast<float *>(x->data)+id*width;
            for (int i=0; i<width; ++i) f[i]=float(int(gen()%1025)-512)/512.f;
            block_q8_K in[blocks];
            quantize(f,in,width);
            for (int r=0; r<rows; ++r)
                stock_q4raw(width,want.data()+id*rows+r,0,weights+(expert*rows+r)*blocks,0,in,0,1);
        }
        auto * out=routed ? ggml_mul_mat_id(ctx,w,x,ids) : ggml_mul_mat(ctx,w,x);
        auto * graph=ggml_new_graph_custom(ctx,16,false);
        ggml_build_forward_expand(graph,out);
        for (int workers : {1,3,4}) {
            // Ordered verification uses the singleton reduction even at
            // eight or more inputs, where ordinary prompts use tiled GEMM.
            llmcpu_set_verify({32,tokens,15});
            auto plan=ggml_graph_plan(graph,workers,nullptr);
            std::vector<uint8_t> scratch(plan.work_size);
            plan.work_data=scratch.data();
            std::memset(out->data,0x7f,ggml_nbytes(out));
            if (ggml_graph_compute(graph,&plan)!=GGML_STATUS_SUCCESS ||
                    ggml_nbytes(out)!=want.size()*sizeof(float)) std::exit(2);
            llmcpu_set_verify({});
            auto * data=static_cast<float *>(out->data);
            compare(routed ? "Q4_K raw experts" : "Q4_K raw dense",tokens,want,{data,data+want.size()});
            ++graphs;
        }
        ggml_free(ctx);
    }
    std::printf("Raw Q4_K dots, panels and %d full GGML graphs match stock.\n",graphs);
}
