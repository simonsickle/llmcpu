#include "slab8.hpp"

// Exercise GGML's complete prompt driver with prequantized input. A
// second expert reverses the weight rows. Alternate its output slot on
// every position and repeat a few inputs beyond a 256-token boundary.
template<class Block>
static void check_folded_graphs(ggml_type type, int m, int n, int b, const Block * weights,
                                const block_q8_K * inputs, const tiled_ws & ref) {
    if (n!=255 && n!=37) return;
    const int tokens=n==255 ? 265 : n;
    auto * ctx=ggml_init({ggml_tensor_overhead()*12+ggml_graph_overhead_custom(16,false)*3,nullptr,true});
    if (!ctx) std::exit(2);
    std::vector<Block> bank(2*m*b);
    for (int i=0; i<m; ++i) {
        std::copy_n(weights+i*b,b,bank.data()+i*b);
        std::copy_n(weights+i*b,b,bank.data()+(2*m-1-i)*b);
    }
    std::vector<block_q8_K> x(b*tokens);
    std::vector<int32_t> ids(2*tokens);
    for (int t=0; t<tokens; ++t) {
        std::copy_n(inputs+(t%n)*b,b,x.data()+t*b);
        ids[2*t]=t%2;
        ids[2*t+1]=1-t%2;
    }
    auto * a=ggml_new_tensor_2d(ctx,type,b*256,m);
    auto * q=ggml_new_tensor_2d(ctx,GGML_TYPE_Q8_K,b*256,tokens);
    if (!llmcpu_tiled_eligible(a,q)) { ggml_free(ctx); return; }
    for (int slots : {1,2}) {
        auto * w=slots==1 ? a : ggml_new_tensor_3d(ctx,type,b*256,m,2);
        auto * src=slots==1 ? q : ggml_new_tensor_3d(ctx,GGML_TYPE_Q8_K,b*256,1,tokens);
        auto * map=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,2,tokens);
        map->data=ids.data();
        w->data=bank.data();
        src->data=x.data();
        auto * out=slots==1 ? ggml_mul_mat(ctx,w,src) : ggml_mul_mat_id(ctx,w,src,map);
        auto * graph=ggml_new_graph_custom(ctx,16,false);
        ggml_build_forward_expand(graph,out);
        std::vector<float> y(size_t(m)*slots*tokens+2);
        out->data=y.data()+1;
        for (int workers : {1,3}) {
            std::fill(y.begin(),y.end(),-17.f);
            auto plan=ggml_graph_plan(graph,workers,nullptr);
            std::vector<uint8_t> tmp(plan.work_size+64);
            plan.work_data=reinterpret_cast<uint8_t *>((uintptr_t(tmp.data())+63)&~uintptr_t(63));
            if (ggml_graph_compute(graph,&plan)!=GGML_STATUS_SUCCESS || y.front()!=-17.f || y.back()!=-17.f)
                std::exit(2);
            for (int t=0; t<tokens; ++t) for (int s=0; s<slots; ++s) for (int i=0; i<m; ++i) {
                const int r=slots==2 && ids[2*t+s] ? m-1-i : i;
                const auto & expected=ref.acc[r*TILED_TILE_ROWS+t%n];
                const auto & actual=y[1+(t*slots+s)*m+i];
                if (std::memcmp(&expected,&actual,sizeof(float))) {
                    std::fprintf(stderr,"%s graph mismatch at row=%d slot=%d token=%d workers=%d\n",
                                 ggml_type_name(type),i,s,t,workers);
                    std::exit(2);
                }
            }
        }
    }
    ggml_free(ctx);
}

// Reorder both input rows and output columns without changing the logical
// product. One projection can scatter into unrelated expert slots.
template<class Block, class Kernel>
static void check_folded_routes(Kernel kernel, int m, int n, int b, const Block * weights,
                                const block_q8_K * inputs, const tiled_ws & ref, unsigned char * ws) {
    if (n<8 || (sizeof(Block)!=sizeof(block_q4_K) && !llmcpu_avx512())) return;
    const int pitch=m+5;
    std::vector<block_q8_K> scattered(n*b);
    std::vector<float> out(pitch*n,-73.5f);
    std::vector<llmcpu_row> vectors(n);
    for (int j=0; j<n; ++j) {
        auto * row=scattered.data()+(n-1-j)*b;
        std::copy_n(inputs+j*b,b,row);
        vectors[j]={reinterpret_cast<const char *>(row),out.data()+pitch*((j+n/2)%n)+2};
    }
    auto run=[&](int count, size_t stride, void * ptr) {
        return kernel(b,reinterpret_cast<const char *>(weights),stride,m,
                      vectors.data(),count,ptr,TILED_WS_SLOT);
    };
    const size_t stride=sizeof(Block)*b;
    if (run(7,stride,ws) || run(257,stride,ws) || run(n,stride+1,ws) || run(n,stride,ws+1)) std::exit(2);
    for (float f : out) if (f!=-73.5f) std::exit(2);
    if (!run(n,stride,ws)) std::exit(2);
    for (int j=0; j<n; ++j) for (int i=-2; i<m+3; ++i) {
        const float expected=i>=0 && i<m ? ref.acc[i*TILED_TILE_ROWS+j] : -73.5f;
        if (std::memcmp(vectors[j].output+i,&expected,sizeof(float))) {
            std::fprintf(stderr,"Routed tile mismatch block size %zu M=%d N=%d blocks=%d at %d,%d\n",
                         sizeof(Block),m,n,b,i,j);
            std::exit(2);
        }
    }
}
