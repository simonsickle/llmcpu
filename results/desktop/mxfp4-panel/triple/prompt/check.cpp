// Include the published protected-page and packing fixtures, without
// their timing entry point. They use the header in the staged build.
#include "fixtures.inc"
#include <atomic>

static std::atomic<int> products{0};
extern "C" {
decltype(llmcpu_mxt_dot) __real_llmcpu_mxt_dot;
void __wrap_llmcpu_mxt_dot(int pairs, float *out, const void *weights, const void *inputs) {
    ++products;
    __real_llmcpu_mxt_dot(pairs,out,weights,inputs);
}
}

namespace {
constexpr int width=2880, blocks=90, stride=1530, step=3060;

void direct(bool on) {
    for (int k : {0,2816,width,2944}) for (int rows : {60,64,68,124,128,132})
        for (int count : {0,15,16,31,32,33,48,64,127})
            for (size_t pitch : {size_t(1529),size_t(stride),size_t(1531),SIZE_MAX}) {
                const bool expected=on && k==width && pitch==stride && count>=32 && (rows==64 || rows==128);
                require(llmcpu_mx_triple(k,pitch,rows,count)==expected,"API eligibility");
            }
    for (int rows : {64,128}) for (bool high : {false,true}) {
        Pages w(size_t(rows)*stride,high), x(n*step,high), y(n*rows*sizeof(float),high);
        auto *out=reinterpret_cast<float *>(y.data);
        llmcpu_row v[n];
        std::vector<float> ref(n*rows);
        make_weights(w.data,blocks,rows,stride,0);
        for (int j=0; j<n; ++j) {
            auto *p=x.data+step*(n-1-j);
            make_input(p,blocks,0);
            const int off=rows*((j*7)%n);
            oracle(blocks,w.data,stride,rows,p,ref.data()+off);
            v[j]={p,out+off};
        }
        auto run=[&](int count,bool signed_byte) {
            std::fill_n(out,n*rows,empty);
            products=0;
            const bool hit=on && count>=32 && !signed_byte;
            require(llmcpu_mx_triple16(width,w.data,stride,rows,v,count)==hit,"API dispatch");
            require(products==(hit ? (rows+2)/3 : 0),"unexpected assembly call");
            if (hit) match(out,ref.data(),ref.size(),ref.size(),"direct vs GGML");
            else require(std::all_of(out,out+n*rows,[](float f){return f==empty;}),"decline wrote output");
        };
        for (int count : {31,32,33,47,48,128}) run(count,false);
        for (int j=0; j<n; ++j) {
            char &code=x.data[step*j+(high ? step-1 : 2)];
            const char saved=code;
            code=char(-128);
            run(32,true);
            code=saved;
        }
    }
    require(compared==(on ? 30720u : 0u),"direct score coverage");
    std::puts("PASS 4 direct views and 64 signed-byte declines");
}

// The first expert sees every position, interleaved between two slots.
// The other three receive fewer than 32 positions apiece. Per-channel
// scaling runs after the products, including on the fallback path.
void graph(bool on, int rows, int tokens, int k, bool packed_input, int exception, int workers) {
    constexpr int experts=4, fan=2;
    const int slots=packed_input ? fan : 1, cols=k/32;
    auto *ctx=ggml_init({6u<<20,nullptr,false});
    auto *w=ggml_new_tensor_3d(ctx,GGML_TYPE_MXFP4,k,rows,experts);
    auto *source=ggml_new_tensor_3d(ctx,packed_input ? GGML_TYPE_Q8_0 : GGML_TYPE_F32,
                                   k+(packed_input ? 64 : 4),slots,tokens);
    auto *x=ggml_view_3d(ctx,source,k,slots,tokens,source->nb[1],source->nb[2],source->nb[0]);
    auto *table=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,fan+2,tokens);
    auto *ids=ggml_view_2d(ctx,table,fan,tokens,table->nb[1],sizeof(int32_t));
    auto *scales=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,rows,experts);
    auto *scale=static_cast<float *>(scales->data);
    for (int i=0;i<rows*experts;++i) scale[i]=float(19+i%29)/37.f;
    auto *weights=static_cast<char *>(w->data);
    make_weights(weights,cols,rows*experts,w->nb[1],0);
    std::vector<float> reference(rows*tokens*fan);
    std::vector<char> q(34*cols*slots);
    const auto quantize=ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
    for (int t=0;t<tokens;++t) {
        const int own=t%fan;
        auto *id=reinterpret_cast<int32_t *>(static_cast<char *>(ids->data)+t*ids->nb[1]);
        id[own]=0;
        id[1-own]=1+t%3;
        for (int s=0;s<slots;++s) {
            auto *src=static_cast<char *>(x->data)+t*x->nb[2]+s*x->nb[1];
            auto *a=q.data()+s*34*cols;
            if (packed_input) {
                make_input(a,cols,0);
                if (t==exception && s==own) a[34*cols-1]=char(-128);
                std::memcpy(src,a,34*cols);
            } else {
                auto *f=reinterpret_cast<float *>(src);
                for (int j=0;j<k;++j) f[j]=float(int(random32()%4097)-2048)/2048.f;
                quantize(f,a,k);
            }
        }
        for (int s=0;s<fan;++s) {
            const int expert=id[s];
            auto *dst=reference.data()+(t*fan+s)*rows;
            oracle(cols,weights+expert*w->nb[2],w->nb[1],rows,q.data()+(s%slots)*34*cols,dst);
            for (int j=0;j<rows;++j) dst[j]*=scale[expert*rows+j];
        }
    }
    auto *out=ggml_mul_mat_id_ext(ctx,w,x,ids,scales,nullptr);
    auto *g=ggml_new_graph_custom(ctx,16,false);
    ggml_build_forward_expand(g,out);
    products=0;
    std::memset(out->data,0x55,ggml_nbytes(out));
    require(ggml_graph_compute_with_ctx(ctx,g,workers)==GGML_STATUS_SUCCESS,"GGML expert graph");
    require(ggml_nbytes(out)==reference.size()*sizeof(float),"graph extent");
    match(static_cast<const float *>(out->data),reference.data(),reference.size(),reference.size(),"graph vs GGML");
    const int groups=on && k==width && tokens>=32 ? tokens/n-int(exception>=0 && exception<tokens/n*n) : 0;
    // Automatic strips have 128 rows. A 136-row strip absorbs its
    // final eight, whereas 192 partitions into 128 and 64.
    const int per=rows==192 ? 43+22 : rows==128 ? 43 : rows==64 ? 22 : 0;
    if (products!=groups*per)
        std::fprintf(stderr,"K=%d rows=%d tokens=%d exception=%d workers=%d actual=%d expected=%d\n",
                     k,rows,tokens,exception,workers,products.load(),groups*per);
    require(products==groups*per,"graph dispatch count");
    ggml_free(ctx);
}

void graphs(bool on) {
    graph(on,64,31,width,false,-1,1);
    graph(on,64,32,width,true,-1,1);
    graph(on,128,33,width,false,-1,1);
    graph(on,128,47,width,true,15,1);
    graph(on,192,48,width,true,16,1);
    graph(on,136,48,width,true,-1,1);
    graph(on,128,48,2816,true,-1,1);
    graph(on,192,49,width,true,48,3);
    graph(on,128,49,width,false,-1,3);
    std::printf("PASS 9 expert graphs and %llu scaled scores\n",compared);
}
} // namespace

int main(int argc,char **argv) {
    require(argc==3 && llmcpu::detect().evex(),"requires AVX-512 VNNI and OS state");
    const bool on=!std::strcmp(argv[2],"1");
    ggml_cpu_init();
    if (!std::strcmp(argv[1],"pages")) check(true);
    else if (!std::strcmp(argv[1],"direct")) direct(on);
    else if (!std::strcmp(argv[1],"graphs")) graphs(on);
    else require(false,"unknown check");
}
