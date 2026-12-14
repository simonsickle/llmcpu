#include <numeric>
#include "topk.hpp"

static void check_top_rows(bool bench) {
    std::mt19937 random(581761);
    int fast=0, total=0;
    for (int tail=1; tail<32; ++tail) {
        const int n=128+tail;
        std::vector<float> data(n+1, -INFINITY);
        auto * x=data.data()+1;
        for (int id=0; id<128; ++id) x[id]=float(id);
        std::array<int32_t,12> out;
        out.fill(-1);
        // A lone winner in the final partial chunk displaces the tenth.
        x[n-1]=128.f;
        if (!llmcpu_top_unique(x,n,10,out.data()+1) || out[0]!=-1 || out[11]!=-1 ||
            out[1]!=n-1) std::exit(2);
        for (int j=2; j<=10; ++j) if (out[j]!=129-j) std::exit(2);
        for (float last : {118.f, 127.f, INFINITY, std::numeric_limits<float>::quiet_NaN()}) {
            out.fill(-1);
            x[n-1]=last;
            if (llmcpu_top_unique(x,n,10,out.data()+1)) std::exit(2);
            for (int i : out) if (i!=-1) std::exit(2);
        }
        // Keep the entire upper set when all 31 tail entries qualify.
        for (int i=128; i<n; ++i) x[i]=float(i);
        if (!llmcpu_top_unique(x,n,10,out.data()+1)) std::exit(2);
        for (int j=1; j<=10; ++j) if (out[j]!=n-j) std::exit(2);
    }
    for (int n : {32,64,128,256,768,4096,200058,201024,248320}) {
        std::vector<float> buffer(n+2);
        auto * x=buffer.data()+1;
        std::vector<int> order(n);
        std::iota(order.begin(),order.end(),0);
        auto higher=[&](int a,int b) { return x[a]>x[b]; };
        for (int k : {1,7,8,10,16}) for (int trial=0; trial<(n>4096 ? 8 : 60); ++trial) {
            std::shuffle(order.begin(),order.end(),random);
            for (int i=0; i<n; ++i) x[order[i]]=float(i-n+trial);
            if (trial%5==1) x[order[n-1]]=x[order[n-2]];
            if (trial%5==2) x[order[n-k]]=x[order[n-k-1]];
            if (trial%5==3) {
                // One live value per residue class. A fully masked
                // class can instead force an all-candidate fallback.
                std::fill_n(x,n,-INFINITY);
                for (int i=0;i<16;++i) x[i+(random()%(n/16))*16]=float(i)-37.f;
            }
            if (trial%5==4) for (int i=0; i<n/2; ++i) x[order[i]]=-0.f;
            std::iota(order.begin(),order.end(),0);
            std::partial_sort(order.begin(),order.begin()+k+1,order.end(),higher);
            int32_t out[18];
            std::fill_n(out,18,-1);
            bool ok=llmcpu_top_unique(x,n,k,out+1);
            if (out[0]!=-1 || out[k+1]!=-1) std::exit(2);
            ++total;
            if (ok) {
                ++fast;
                for (int j=0; j<k; ++j)
                    if (out[j+1]!=order[j] || !higher(order[j],order[j+1])) std::exit(2);
            } else for (auto j : out) if (j!=-1) std::exit(2);
            if (!ok && ((trial%5==0 && n<=128) || trial%5==3)) {
                std::fprintf(stderr,"Unexpected top-k fallback n=%d k=%d trial=%d\n",n,k,trial);
                std::exit(2);
            }
            x[random()%n]=std::numeric_limits<float>::quiet_NaN();
            if (llmcpu_top_unique(x,n,k,out+1)) std::exit(2);
        }
        std::fill_n(x,n,1.f);
        std::array<int32_t,16> out{};
        if (llmcpu_top_unique(x,n,8,out.data()) ||
            llmcpu_top_unique(x,n-1,8,out.data()) ||
            llmcpu_top_unique(x,n,17,out.data())) std::exit(2);
        if (!bench || (n!=128 && n!=256 && n!=200058 && n!=248320)) continue;
        const int k = n<4096 ? 8 : 10;
        const int reps = n<4096 ? 10000 : 100;
        std::shuffle(order.begin(),order.end(),random);
        for (int i=0; i<n; ++i) x[i]=float(order[i]-n/2);
        auto full=[&] {
            std::iota(order.begin(),order.end(),0);
            if (k==8) std::sort(order.begin(),order.end(),higher);
            else std::partial_sort(order.begin(),order.begin()+k,order.end(),higher);
        };
        auto filter=[&] { if (!llmcpu_top_unique(x,n,k,out.data())) std::exit(2); };
        const double a=time_it(full,reps), b=time_it(filter,reps);
        if (!std::equal(out.begin(),out.begin()+k,order.begin())) std::exit(2);
        std::printf("Pick %d of %d, %.3f -> %.3f us (%.2fx)\n",k,n,a*1000/reps,b*1000/reps,a/b);
    }
    if (!fast || fast==total) std::exit(2);
    std::printf("Top-k checked %d rows, %d certified, ambiguous cases passed to the original sort.\n",total,fast);
}

static void check_top_graphs() {
#ifdef _WIN32
    _putenv_s("LLMCPU_TOP_K","1");
#else
    setenv("LLMCPU_TOP_K","1",1);
#endif
    std::mt19937 random(58746);
    for (int n : {128,256,200058,248320}) for (int rows : {1,17}) {
        if (n>256 && rows>1) continue;
        auto * ctx=ggml_init({32u<<20,nullptr,false});
        auto * in=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,n,rows);
        const int k=n>256 ? 10 : 8;
        auto * scores=static_cast<float *>(in->data);
        for (int i=0; i<n*rows; ++i) scores[i]=float(int(random()%1000003)-750000);
        if (rows>1) {
            // Ties both within and across the selection boundary.
            std::fill_n(scores,n,0.f);
            for (int i=0; i<9; ++i) scores[n+i]=1.e7f;
        }
        auto * out=k==8 ? llmcpu_expert_ids(ctx,in,k) : ggml_top_k(ctx,in,k);
        if (k==8 && (!out->src[0] || out->src[0]->op!=GGML_OP_CUSTOM)) std::exit(2);
        auto * graph=ggml_new_graph_custom(ctx,16,false);
        ggml_build_forward_expand(graph,out);
        for (int threads : {1,3,8}) {
            if (ggml_graph_compute_with_ctx(ctx,graph,threads)!=GGML_STATUS_SUCCESS) std::exit(2);
            for (int i=0; i<rows; ++i) {
                std::vector<int32_t> ids(n);
                std::iota(ids.begin(),ids.end(),0);
                auto higher=[&](int a,int b) { return scores[n*i+a]>scores[n*i+b]; };
                if (k==8) std::sort(ids.begin(),ids.end(),higher);
                else {
                    std::partial_sort(ids.begin(),ids.begin()+k,ids.end(),higher);
                    std::swap(ids[0],ids[1]);
                }
                if (std::memcmp(ids.data(),static_cast<int32_t *>(out->data)+k*i,k*4)) {
                    std::fprintf(stderr,"Top-k graph mismatch n=%d k=%d row=%d workers=%d\n",n,k,i,threads);
                    std::exit(2);
                }
            }
        }
        ggml_free(ctx);
    }
    std::puts("Expert and draft graph selectors match ggml ordering with 1, 3 and 8 workers.");
}
