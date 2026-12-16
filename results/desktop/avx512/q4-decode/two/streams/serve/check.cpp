// Linux and the Win64 ABI bridge. Count the actual assembly entry points
// in the linked GGML archive, independent of feature-selection messages.
#include "cpu.hpp"
#include "ggml-cpu.h"
#include "ggml-cpu-impl.h"
#include "rows.h"
#include "fixtures.inc"
#include <algorithm>
#include <atomic>
#include <new>
#include <vector>

extern "C" {
void stock_q4raw(int,float *,size_t,const void *,size_t,const void *,size_t,int);
decltype(llmcpu_q4rows_pack2) __real_llmcpu_q4rows_pack2;
decltype(llmcpu_q4rows_2) __real_llmcpu_q4rows_2;
Product __real_llmcpu_q4dual_split,__real_llmcpu_q4dual_t0_2;
}

namespace {
constexpr auto type=GGML_TYPE_Q4_K;
std::atomic<int> packs{},singles{},calls[3]{},covered[3]{};
thread_local const llmcpu_row *watch;
thread_local const void *prepared,*matrix;

void reset() {
    packs=0;
    singles=0;
    for (auto &v : calls) v=0;
    for (auto &v : covered) v=0;
    prepared=nullptr;
}

void counts(int panels,int fallback,int index,int groups,int rows) {
    if ((panels>=0 && packs!=panels) || (fallback>=0 && singles!=fallback)) {
        std::fprintf(stderr,"pack2=%d expected=%d one-row=%d expected=%d\n",
                     packs.load(),panels,singles.load(),fallback);
        std::exit(1);
    }
    for (int i=1;i<=2;++i) {
        const int want=i==index ? groups : 0;
        const int extent=i==index ? rows : 0;
        if (calls[i]!=want || covered[i]!=extent) {
            std::fprintf(stderr,"kernel=%d calls=%d expected=%d rows=%d expected=%d\n",
                         i,calls[i].load(),want,covered[i].load(),extent);
            std::exit(1);
        }
    }
}

void invoke(int index,Product *fn,int k,float *a,const void *w,const void *panel,int m,float *b) {
    if (watch) CHECK(a==watch[0].output && b==watch[1].output && matrix==w && panel==prepared);
    ++calls[index];
    covered[index]+=m;
    fn(k,a,w,panel,m,b);
}
}

extern "C" void __wrap_llmcpu_q4rows_pack2(int k,void *panel,const llmcpu_row *v) {
    if (watch) {
        for (int t=0;t<2;++t) CHECK(v[t].input==watch[t].input);
        prepared=panel;
    }
    ++packs;
    __real_llmcpu_q4rows_pack2(k,panel,v);
}
extern "C" void __wrap_llmcpu_q4rows_2(int k,float *out,const void *w,const void *panel) {
    ++singles;
    __real_llmcpu_q4rows_2(k,out,w,panel);
}
extern "C" void __wrap_llmcpu_q4dual_split(int k,float *a,const void *w,const void *p,int m,float *b) {
    invoke(1,__real_llmcpu_q4dual_split,k,a,w,p,m,b);
}
extern "C" void __wrap_llmcpu_q4dual_t0_2(int k,float *a,const void *w,const void *p,int m,float *b) {
    invoke(2,__real_llmcpu_q4dual_t0_2,k,a,w,p,m,b);
}

namespace {
void fill(byte *w,int blocks) {
    for (int i=0;i<blocks;++i,w+=144) {
        put(w,uint16_t(0x1100+(noise()&4095)));
        put(w+2,uint16_t(0x1800+(noise()&2047)));
        for (int j=4;j<144;j+=4) put(w+j,uint32_t(noise()));
    }
}

void reference(int k,int m,const byte *w,size_t stride,const void *x,float *out) {
    for (int i=0;i<m;++i) {
        stock_q4raw(256*k,out+i,0,w+i*stride,0,x,0,1);
        CHECK(std::isfinite(out[i]));
    }
}

// Verify the exposed gate before packing. Neither input is writable,
// including the alias cases which would otherwise corrupt a future read.
void declines(bool disabled) {
    View weights(8*144,-1),x(292,-1),y(292,-1);
    fill(weights.p,8);
    input(x.p,1,0,0);
    input(y.p,1,1,0);
    weights.freeze();
    x.freeze();
    y.freeze();
    const auto *w=reinterpret_cast<const char *>(weights.p);
    float out[16];
    std::fill_n(out,16,-7.f);
    llmcpu_row v[3]={{reinterpret_cast<const char *>(x.p),out},
                     {reinterpret_cast<const char *>(y.p),out+8},{nullptr,nullptr}};
    reset();
    if (disabled) CHECK(!llmcpu_q4_two(256,w,144,8,v,2));
    for (int n : {0,1,3}) CHECK(!llmcpu_q4_two(256,w,144,8,v,n));
    for (int k : {-256,0,255,257}) CHECK(!llmcpu_q4_two(k,w,144,8,v,2));
    for (int m : {-4,0,4,7,9,10,11}) CHECK(!llmcpu_q4_two(256,w,144,m,v,2));
    CHECK(!llmcpu_q4_two(256,w,144,int64_t(INT32_MAX)+1,v,2));
    for (size_t pitch : {size_t(0),size_t(143),size_t(145),SIZE_MAX})
        CHECK(!llmcpu_q4_two(256,w,pitch,8,v,2));
    CHECK(!llmcpu_q4_two(256,nullptr,144,8,v,2));
    CHECK(!llmcpu_q4_two(256,w,144,8,nullptr,2));
    for (int t=0;t<2;++t) {
        const auto copy=v[t];
        v[t].input=nullptr;
        CHECK(!llmcpu_q4_two(256,w,144,8,v,2));
        v[t]=copy;
        for (float *p : {static_cast<float *>(nullptr),out+1,
                         reinterpret_cast<float *>(weights.p),reinterpret_cast<float *>(y.p)}) {
            v[t].output=p;
            CHECK(!llmcpu_q4_two(256,w,144,8,v,2));
        }
        v[t]=copy;
    }
    counts(0,0,0,0,0);
    for (float f : out) CHECK(f==-7.f);
}

void strip(int k,int m,bool padded,int selected) {
    const int stride=144*(k+int(padded));
    View w((m-1)*stride+144*k,-1),x(292*k,-1),y(292*k,-1),a(m*4,-1),b(m*4,-1);
    fill(w.p,(m-1)*(k+int(padded))+k);
    // The pinned fixture includes -128 in every block.
    input(x.p,k,0,0);
    input(y.p,k,1,0);
    w.freeze();
    x.freeze();
    y.freeze();
    llmcpu_row v[2]={{reinterpret_cast<const char *>(x.p),::new (b.p) float[m]},
                     {reinterpret_cast<const char *>(y.p),::new (a.p) float[m]}};
    std::vector<float> ref(2*m);
    for (int j=0;j<2;++j) reference(k,m,w.p,stride,v[j].input,ref.data()+j*m);
    const auto *base=reinterpret_cast<const char *>(w.p);
    const bool panel=m>=8 && k<=209;
    const bool active=panel && selected && !padded && m%4==0;
    for (int mode=0;mode<3;++mode) {
        for (auto &row : v) std::memset(row.output,0xff,m*4);
        reset();
        if (!mode) {
            watch=v;
            matrix=w.p;
            CHECK(llmcpu_q4_two(k*256,base,stride,m,v,2)==active);
            watch=nullptr;
            counts(active,0,selected,active,active ? m : 0);
        } else {
            // The general row routine and expert API do not know the
            // original dense column count. Neither may enter this shortcut.
            if (mode==1) llmcpu_pairs(type,k*256,base,stride,m,v,2);
            else llmcpu_matrix_rows(type,k*256,base,stride,m,v,2,true);
            counts(panel,panel ? m : 0,0,0,0);
        }
        for (int j=0;j<2;++j) {
            if (mode || active) CHECK(!std::memcmp(v[j].output,ref.data()+j*m,m*4));
            else for (int i=0;i<m;++i) {
                uint32_t bits;
                std::memcpy(&bits,v[j].output+i,4);
                CHECK(bits==UINT32_MAX);
            }
        }
    }
}

// Mirror the existing 4-row worker partition and L2 slab boundaries.
// A final slab of only four rows uses the stock per-row path.
void dense_counts(int k,int pitch,int m,int n,int nth,int selected) {
    int panels=0,rows=0;
    if (n==2 || n==10) for (int ith=0;ith<nth;++ith) {
        const int slab=pitch*144>4096 ? 64 : 128;
        const int first=m/4*ith/nth*4,end=m/4*(ith+1)/nth*4;
        for (int at=first;at<end;at+=slab) {
            const int strip=std::min(slab,end-at);
            if (strip>=8 && k<=209) {
                ++panels;
                rows+=strip;
            }
        }
    }
    counts(panels,selected ? 0 : rows,selected,panels,rows);
}

void projection(int k,int m,int mode,int nth,int selected) {
    const int n=mode==6 ? 10 : 2;
    const int lda=k+(mode==3),ldb=k+(mode==4),ldc=m+(mode==5);
    const int stride=144*lda,step=292*ldb;
    View w(m*stride,-1),x(n*step,-1),out(4*n*ldc,-1);
    fill(w.p,m*lda);
    std::vector<float> ref(n*ldc,-7.f);
    for (int t=0;t<n;++t) {
        input(x.p+t*step,k,t,0);
        if (m%4==0) reference(k,m,w.p,stride,x.p+t*step,ref.data()+t*ldc);
    }
    w.freeze();
    x.freeze();
    float *y=::new (out.p) float[n*ldc];
    std::fill_n(y,n*ldc,-7.f);
    ggml_compute_params p{};
    p.nth=nth;
    p.use_ref=mode==1;
    reset();
    for (p.ith=0;p.ith<p.nth;++p.ith) {
        const bool ok=llmcpu_dense_packed(&p,m,n,k,w.p,lda,x.p,ldb,y,ldc,type,GGML_TYPE_Q8_K,
                                          GGML_TYPE_F32,mode==2 ? w.p : nullptr);
        CHECK(ok==(m%4==0));
    }
    if (m%4) counts(0,0,0,0,0);
    else dense_counts(k,lda,m,n,nth,mode ? 0 : selected);
    CHECK(!std::memcmp(y,ref.data(),ref.size()*4));
}

// Run actual GGML F32 input conversion, dispatch and output stores.
// The routed graph alternates the slot assigned to each expert.
void graph(int k,int m,int n,bool routed,int nth,int selected,bool wide) {
    const int slots=routed ? 2 : 1, width=256*k;
    auto *ctx=ggml_init({8u<<20,nullptr,false});
    auto *w=ggml_new_tensor_3d(ctx,type,width,m,slots);
    auto *x=routed ? ggml_new_tensor_3d(ctx,GGML_TYPE_F32,width,slots,n)
                   : ggml_new_tensor_2d(ctx,GGML_TYPE_F32,width,n);
    auto *ids=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,slots,n);
    auto *data=static_cast<byte *>(w->data);
    fill(data,slots*m*k);
    std::vector<float> ref(slots*n*m);
    std::vector<byte> q(292*k);
    const auto quantize=ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float;
    for (int t=0;t<n*slots;++t) {
        const int expert=(t+t/slots)%slots;
        static_cast<int32_t *>(ids->data)[t]=expert;
        auto *f=static_cast<float *>(x->data)+t*width;
        for (int j=0;j<width;++j) f[j]=float(int(noise()%2049)-1024)/512.f;
        quantize(f,q.data(),width);
        reference(k,m,data+expert*w->nb[2],w->nb[1],q.data(),ref.data()+t*m);
    }
    auto *out=routed ? ggml_mul_mat_id(ctx,w,x,ids) : ggml_mul_mat(ctx,w,x);
    auto *g=ggml_new_graph_custom(ctx,16,false);
    ggml_build_forward_expand(g,out);
    // Lock the original singleton reduction only on larger prompts,
    // where ordinary tiled prompt kernels may have another FP32 order.
    if (n>=8) llmcpu_set_verify({32,n,15,0,nullptr,nullptr});
    std::memset(out->data,0xff,ggml_nbytes(out));
    reset();
    CHECK(ggml_graph_compute_with_ctx(ctx,g,nth)==GGML_STATUS_SUCCESS);
    llmcpu_set_verify({});
    CHECK(ggml_nbytes(out)==ref.size()*4);
    if (std::memcmp(out->data,ref.data(),ggml_nbytes(out))) {
        std::fprintf(stderr,"GGML output K=%d m=%d n=%d routed=%d threads=%d\n",
                     width,m,n,int(routed),nth);
        std::exit(1);
    }
    // SGEMM-off still permits ordinary expert pairs. Only the two new
    // entries must be absent for every disabled control and expert run.
    if (!routed && wide && !(m%4)) dense_counts(k,k,m,n,nth,n==2 ? selected : 0);
    else counts(-1,-1,0,0,0);
    ggml_free(ctx);
}
}

int main(int argc,char **argv) {
    CHECK(argc==4 && llmcpu::detect().evex());
    const int selected=std::atoi(argv[2]);
    const bool wide=std::atoi(argv[3])!=0;
    CHECK(selected>=0 && selected<=2 && (wide || !selected));
    ggml_cpu_init();
    if (!std::strcmp(argv[1],"pages")) {
        pages();
        CHECK(packs==805 && calls[1]==805 && calls[2]==805 && singles>0);
        std::puts("PASS 805 protected Q4_K views for split and t0_2");
    } else if (!std::strcmp(argv[1],"direct")) {
        CHECK(wide && llmcpu_avx512());
        declines(!selected);
        for (int k : {1,2,4,6,10,12,35,38,209,210})
            for (int m : {4,7,8,9,10,11,12,64,128})
                for (bool padded : {false,true}) strip(k,m,padded,selected);
        for (int k : {6,35}) for (int nth : {1,3}) {
            for (int mode=0;mode<7;++mode) projection(k,196,mode,nth,selected);
            projection(k,132,0,nth,selected);
            projection(k,67,0,nth,selected);
        }
        std::puts("PASS guarded two-position helper, unselected rows and dense projection boundaries");
    } else if (!std::strcmp(argv[1],"graphs")) {
        if (!wide) declines(true);
        graph(4,128,2,false,1,selected,wide);
        graph(6,192,2,false,3,selected,wide);
        graph(10,384,2,false,3,selected,wide);
        graph(12,132,2,false,1,selected,wide);
        graph(35,192,2,false,3,selected,wide);
        graph(38,196,2,false,1,selected,wide);
        graph(4,128,1,false,1,selected,wide);
        graph(6,192,3,false,3,selected,wide);
        graph(6,128,10,false,1,selected,wide);
        graph(4,192,2,true,1,selected,wide);
        graph(4,192,10,true,3,selected,wide);
        graph(6,67,2,false,1,selected,wide);
        std::puts("PASS 12 GGML graphs with stock Q4_K outputs and checked two-position calls");
    } else CHECK(false);
}
