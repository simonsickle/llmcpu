// Linux. Wrap real assembly calls to distinguish four-input strips from
// per-row products, and both from the two existing narrow paths.
#include "rows.h"
#include "fixtures.inc"

extern "C" {
decltype(llmcpu_q4rows_pack4) __real_llmcpu_q4rows_pack4;
decltype(llmcpu_q4rows_4) __real_llmcpu_q4rows_4;
decltype(llmcpu_q4quad_split) __real_llmcpu_q4quad_split;
}

namespace {
constexpr int off=0,ordinary=3,split=4;  // avx2=1 and vnni=2 from fixtures.inc
std::atomic<int> packs4{},singles4{},calls4{},rows4{};
thread_local const llmcpu_row *watch;
thread_local const void *matrix,*prepared;

void clear_counts() {
    reset();  // Narrow counters
    packs4=0;
    singles4=0;
    calls4=0;
    rows4=0;
    prepared=nullptr;
}

void wide_counts(int panels,int singles,int groups,int rows) {
    if ((panels>=0 && packs4!=panels) || (singles>=0 && singles4!=singles) ||
         calls4!=groups || rows4!=rows) {
        std::fprintf(stderr,"pack4=%d x1=%d split=%d rows=%d expected %d %d %d %d\n",
                     packs4.load(),singles4.load(),calls4.load(),rows4.load(),
                     panels,singles,groups,rows);
        std::exit(1);
    }
}
}

extern "C" void __wrap_llmcpu_q4rows_pack4(int k,void *panel,const llmcpu_row *v) {
    if (watch) {
        for (int t=0;t<4;++t) CHECK(v[t].input==watch[t].input);
        prepared=panel;
    }
    ++packs4;
    __real_llmcpu_q4rows_pack4(k,panel,v);
}
extern "C" void __wrap_llmcpu_q4rows_4(int k,float *out,const void *w,const void *panel) {
    ++singles4;
    __real_llmcpu_q4rows_4(k,out,w,panel);
}
extern "C" void __wrap_llmcpu_q4quad_split(int k,const llmcpu_row *v,const void *w,const void *p,int m) {
    CHECK(k>=1 && k<=121 && m>=4 && !(m%4));
    if (watch) {
        CHECK(w==matrix && p==prepared);
        for (int t=0;t<4;++t) CHECK(v[t].output==watch[t].output);
    }
    ++calls4;
    rows4+=m;
    __real_llmcpu_q4quad_split(k,v,w,p,m);
}

namespace {
// Every failure must precede packing or writing. Include overlaps with
// earlier and later descriptors, including just the final float of a range.
void declines(bool disabled) {
    View weights(8*144,-1),x(4*292,-1);
    fill(weights.p,8);
    float out[4*8];
    std::fill_n(out,32,-7.f);
    llmcpu_row v[4];
    for (int t=0;t<4;++t) {
        input(x.p+t*292,1,t,0);
        v[t]={reinterpret_cast<const char *>(x.p+t*292),out+8*t};
    }
    weights.freeze();
    x.freeze();
    const auto *w=reinterpret_cast<const char *>(weights.p);
    auto accept=[&] { return llmcpu_q4_four(256,w,144,8,v,4); };
    clear_counts();
    if (disabled) CHECK(!accept());
    for (int n : {-1,0,1,2,3,5,6,7,8,12}) CHECK(!llmcpu_q4_four(256,w,144,8,v,n));
    for (int width : {-256,0,255,257}) CHECK(!llmcpu_q4_four(width,w,144,8,v,4));
    CHECK(!llmcpu_q4_four(122*256,w,122*144,8,v,4));
    for (int m : {-4,0,4,7,9,10,11}) CHECK(!llmcpu_q4_four(256,w,144,m,v,4));
    CHECK(!llmcpu_q4_four(256,w,144,int64_t(INT32_MAX)+1,v,4));
    for (size_t pitch : {size_t(0),size_t(143),size_t(145),SIZE_MAX})
        CHECK(!llmcpu_q4_four(256,w,pitch,8,v,4));
    CHECK(!llmcpu_q4_four(256,nullptr,144,8,v,4));
    CHECK(!llmcpu_q4_four(256,w,144,8,nullptr,4));
    CHECK(!llmcpu_q4_four(256,reinterpret_cast<const char *>(UINTPTR_MAX-7),144,8,v,4));
    CHECK(!llmcpu_q4_four(256,w,144,8,reinterpret_cast<const llmcpu_row *>(UINTPTR_MAX-7),4));
    CHECK(!llmcpu_q4_four(256,w,144,8,reinterpret_cast<const llmcpu_row *>(x.p+1),4));
    for (int t=0;t<4;++t) {
        const auto copy=v[t];
        v[t].input=nullptr;
        CHECK(!accept());
        v[t].input=reinterpret_cast<const char *>(UINTPTR_MAX-7);
        CHECK(!accept());
        v[t]=copy;
        for (float *p : {static_cast<float *>(nullptr),reinterpret_cast<float *>(UINTPTR_MAX-15),
                         reinterpret_cast<float *>(weights.p+8*144-4),reinterpret_cast<float *>(v)}) {
            v[t].output=p;
            CHECK(!accept());
        }
        for (int j=0;j<4;++j) {
            v[t].output=reinterpret_cast<float *>(x.p+292*j+288);
            CHECK(!accept());
            if (t!=j) {
                v[t].output=out+8*j+7;
                CHECK(!accept());
            }
        }
        v[t]=copy;
    }
    wide_counts(0,0,0,0);
    Expected{}.verify(off,true);
    for (float f : out) CHECK(f==-7.f);
}

void strip(int k,int m,bool padded,bool selected) {
    const int pitch=k+int(padded), stride=144*pitch;
    View w((m-1)*stride+144*k,-1),desc(4*sizeof(llmcpu_row),-1);
    View x[]={View(292*k,-1),View(292*k,-1),View(292*k,-1),View(292*k,-1)};
    View y[]={View(4*m,-1),View(4*m,-1),View(4*m,-1),View(4*m,-1)};
    fill(w.p,(m-1)*pitch+k);
    w.freeze();
    auto *v=::new (desc.p) llmcpu_row[4];
    std::vector<float> ref(4*m);
    for (int t=0;t<4;++t) {
        input(x[t].p,k,t,0);
        x[t].freeze();
        constexpr int dest[]={2,0,3,1};
        v[t]={reinterpret_cast<const char *>(x[t].p),::new (y[dest[t]].p) float[m]};
        reference(k,m,w.p,stride,x[t].p,ref.data()+t*m);
    }
    desc.freeze();
    const auto *base=reinterpret_cast<const char *>(w.p);
    const bool panel=m>=8 && k<=121;
    const bool active=panel && selected && !padded && m%4==0;
    for (int mode=0;mode<3;++mode) {
        for (int t=0;t<4;++t) std::memset(v[t].output,0xff,m*4);
        clear_counts();
        if (!mode) {
            watch=v;
            matrix=w.p;
            CHECK(llmcpu_q4_four(k*256,base,stride,m,v,4)==active);
            watch=nullptr;
            wide_counts(active,0,active,active ? m : 0);
        } else {
            // Neither the expert interface nor the generic row routine
            // proves this is an entire four-position projection.
            if (mode==1) llmcpu_pairs(type,k*256,base,stride,m,v,4);
            else llmcpu_matrix_rows(type,k*256,base,stride,m,v,4,true);
            wide_counts(panel,panel ? m : 0,0,0);
        }
        Expected{}.verify(off,true);
        for (int t=0;t<4;++t) {
            if (mode || active) CHECK(!std::memcmp(v[t].output,ref.data()+t*m,m*4));
            else for (int r=0;r<m;++r) {
                uint32_t bits;
                std::memcpy(&bits,v[t].output+r,4);
                CHECK(bits==UINT32_MAX);
            }
        }
    }
}

// Check each worker's complete groups and four-row slab tails. For the
// shapes here an eight-position group always fits in a single wide panel.
void dense_counts(int k,int pitch,int m,int n,int nth,int path) {
    Expected expected;
    int panels=0,rows=0;
    for (int ith=0;ith<nth;++ith) {
        const int slab=pitch*144>4096 ? 64 : 128;
        const int first=m/4*ith/nth*4,end=m/4*(ith+1)/nth*4;
        for (int at=first;at<end;at+=slab) {
            const int strip=std::min(slab,end-at);
            for (int t=0;t<n;t+=8) {
                const int count=std::min(8,n-t);
                if (path==avx2 || path==vnni) expected.add(k,strip,count);
                if (path>=ordinary && count==4 && strip>=8 && k<=121) {
                    ++panels;
                    rows+=strip;
                }
            }
        }
    }
    const bool active=path==split && n==4;
    wide_counts(panels,active ? 0 : rows,active ? panels : 0,active ? rows : 0);
    expected.verify(path,n!=1);
}

void projection(int k,int m,int mode,int nth,int path) {
    const int n=mode==6 ? 12 : 4;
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
    clear_counts();
    for (p.ith=0;p.ith<p.nth;++p.ith) {
        const bool ok=llmcpu_dense_packed(&p,m,n,k,w.p,lda,x.p,ldb,y,ldc,type,GGML_TYPE_Q8_K,
                                          GGML_TYPE_F32,mode==2 ? w.p : nullptr);
        CHECK(ok==(m%4==0));
    }
    if (m%4) {
        wide_counts(0,0,0,0);
        Expected{}.verify(off,true);
    } else dense_counts(k,lda,m,n,nth,mode ? ordinary : path);
    CHECK(!std::memcmp(y,ref.data(),ref.size()*4));
}
// Run actual GGML F32 input conversion, dispatch and output stores.
// The routed graph alternates the slot assigned to each expert.
void graph(int k,int m,int n,bool routed,int nth,int path) {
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
    clear_counts();
    CHECK(ggml_graph_compute_with_ctx(ctx,g,nth)==GGML_STATUS_SUCCESS);
    llmcpu_set_verify({});
    CHECK(ggml_nbytes(out)==ref.size()*4);
    if (std::memcmp(out->data,ref.data(),ggml_nbytes(out))) {
        std::fprintf(stderr,"GGML output K=%d m=%d n=%d routed=%d threads=%d\n",
                     width,m,n,int(routed),nth);
        std::exit(1);
    }
    if (path!=off && !routed && m%4==0) {
        dense_counts(k,k,m,n,nth,path);
    } else {
        // Expert routing may partition rows differently on a NUMA host.
        // Both experts must account for every position on narrow paths.
        wide_counts(-1,-1,0,0);
        if (routed && (path==avx2 || path==vnni)) {
            CHECK(scores==slots*n*m && packed>0);
            for (int i=2;i<=4;++i) CHECK(calls[3-path][i]==0);
        } else Expected{}.verify(off,false);
    }
    ggml_free(ctx);
}

void graphs(int path) {
    declines(path!=split);
    if (path==avx2 || path==vnni) CHECK(!llmcpu_avx512() && llmcpu_vnni()==(path==vnni));
    if (path>=ordinary) CHECK(llmcpu_avx512());
    for (int n : {2,3,4,5,6,7,8,10,12}) graph(6,192,n,false,3,path);
    graph(4,128,4,false,1,path);
    graph(10,384,4,false,3,path);
    graph(12,132,4,false,1,path);
    graph(35,192,4,false,3,path);
    graph(38,196,4,false,1,path);
    for (int k : {121,122}) graph(k,12,4,false,1,path);
    graph(4,128,1,false,1,path);
    graph(6,67,4,false,1,path);
    graph(4,192,4,true,1,path);
    graph(4,192,12,true,3,path);
}
}

int main(int argc,char **argv) {
    CHECK(argc==3 && llmcpu::detect().evex());
    const int path=std::atoi(argv[2]);
    CHECK(path>=off && path<=split);
    ggml_cpu_init();
    if (!std::strcmp(argv[1],"pages")) {
        clear_counts();
        pages();
        wide_counts(686,20004,686,20004);
        Expected{}.verify(off,true);
        std::puts("PASS 686 protected four-input cases, 80016 scores per product");
    } else if (!std::strcmp(argv[1],"direct")) {
        CHECK(path>=ordinary && llmcpu_avx512());
        declines(path!=split);
        for (int k : {1,2,6,10,35,38,121,122})
            for (int m : {4,7,8,9,10,11,12,64,128})
                for (bool padded : {false,true}) strip(k,m,padded,path==split);
        for (int k : {6,35}) for (int nth : {1,3}) {
            for (int mode=0;mode<7;++mode) projection(k,196,mode,nth,path);
            projection(k,132,0,nth,path);
            projection(k,67,0,nth,path);
        }
        for (int k : {121,122}) projection(k,12,0,1,path);
        std::puts("PASS four-input gate, 144 guarded strips and 38 dense projections");
    } else if (!std::strcmp(argv[1],"graphs")) {
        graphs(path);
        std::puts("PASS 20 dense and routed GGML graphs with linked stock Q4_K outputs");
    } else CHECK(false);
}
