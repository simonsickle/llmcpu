// Linux-only independent control for the mapped singleton experiment.
// Link with GNU --wrap against exactly the archives used by check-kquants.
#include "cpu.hpp"
#include "repack.h"
#include "ggml-cpu.h"
#include "ggml-cpu-impl.h"
#include "rows.h"
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <random>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

extern "C" {
void stock_q4raw(int,float *,size_t,const void *,size_t,const void *,size_t,int);
void __real_llmcpu_q4raw4_512(int,float *,const void *,const void *,int,size_t);
void __real_llmcpu_q4raw_prepared_512(int,float *,const void *,const void *);
void __real_llmcpu_q4raw_prep_512(int,void *,const void *);
}

static void need(bool ok, const char *why, int a=0, int b=0) {
    if (ok) return;
    std::fprintf(stderr,"Failure %s (%d, %d)\n",why,a,b);
    std::exit(2);
}

static std::atomic<int> wide{0}, single{0}, packs{0};
static bool enabled, dense, raw, avx512;
static constexpr auto type=GGML_TYPE_Q4_K;
static std::mt19937 random_bits(9041);

extern "C" void __wrap_llmcpu_q4raw4_512(int k,float *out,const void *w,const void *x,int m,size_t stride) {
    need(enabled && avx512 && k>=1 && k<=512 && stride==size_t(k)*144 && m>=8 && !(m%4),"x4 entry",k,m);
    wide+=m;
    __real_llmcpu_q4raw4_512(k,out,w,x,m,stride);
}
extern "C" void __wrap_llmcpu_q4raw_prepared_512(int k,float *out,const void *w,const void *x) {
    ++single;
    __real_llmcpu_q4raw_prepared_512(k,out,w,x);
}
extern "C" void __wrap_llmcpu_q4raw_prep_512(int k,void *out,const void *x) {
    ++packs;
    __real_llmcpu_q4raw_prep_512(k,out,x);
}
static void reset_counts() {
    wide=0;
    single=0;
    packs=0;
}
static void expect_counts(int x4,int x1,int prepared) {
    need(wide==x4,"x4 rows",wide,x4);
    need(single==x1,"x1 rows",single,x1);
    need(packs==prepared,"activation panels",packs,prepared);
}

// End each view immediately before an unreadable page. Odd block
// counts and row tails vary the starting alignment as well.
template<class T>
struct Guard {
    char *base;
    size_t size;
    T *p;
    explicit Guard(size_t n) {
        const size_t page=size_t(sysconf(_SC_PAGESIZE)), bytes=n*sizeof(T);
        size=((bytes+page-1)/page+1)*page;
        base=static_cast<char *>(mmap(nullptr,size,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0));
        need(base!=MAP_FAILED && mprotect(base+size-page,page,PROT_NONE)==0,"guard pages");
        p=::new (base+size-page-bytes) T[n];
    }
    Guard(const Guard&)=delete;
    Guard& operator=(const Guard&)=delete;
    ~Guard() { munmap(base,size); }
};

static void fill(block_q4_K &b) {
    const uint16_t d[]={uint16_t(0x1100+random_bits()%8192),uint16_t(0x1800+random_bits()%2048)};
    std::memcpy(&b,d,sizeof d);
    for(auto &v:b.scales)v=uint8_t(random_bits());
    for(auto &v:b.qs)v=uint8_t(random_bits());
}
static void fill(block_q8_K &b) {
    b.d=-0.0123f;
    for(auto &v:b.qs)v=int8_t(random_bits());
    for(auto &v:b.bsums)v=int16_t(random_bits());
    b.qs[255]=-128;
}

static void strips(int k,int m,int pitch) {
    const int bytes=pitch*sizeof(block_q4_K);
    Guard<block_q4_K> w((m-1)*pitch+k);
    Guard<block_q8_K> x(k);
    Guard<float> out(m+1);
    for(int i=0;i<(m-1)*pitch+k;i++) fill(w.p[i]);
    for(int i=0;i<k;i++) fill(x.p[i]);
    std::vector<float> ref(m+1,-7.f);
    for(int i=0;i<m;i++)
        stock_q4raw(k*256,ref.data()+1+i,0,w.p+i*pitch,0,x.p,0,1);
    llmcpu_row v{reinterpret_cast<const char *>(x.p),out.p+1};
    const auto *a=reinterpret_cast<const char *>(w.p);
    for(bool singleton:{false,true}) {
        std::fill_n(out.p,m+1,-7.f);
        reset_counts();
        if(singleton) llmcpu_matrix_rows(type,k*256,a,bytes,m,&v,1,true);
        else llmcpu_pairs(type,k*256,a,bytes,m,&v,1);
        const bool prepared=raw && avx512 && m>=8 && k<=512;
        const int four=enabled && prepared && singleton && pitch==k ? m/4*4 : 0;
        expect_counts(four,prepared ? m-four : 0,prepared ? 1 : 0);
        need(!std::memcmp(out.p,ref.data(),ref.size()*sizeof(float)),"guarded rows",k,m);
    }
}

// The real origin bit must remain clear for a one-column prompt tail,
// a packed descriptor, a padded matrix, or an explicit reference graph.
static void projection(int k,int pitch) {
    constexpr int m=172,cols=9;
    std::vector<block_q4_K> w(m*pitch);
    std::vector<block_q8_K> x(cols*k);
    for(auto &b:w)fill(b);
    for(auto &b:x)fill(b);
    std::vector<float> ref(m*cols+2,-7.f),out(ref);
    for(int t=0;t<cols;t++)for(int r=0;r<m;r++)
        stock_q4raw(k*256,ref.data()+1+t*m+r,0,w.data()+r*pitch,0,x.data()+t*k,0,1);
    for(int mode:{0,1,2,3})for(int threads:{1,3,4}) {
        ggml_compute_params p{};
        p.use_ref=mode==1;
        p.nth=threads;
        const void *extra=mode==2 ? w.data() : nullptr;
        const int n=mode==3 ? cols : 1;
        std::fill(out.begin(),out.end(),-7.f);
        reset_counts();
        for(p.ith=0;p.ith<p.nth;++p.ith) {
            const bool used=llmcpu_dense_packed(&p,m,n,k,w.data(),pitch,x.data(),k,out.data()+1,
                                                m,type,GGML_TYPE_Q8_K,GGML_TYPE_F32,extra);
            need(used==dense,"dense gate",k,mode);
        }
        const int four=enabled && mode==0 && pitch==k ? m : 0;
        const bool prepared=dense && avx512;
        // With nine inputs the final column is prepared once per L2 slab.
        // A singleton uses a single slab per worker even at large pitches.
        const int slab=n==1 ? m : size_t(pitch)*sizeof(block_q4_K)>4096 ? 64 : 128;
        int panels=0;
        for (int ith=0;ith<threads;++ith) {
            const int begin=(m/4*ith/threads)*4;
            const int end=(m/4*(ith+1)/threads)*4;
            panels+=(end-begin+slab-1)/slab;
        }
        expect_counts(four,prepared ? m-four : 0,prepared ? panels : 0);
        if(dense)need(!std::memcmp(out.data()+1,ref.data()+1,n*m*sizeof(float)),"dense scores",k,mode);
        need(out[0]==-7.f && std::all_of(out.begin()+1+(dense ? n*m : 0),out.end(),
                                         [](float v){return v==-7.f;}),"dense guards");
    }
}

// Check pinned GGML dispatch through the real F32 -> Q8_K conversion.
// Each tensor has a single matrix or two slots selecting disjoint experts.
static void graph(int n,bool routed) {
    constexpr int k=6,width=k*256,m=76;
    const int slots=routed ? 2 : 1;
    auto *ctx=ggml_init({4u<<20,nullptr,false});
    auto *a=ggml_new_tensor_3d(ctx,type,width,m,slots);
    auto *x=routed ? ggml_new_tensor_3d(ctx,GGML_TYPE_F32,width,slots,n) :
                     ggml_new_tensor_2d(ctx,GGML_TYPE_F32,width,n);
    auto *ids=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,slots,n);
    auto *w=static_cast<block_q4_K *>(a->data);
    for(int i=0;i<m*slots*k;i++)fill(w[i]);
    std::vector<float> ref(n*slots*m);
    for(int t=0;t<n*slots;t++) {
        const int expert=t%slots;
        static_cast<int32_t *>(ids->data)[t]=expert;
        auto *f=static_cast<float *>(x->data)+t*width;
        for(int i=0;i<width;i++)f[i]=float(int(random_bits()%2049)-1024)/512.f;
        block_q8_K q[k];
        ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(f,q,width);
        for(int i=0;i<m;i++)
            stock_q4raw(width,ref.data()+t*m+i,0,w+(expert*m+i)*k,0,q,0,1);
    }
    auto *dst=routed ? ggml_mul_mat_id(ctx,a,x,ids) : ggml_mul_mat(ctx,a,x);
    auto *g=ggml_new_graph_custom(ctx,16,false);
    ggml_build_forward_expand(g,dst);
    for(int nth:{1,3,4}) {
        llmcpu_set_verify({32,n,15});
        auto plan=ggml_graph_plan(g,nth,nullptr);
        std::vector<uint8_t> tmp(plan.work_size);
        plan.work_data=tmp.data();
        std::memset(dst->data,0x7f,ggml_nbytes(dst));
        reset_counts();
        need(ggml_graph_compute(g,&plan)==GGML_STATUS_SUCCESS,"GGML execution");
        llmcpu_set_verify({});
        const int four=enabled && !routed && n==1 ? m : 0;
        need(wide==four,"GGML x4 rows",wide,four);
        need(ggml_nbytes(dst)==ref.size()*sizeof(float) &&
             !std::memcmp(dst->data,ref.data(),ggml_nbytes(dst)),"GGML output",n,routed);
    }
    ggml_free(ctx);
}

int main(int argc,char **argv) {
    need(argc==6,"expected x4 dense raw wide vnni");
    enabled=std::atoi(argv[1]);
    dense=std::atoi(argv[2]);
    raw=std::atoi(argv[3]);
    avx512=std::atoi(argv[4]);
    ggml_cpu_init();
    need(llmcpu_avx512()==avx512 && llmcpu_vnni()==bool(std::atoi(argv[5])),"CPU dispatch");
    for(int k:{1,2,4,6,10,35,38,64,512,513})for(int pitch:{k,k+1}) {
        for(int m:{7,8,9,10,11})strips(k,m,pitch);
        if(k==6 || k==10 || k==35 || k==38) {
            for(int m:{169,170,171,172})strips(k,m,pitch);
            projection(k,pitch);
        }
    }
    for(bool routed:{false,true})for(int n:{1,9})graph(n,routed);
    std::puts("PASS 264 guarded strips, 96 dense projections, 12 GGML graphs");
}
