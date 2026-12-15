// Linux x86-64 CPU_REPACK Q4_Kx8 study. The only symbol interposition
// applies to this executable. All three timed arms call one low-level dot.
#include <cstddef>
#include "repack.h"
#include "ggml-cpu.h"
#include "ggml-alloc.h"
#include "cpu.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <memory>
#include <random>
#include <sched.h>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>
static_assert(sizeof(block_q4_Kx8)==1152 && offsetof(block_q4_Kx8,qs)==128);
static_assert(sizeof(block_q8_K)==292 && offsetof(block_q8_K,bsums)==260);
static_assert(sizeof(block_q4_K)==144);
extern "C" {
using dot=void(int,float *,const void *,const void *,int);
dot llmcpu_q4k_512,d4_single,d4_dual;
using gemv=void(int,float *,size_t,const void *,const void *,int,int);
gemv stock_q4k,__real_ggml_gemv_q4_K_8x8_q8_K;
}
static constexpr dot *functions[]={llmcpu_q4k_512,d4_single,d4_dual};
static constexpr const char *names[]={"prior","single","dual"};
[[noreturn]] static void fail(const char *msg,int k=-1,int n=-1,int i=-1) {
    std::fprintf(stderr,"FAIL %s width=%d rows=%d at=%d\n",msg,k,n,i);
    std::exit(1);
}
static void compare(const float *out,const float *ref,int width,int rows,const char *arm) {
    if (!std::memcmp(out,ref,rows*sizeof(float))) return;
    for (int i=0;i<rows;++i) if (std::memcmp(out+i,ref+i,sizeof(float))) {
        std::fprintf(stderr,"%s received %a expected %a\n",arm,out[i],ref[i]);
        fail("different FP32",width,rows,i);
    }
    fail("mismatch",width,rows);
}

struct Guard {
    unsigned char *base,*end;
    size_t size;
    explicit Guard(size_t n) {
        const size_t page=size_t(sysconf(_SC_PAGESIZE));
        size=((n+page-1)/page+2)*page;
        base=static_cast<unsigned char *>(mmap(nullptr,size,PROT_NONE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0));
        if (base==MAP_FAILED || mprotect(base+page,size-2*page,PROT_READ|PROT_WRITE)) fail("mmap");
        end=base+size-page;
    }
    ~Guard() { munmap(base,size); }
};

static void guard_test() {
    std::mt19937 g(51403);
    Guard weights(64*33*1152+5), inputs(64*292+5), outputs(33*32+4);
    uint64_t scores=0,cases=0;
    for (int blocks:{1,2,3,4,5,6,8,10,16,32,35,38,64})
    for (int tiles:{1,2,3,4,5,7,8,11,12,16,17,32,33})
    for (int kind=0;kind<9;++kind) {
        auto w=std::vector<block_q4_Kx8>(tiles*blocks);
        auto x=std::vector<block_q8_K>(blocks);
        const int rows=8*tiles,width=256*blocks;
        for (auto &b:w) {
            for (int i=0;i<8;++i) {
                b.d[i]=uint16_t((g()&0x8000)|(0x1000+g()%0x2800));
                b.dmin[i]=uint16_t((g()&0x8000)|(0x1000+g()%0x2800));
                if (kind==6) b.d[i]=b.dmin[i]=uint16_t(g()&0x8000);
            }
            auto *p=reinterpret_cast<unsigned char *>(&b);
            for (size_t j=32;j<sizeof b;++j) p[j]=uint8_t(g());
            if (kind==1 || kind==2) std::memset(p+32,255,sizeof b-32);
            if (kind==4) std::memset(p+32,0,96);
            if (kind==5) std::memset(p+128,0,1024);
        }
        for (auto &b:x) {
            b.d=float(int(g()%2001)-1000)/65536.f;
            if (kind==3) b.d=-0.f;
            for (int j=0;j<16;++j) {
                int s=0;
                for (int i=0;i<16;++i) {
                    const int v=kind==1?-128:kind==2?127:kind==7?(i%2?-128:127):int(g()%256)-128;
                    b.qs[j*16+i]=int8_t(v);
                    s+=v;
                }
                b.bsums[j]=int16_t(s);
            }
        }
        std::vector<float> expected(rows);
        stock_q4k(width,expected.data(),rows,w.data(),x.data(),1,rows);
        // Include odd addresses for the assembly inputs only. In the
        // aligned cases the very next byte after each buffer is unmapped.
        auto *a=weights.end-w.size()*sizeof(w[0])-(kind==8?3:0);
        auto *v=inputs.end-x.size()*sizeof(x[0])-(kind==8?1:0);
        std::memcpy(a,w.data(),w.size()*sizeof(w[0]));
        std::memcpy(v,x.data(),x.size()*sizeof(x[0]));
        auto *out=reinterpret_cast<float *>(outputs.end)-rows;
        for (int arm=0;arm<3;++arm) {
            std::fill_n(out-1,rows+1,-451.f);
            functions[arm](blocks,out,a,v,tiles);
            if (out[-1]!=-451.f) fail("output sentinel",width,rows);
            compare(out,expected.data(),width,rows,names[arm]);
            ++cases;
            scores+=rows;
        }
    }
    std::printf("PASS guarded comparisons=%llu FP32=%llu\n",
        (unsigned long long) cases,(unsigned long long) scores);
}

static std::atomic<int> mode{-1}, checked{0}, calls{0};
static std::atomic<bool> counting{false};
extern "C" void __wrap_ggml_gemv_q4_K_8x8_q8_K(
        int n,float *y,size_t bs,const void *w,const void *x,int nr,int nc) {
    const int arm=mode.load(std::memory_order_relaxed);
    if (n<=0 || n%256 || nr!=1 || nc<=0 || nc%8 || arm>2) fail("shape",n,nc);
    if (counting.load(std::memory_order_relaxed)) {
        checked.fetch_add(nc,std::memory_order_relaxed);
        calls.fetch_add(1,std::memory_order_relaxed);
    }
    if (arm<0) __real_ggml_gemv_q4_K_8x8_q8_K(n,y,bs,w,x,nr,nc);
    else functions[arm](n/256,y,w,x,nc/8);
}

struct Graph {
    const int k,m;
    ggml_context *wc,*gc;
    ggml_backend_buffer_t buffer;
    ggml_tensor *w,*x,*out;
    ggml_cgraph *graph;
    ggml_cplan plan;
    std::vector<uint8_t> work;
    std::vector<float> expected;
    Graph(int width,int rows,ggml_threadpool_t pool,int bank)
        : k(width),m(rows),expected(rows) {
        std::mt19937 g(731911+bank*31+k*7+m);
        std::vector<unsigned char> data(size_t(k/256)*m*144);
        for (size_t off=0;off<data.size();off+=144) {
            const uint16_t ds[2]={uint16_t(0x1400+g()%0x1800),uint16_t(0x1000+g()%0x1800)};
            std::memcpy(data.data()+off,ds,4);
            for (int j=4;j<144;j+=4) {
                const uint32_t codes=g();
                std::memcpy(data.data()+off+j,&codes,4);
            }
        }
        wc=ggml_init({2*ggml_tensor_overhead(),nullptr,true});
        w=ggml_new_tensor_2d(wc,GGML_TYPE_Q4_K,k,m);
        buffer=ggml_backend_alloc_ctx_tensors_from_buft(wc,ggml_backend_cpu_repack_buffer_type());
        if (!buffer || !w->extra || ggml_nbytes(w)!=data.size()) fail("CPU_REPACK",k,m);
        ggml_backend_tensor_set(w,data.data(),0,data.size());
        gc=ggml_init({1u<<20,nullptr,false});
        x=ggml_new_tensor_2d(gc,GGML_TYPE_F32,k,1);
        float *in=static_cast<float *>(x->data);
        for (int j=0;j<k;++j) in[j]=float(int(g()%8193)-4096)/4096.f;
        std::vector<block_q8_K> q(k/256);
        ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(in,q.data(),k);
        stock_q4k(k,expected.data(),m,w->data,q.data(),1,m);
        out=ggml_mul_mat(gc,w,x);
        graph=ggml_new_graph_custom(gc,16,false);
        ggml_build_forward_expand(graph,out);
        plan=ggml_graph_plan(graph,3,pool);
        work.resize(plan.work_size);
        plan.work_data=work.data();
        if (plan.n_threads!=3 || ggml_nbytes(out)!=m*4u) fail("worker count",k,m);
    }
    ~Graph() {
        ggml_free(gc);
        ggml_backend_buffer_free(buffer);
        ggml_free(wc);
    }
    double run(int arm,bool trace=false) {
        mode.store(arm,std::memory_order_relaxed);
        if (trace) {
            checked=0;
            calls=0;
            counting=true;
        }
        using clock=std::chrono::steady_clock;
        const auto t=clock::now();
        if (ggml_graph_compute(graph,&plan)!=GGML_STATUS_SUCCESS) fail("compute",k,m);
        const auto elapsed=std::chrono::duration<double,std::milli>(clock::now()-t).count();
        if (trace) {
            counting=false;
            if (checked!=m || !calls) fail("direct GEMV coverage",k,m,checked);
        }
        compare(static_cast<const float *>(out->data),expected.data(),k,m,arm<0?"dispatcher":names[arm]);
        return elapsed;
    }
};

static void trial(int k,int m,int banks,int rounds,int reps,ggml_threadpool_t pool) {
    std::vector<std::unique_ptr<Graph>> g;
    for (int i=0;i<banks;++i) g.emplace_back(new Graph(k,m,pool,i));
    for (int arm=-1;arm<3;++arm) for (auto &p:g) p->run(arm,true);
    int seq[3]={0,1,2};
    std::vector<double> ms(reps);
    for (int r=0;r<rounds;++r) {
        for (int pos=0;pos<3;++pos) {
            int arm=seq[pos];
            for (int j=0;j<2*banks;++j) g[j%banks]->run(arm);
            for (int j=0;j<reps;++j) ms[j]=g[j%banks]->run(arm);
            std::printf("{\"width\":%d,\"rows\":%d,\"banks\":%d,\"round\":%d,\"index\":%d,"
                "\"arm\":\"%s\",\"checked_fp32\":%d,\"ms\":[",
                k,m,banks,r+1,pos,names[arm],m*(reps+2*banks));
            for (int j=0;j<reps;++j) std::printf("%s%.7f",j?",":"",ms[j]);
            std::puts("]}");
            std::fflush(stdout);
        }
        std::next_permutation(seq,seq+3);
    }
}
int main(int argc,char **argv) {
    ggml_cpu_init();
    if (!llmcpu_avx512()) fail("full AVX-512 VNNI required");
    if (argc==1) { guard_test(); return 0; }
    if (argc!=3) fail("usage: bench [rounds reps]");
    const int rounds=std::atoi(argv[1]), reps=std::atoi(argv[2]);
    if (rounds<6 || rounds>120 || rounds%6 || reps<1 || reps>1000 || reps%8)
        fail("rotate all six orders with a multiple of eight repetitions");
    cpu_set_t set;
    if (sched_getaffinity(0,sizeof(set),&set) || CPU_COUNT(&set)!=3 ||
            !CPU_ISSET(0,&set) || !CPU_ISSET(2,&set) || !CPU_ISSET(4,&set))
        fail("use taskset -c 0,2,4");
    auto cfg=ggml_threadpool_params_default(3);
    cfg.cpumask[0]=cfg.cpumask[2]=cfg.cpumask[4]=true;
    cfg.strict_cpu=true;
    auto pool=ggml_threadpool_new(&cfg);
    if (!pool) fail("threadpool");
    for (int banks:{1,8}) {
        trial(1536,8960,banks,rounds,reps,pool);
        trial(8960,1536,banks,rounds,reps,pool);
        trial(2560,9728,banks,rounds,reps,pool);
        trial(9728,2560,banks,rounds,reps,pool);
    }
    ggml_threadpool_free(pool);
}
