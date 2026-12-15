// Compare the same ggml_mul_mat graph and activation quantizer on both arms.
// Only this executable wraps llmcpu_dense_packed, after ggml's input barrier.
#include "check.hpp"
#include <atomic>
#include <chrono>
#include <sched.h>
#include <sys/resource.h>
#include <thread>

using Clock=std::chrono::steady_clock;
static double elapsed(Clock::time_point start) {
    return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
}
static cpu_set_t affinity() {
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0,sizeof(set),&set)) fail("read affinity");
    return set;
}
static int single_cpu() {
    const auto set=affinity();
    const int cpu=sched_getcpu();
    if ((cpu!=0 && cpu!=2 && cpu!=4) || CPU_COUNT(&set)!=1 || !CPU_ISSET(cpu,&set))
        fail("expected one allowed and current CPU in {0,2,4}",-1,-1,-1,cpu);
    return cpu;
}
static int pin(int cpu) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu,&set);
    if (sched_setaffinity(0,sizeof(set),&set) || single_cpu()!=cpu) fail("affinity");
    return cpu;
}
static long rss() {
    FILE *f=std::fopen("/proc/self/status","r");
    if (!f) fail("RSS access");
    char line[256];
    long value=-1;
    while (std::fgets(line,sizeof(line),f))
        if (std::sscanf(line,"VmRSS: %ld kB",&value)==1) break;
    std::fclose(f);
    if (value<0) fail("RSS read");
    return value;
}
static rusage usage() {
    rusage u{};
    if (getrusage(RUSAGE_SELF,&u)) fail("usage");
    return u;
}

static std::atomic<const h50::Panel *> selected{nullptr};
static std::atomic<int> visits{-1};
static std::atomic<int> cpu_of[3];
extern "C" bool __real_llmcpu_dense_packed(const ggml_compute_params *,int64_t,int64_t,int64_t,
        const void *,int64_t,const void *,int64_t,void *,int64_t,int,int,int,const void *);
extern "C" bool __wrap_llmcpu_dense_packed(const ggml_compute_params *p,int64_t m,int64_t n,
        int64_t k,const void *a,int64_t lda,const void *b,int64_t ldb,void *c,int64_t ldc,
        int at,int bt,int ct,const void *extra) {
    const auto *v=selected.load(std::memory_order_acquire);
    if (!p || p->nth!=3 || p->ith<0 || p->ith>=3) fail("worker count");
    if (visits.load(std::memory_order_relaxed)>=0) {
        if (cpu_of[p->ith].exchange(single_cpu())!=-1) fail("duplicate worker");
        visits.fetch_add(1,std::memory_order_relaxed);
    } else if (sched_getcpu()!=cpu_of[p->ith].load(std::memory_order_relaxed)) {
        fail("worker migrated",int(k*32),int(m),int(n),p->ith);
    }
    if (v && h50::execute(*v,p,m,n,k,a,lda,b,ldb,c,ldc,at,bt,ct,extra)) return true;
    // A live integration would use this fallback. For the benchmark, reject
    // any result produced by the wrong arm instead of timing a silent miss.
    const bool ok=__real_llmcpu_dense_packed(p,m,n,k,a,lda,b,ldb,c,ldc,at,bt,ct,extra);
    if (v || !ok) fail(v?"candidate fell back":"raw declined",int(k*32),int(m),int(n));
    return ok;
}
struct Matrix {
    int k,m;
    ggml_context *ctx;
    ggml_tensor *w;
    h50::Panel v;
    Matrix(int width,int rows) : k(width),m(rows) {
        const size_t bytes=size_t(rows)*k/32*34;
        ctx=ggml_init({bytes+(1u<<20),nullptr,false});
        if (!ctx) fail("context");
        w=ggml_new_tensor_2d(ctx,GGML_TYPE_Q8_0,k,m);
        if (!w || !w->data || w->extra || ggml_nbytes(w)!=bytes) fail("weights",k,m);
        std::mt19937 g(733184+k*13+m);
        auto *data=static_cast<byte *>(w->data);
        for (size_t offset=0;offset<bytes;offset+=34) {
            const auto delta=uint16_t(0x1200+g()%0x1600);
            std::memcpy(data+offset,&delta,2);
            for (int j=2;j<34;j+=4) {
                const uint32_t codes=g();
                std::memcpy(data+offset+j,&codes,4);
            }
        }

        const auto mask=affinity();
        int pack_cpus[3]={-1,-1,-1};
        const auto before=rss();
        const auto u0=usage();
        const auto t=Clock::now();
        auto *packed=static_cast<byte *>(mmap(nullptr,bytes,PROT_READ|PROT_WRITE,
                                              MAP_PRIVATE|MAP_ANONYMOUS,-1,0));
        if (packed==MAP_FAILED) fail("allocation",k,m);
        v={data,packed,bytes,bytes,m,k/32,false};
        auto part=[&](int worker) {
            pack_cpus[worker]=pin(worker*2);
            if (!h50::pack(v,worker,3)) fail("parallel pack",k,m);
        };
        // GGML owns this caller's affinity. Its pthread implementation
        // assigns worker 0 the last CPU, not the first one. Never pin
        // the caller during setup; launch all packers separately.
        std::thread t0(part,0),t1(part,1),t2(part,2);
        t0.join();
        t1.join();
        t2.join();
        v.valid=true;
        const auto ms=elapsed(t);
        const auto u1=usage();
        const auto after=rss();
        const auto postmask=affinity();
        if (!CPU_EQUAL(&mask,&postmask)) fail("packer changed caller affinity");
        std::printf("{\"kind\":\"setup\",\"width\":%d,\"rows\":%d,\"bytes\":%zu,"
                    "\"pack_cpus\":[%d,%d,%d],"
                    "\"pack_ms\":%.7f,\"rss_before_kib\":%ld,\"rss_after_kib\":%ld,"
                    "\"peak_kib\":%ld,\"minor_faults\":%ld,\"major_faults\":%ld}\n",
                    k,m,bytes,pack_cpus[0],pack_cpus[1],pack_cpus[2],ms,before,after,
                    u1.ru_maxrss,u1.ru_minflt-u0.ru_minflt,
                    u1.ru_majflt-u0.ru_majflt);
        std::fflush(stdout);
    }
    ~Matrix() {
        selected.store(nullptr,std::memory_order_release);
        if (munmap(v.data,v.bytes)) fail("unmap");
        ggml_free(ctx);
    }
};

struct Graph {
    Matrix &a;
    int k,m,n;
    ggml_context *ctx;
    ggml_tensor *x,*y;
    ggml_cgraph *graph;
    ggml_cplan plan;
    std::vector<byte> work;
    std::vector<float> input,expected;
    Graph(Matrix &mat,int columns,ggml_threadpool_t pool)
        : a(mat),k(mat.k),m(mat.m),n(columns),input(2*k*n),expected(2*m*n) {
        ctx=ggml_init({(2u<<20)+size_t(k+m)*n*4,nullptr,false});
        if (!ctx) fail("graph context");
        x=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,k,n);
        y=ggml_mul_mat(ctx,a.w,x);
        graph=ggml_new_graph_custom(ctx,16,false);
        ggml_build_forward_expand(graph,y);
        plan=ggml_graph_plan(graph,3,pool);
        work.resize(plan.work_size);
        plan.work_data=work.data();
        if (plan.n_threads!=3 || ggml_nbytes(y)!=4u*m*n) fail("plan",k,m,n);
        std::mt19937 g(748817+k*5+m+11*n);
        for (auto &f:input) f=float(int(g()%8193)-4096)/4096.f;
        std::vector<byte> q(k/32*n*34);
        for (int i=0;i<2;++i) {
            for (int j=0;j<n;++j)
                ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float(
                        input.data()+(i*n+j)*k,q.data()+j*(k/32*34),k);
            reference(a.v.source,q.data(),expected.data()+i*m*n,k,m,n);
        }
    }
    ~Graph() { ggml_free(ctx); }
    double run(bool packed,int index,bool trace=false) {
        const int i=index%2;
        std::memcpy(x->data,input.data()+i*n*k,n*k*4);
        std::memset(y->data,0xff,n*m*4);
        selected.store(packed?&a.v:nullptr,std::memory_order_release);
        if (trace) {
            for (auto &cpu:cpu_of) cpu.store(-1);
            visits=0;
        }
        const auto t=Clock::now();
        if (ggml_graph_compute(graph,&plan)!=GGML_STATUS_SUCCESS) fail("compute",k,m,n);
        const auto ms=elapsed(t);
        if (trace) {
            if (visits.exchange(-1)!=3) fail("interposition",k,m,n);
            const int c0=cpu_of[0],c1=cpu_of[1],c2=cpu_of[2];
            if (c0<0 || c1<0 || c2<0 || c0==c1 || c0==c2 || c1==c2)
                fail("GGML worker affinity collision",k,m,n);
            std::printf("{\"kind\":\"affinity\",\"width\":%d,\"rows\":%d,\"inputs\":%d,"
                        "\"arm\":\"%s\",\"variant\":%d,\"cpus\":[%d,%d,%d]}\n",
                        k,m,n,packed?"x32":"raw",i,c0,c1,c2);
            std::fflush(stdout);
        }
        compare(static_cast<const float *>(y->data),expected.data()+i*m*n,k,m,n,packed?"x32":"raw");
        return ms;
    }
    void trial(int rounds,int reps) {
        for (bool arm:{false,true}) for (int i=0;i<2;++i) run(arm,i,true);
        std::vector<double> times(reps);
        for (int r=0;r<rounds;++r) {
            for (int pos=0;pos<2;++pos) {
                const bool packed=(r+pos)&1;
                for (int j=0;j<2;++j) run(packed,j);
                for (int j=0;j<reps;++j) times[j]=run(packed,j);
                std::printf("{\"kind\":\"sample\",\"width\":%d,\"rows\":%d,\"inputs\":%d,"
                            "\"round\":%d,\"position\":%d,\"arm\":\"%s\",\"checked_fp32\":%d,"
                            "\"ms\":[",k,m,n,r+1,pos,packed?"x32":"raw",m*n*(reps+2));
                for (int j=0;j<reps;++j) std::printf("%s%.7f",j?",":"",times[j]);
                std::puts("]}");
                std::fflush(stdout);
            }
        }
    }
};
int main(int argc,char **argv) {
    ggml_cpu_init();
    if (!h50::isa()) fail("AVX-512 VNNI required");
    if (argc==1) { guards(); return 0; }
    if (argc!=4) fail("usage: bench [rounds reps max_columns]");
    const int rounds=std::atoi(argv[1]),reps=std::atoi(argv[2]),cols=std::atoi(argv[3]);
    if (rounds<2 || rounds>120 || rounds%2 || reps<2 || reps>256 || reps%2 ||
        (cols!=1 && cols!=2 && cols!=4)) fail("even rounds/reps, columns 1/2/4");
    cpu_set_t set;
    if (sched_getaffinity(0,sizeof(set),&set) || CPU_COUNT(&set)!=3 ||
            !CPU_ISSET(0,&set) || !CPU_ISSET(2,&set) || !CPU_ISSET(4,&set))
        fail("use taskset -c 0,2,4");
    auto cfg=ggml_threadpool_params_default(3);
    cfg.cpumask[0]=cfg.cpumask[2]=cfg.cpumask[4]=true;
    cfg.strict_cpu=true;
    auto pool=ggml_threadpool_new(&cfg);
    if (!pool) fail("pool");
    for (int k:{1024,2880}) {
        for (int m:{k==1024?3072:4096,k==1024?151936:201088}) {
            Matrix a(k,m);
            for (int n=1;n<=cols;n*=2)
                Graph(a,n,pool).trial(rounds,reps);
        }
    }
    ggml_threadpool_free(pool);
}
