// Exercise the guarded raw MUL_MAT_ID path without opening a model.
#include "repack.h"
#include "ggml-cpu.h"
#include "mx_cache.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <thread>
#include <vector>
#include <sys/mman.h>

using Cache=llmcpu::MxCache;
using Tile=llmcpu_mx_slot;
using Matrix=llmcpu_mx_matrix;
using Selection=std::array<int32_t,4>;
constexpr int rows=2880, blocks=90;
static_assert(sizeof(block_mxfp4)==17 && sizeof(block_q8_0)==34);
static_assert(2*72*Tile::bytes==634521600);
constexpr size_t bank=Tile::bytes*32;
static int graphs=0,checked=0,absent=0;

static void require(bool ok,const char * why) {
    if (ok) return;
    std::fprintf(stderr,"FAIL %s\n",why);
    std::exit(1);
}

static uint32_t random_word(uint32_t & x) {
    x^=x<<13; x^=x>>17; x^=x<<5;
    return x;
}

struct Fixture {
    ggml_context * ctx;
    ggml_backend_buffer_t buffer;
    Cache::Weights w{};
    char * base;
    Cache cache;
    explicit Fixture(int limit) {
        // Two distinct read-only banks, reused by the test descriptors.
        // Only the selected raw experts are touched.
        base=static_cast<char *>(mmap(nullptr,2*bank,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0));
        require(base!=MAP_FAILED,"anonymous mapping");
        uint32_t seed=6711;
        for (int a:{0,1}) for (int expert:{0,1,2,3,4,31}) {
            auto * p=reinterpret_cast<block_mxfp4 *>(base+a*bank+expert*Tile::bytes);
            for (int b=0;b<rows*blocks;++b) {
                p[b].e=112+random_word(seed)%15;
                for (int j=0;j<16;j+=4) {
                    const auto v=random_word(seed);
                    std::memcpy(p[b].qs+j,&v,4);
                }
            }
        }
        require(!mprotect(base,2*bank,PROT_READ),"read-only mapping");
        buffer=ggml_backend_cpu_buffer_from_ptr(base,2*bank);
        require(buffer!=nullptr,"CPU_Mapped");
        ctx=ggml_init({128*ggml_tensor_overhead(),nullptr,true});
        for (int i=0;i<Cache::matrices;++i) {
            w[i]=ggml_new_tensor_3d(ctx,GGML_TYPE_MXFP4,rows,rows,32);
            require(ggml_backend_tensor_alloc(buffer,w[i],base+(i%2)*bank)==GGML_STATUS_SUCCESS,"tensor");
        }
        require(!cache.prepare(w,base,2*bank),"unmarked weight usage");
        ggml_backend_buffer_set_usage(buffer,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        require(!cache.prepare(w,base,2*bank-1),"short mapping");
        auto bad=w;
        bad.back()=w.front();
        require(!cache.prepare(bad,base,2*bank),"duplicate descriptor");
        w.back()->extra=this;
        require(!cache.prepare(w,base,2*bank),"foreign attachment");
        w.back()->extra=nullptr;
        for (auto * t:w) require(!t->extra,"partial publication");
        require(cache.prepare(w,base,2*bank)==(limit!=0),"dispatch gates");
        require(!cache.prepare(w,base,2*bank),"duplicate prepare");
        for (auto * t:w) {
            auto * m=static_cast<Matrix *>(t->extra);
            require(bool(m)==bool(limit),"binding");
            if (!limit) continue;
            require(m->owner==t && m->limit==limit && m->published.load()==0 &&
                    m->threshold==4 && m->slot[0].audit,"matrix state");
            for (int j=0;j<limit;++j) {
                require(uintptr_t(m->slot[j].tiles)%64==0,"tile alignment");
                for (auto & s:m->slot[j].state) require(!s.load(),"early conversion");
            }
        }
    }
    ~Fixture() {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        munmap(base,2*bank);
    }
};

static void run(ggml_tensor * w,int workers,ggml_threadpool_t pool,int slots,
                int tokens,const Selection & chosen,bool reference=false) {
    auto * ctx=ggml_init({8u<<20,nullptr,false});
    auto * x=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,rows,slots,tokens);
    auto * ids=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,4,tokens);
    auto * dst=ggml_mul_mat_id(ctx,w,x,ids);
    auto * p=static_cast<float *>(x->data);
    uint32_t seed=12823+graphs*799;
    for (int i=0;i<tokens*slots*rows;++i) p[i]=float(int(random_word(seed)%8193)-4096)/4096.f;
    auto * route=static_cast<int32_t *>(ids->data);
    for (int t=0;t<tokens;++t) for (int s=0;s<4;++s) route[t*4+s]=chosen[(s+t)%4];
    auto * m=static_cast<Matrix *>(w->extra);
    auto * audit=m ? m->slot[0].audit : nullptr;
    const uint64_t prev=audit ? audit->observed.load() : 0;
    const uint64_t built=audit ? audit->built.load() : 0;
    const uint64_t served=audit ? audit->served.load() : 0;
    const int published=m ? m->published.load() : 0;
    require(llmcpu_mx_cache_lookup(dst)==(tokens==1 ? m : nullptr),"graph predicate");
    if (m && tokens==1) {
        dst->src[3]=x;
        require(!llmcpu_mx_cache_lookup(dst),"scale");
        dst->src[3]=nullptr;
        ids->ne[0]=3;
        require(!llmcpu_mx_cache_lookup(dst),"fan");
        ids->ne[0]=4;
        auto foreign=*w;
        dst->src[0]=&foreign;
        require(!llmcpu_mx_cache_lookup(dst),"descriptor identity");
        dst->src[0]=w;
        void * src=w->data;
        w->data=static_cast<char *>(src)+16;
        require(!llmcpu_mx_cache_lookup(dst),"weight identity");
        w->data=src;
    }
    auto * graph=ggml_new_graph_custom(ctx,16,false);
    ggml_build_forward_expand(graph,dst);
    auto plan=ggml_graph_plan(graph,workers,pool);
    require(plan.n_threads==workers,"pool");
    plan.use_ref=reference;
    std::vector<unsigned char> work(plan.work_size);
    plan.work_data=work.data();
    std::memset(dst->data,0xa5,ggml_nbytes(dst));
    require(ggml_graph_compute(graph,&plan)==GGML_STATUS_SUCCESS,"graph");
    ++graphs;
    if (m) {
        const bool eligible=tokens==1 && !reference;
        const int now=m->published.load();
        require(audit->observed.load()==prev+eligible,"admission scope");
        int hits=0;
        for (int i=0;i<published && eligible;++i)
            hits+=std::count(chosen.begin(),chosen.end(),m->slot[i].expert)==1;
        require(audit->built.load()==built+(now-published)*Tile::chunks,"build count");
        require(audit->served.load()==served+hits*Tile::chunks,"reuse count");
    }
    const auto quant=ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
    const auto dot=ggml_get_type_traits_cpu(GGML_TYPE_MXFP4)->vec_dot;
    for (int t=0;t<tokens;++t) for (int s=0;s<4;++s) {
        const int id=route[t*4+s];
        if (id<0) ++absent;
        alignas(64) block_q8_0 q[blocks];
        quant(p+(t*slots+s%slots)*rows,q,rows);
        const auto * result=static_cast<const float *>(dst->data)+(t*4+s)*rows;
        for (int r=0;r<rows;++r) {
            float want=0;
            if (id>=0) {
                const auto * raw=static_cast<const char *>(w->data)+id*Tile::bytes+r*Tile::stride;
                dot(rows,&want,0,raw,0,q,0,1);
            }
            ++checked;
            if (std::memcmp(result+r,&want,sizeof(float))) {
                std::fprintf(stderr,"graph=%d slots=%d t=%d expert=%d row=%d got=%a want=%a\n",
                             graphs,slots,t,id,r,result[r],want);
                require(false,"raw score");
            }
        }
    }
    ggml_free(ctx);
}

static void concurrent(ggml_tensor * w) {
    auto * m=static_cast<Matrix *>(w->extra);
    auto & slot=m->slot[0];
    auto * audit=slot.audit;
    const auto prev=audit->built.load();
    int64_t counts[32]{};
    counts[0]=1;
    require(!m->writer.test_and_set(std::memory_order_acquire),"fresh lock");
    llmcpu_mx_cache_observe(m,counts);
    require(!m->score[0],"writer fallback");
    m->writer.clear(std::memory_order_release);
    for (int i=0;i<4;++i) llmcpu_mx_cache_observe(m,counts);
    require(m->published.load()==1 && slot.expert==0,"admission");
    const auto * raw=static_cast<const char *>(w->data);
    alignas(64) block_q8_0 bad[blocks]{};
    bad[blocks-1].qs[31]=-128;
    require(!llmcpu_mx_cache_begin(m,0,reinterpret_cast<const char *>(bad)),"-128");
    bad[blocks-1].qs[31]=0;
    bad[0].d=0x7c00;
    require(!llmcpu_mx_cache_begin(m,0,reinterpret_cast<const char *>(bad)),"nonfinite");
    bad[0].d=0;
    float untouched[rows];
    std::fill_n(untouched,rows,11.f);
    auto * handle=llmcpu_mx_cache_begin(m,0,reinterpret_cast<const char *>(bad));
    require(handle==&slot,"finite");
    require(!llmcpu_mx_cache_ticket(handle,raw,untouched,1,65) &&
            !llmcpu_mx_cache_ticket(handle,raw,untouched,0,32) &&
            !llmcpu_mx_cache_ticket(handle,raw,untouched,rows,rows+64),"boundaries");
    slot.state[0].store(1);
    require(!llmcpu_mx_cache_ticket(handle,raw,untouched,0,64),"writer already active");
    for (float y:untouched) require(y==11.f,"declined store");
    slot.state[0].store(0);
    auto dot=ggml_get_type_traits_cpu(GGML_TYPE_MXFP4)->vec_dot;
    auto quant=ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
    std::atomic<int> ready{0};
    std::array<std::thread,3> peers;
    for (int i=0;i<3;++i) peers[i]=std::thread([&,i]{
        float input[rows],output[rows];
        uint32_t seed=888+13*i;
        for (float & x:input) x=float(int(random_word(seed)%1024)-512)/512.f;
        alignas(64) block_q8_0 q[blocks];
        quant(input,q,rows);
        auto * h=llmcpu_mx_cache_begin(m,0,reinterpret_cast<const char *>(q));
        require(h==&slot,"thread panel");
        ready.fetch_add(1);
        while (ready.load()<3) std::this_thread::yield();
        for (int j=0;j<Tile::chunks;++j) {
            const int start=((j+i*15)%Tile::chunks)*64;
            if (!llmcpu_mx_cache_ticket(h,raw,output,start,start+64)) {
                for (int r=start;r<start+64;++r) dot(rows,output+r,0,raw+r*Tile::stride,0,q,0,1);
                h=llmcpu_mx_cache_begin(m,0,reinterpret_cast<const char *>(q));
                require(h==&slot,"reinitialize panel");
            }
        }
        for (int r=0;r<rows;++r) {
            float expected;
            dot(rows,&expected,0,raw+r*Tile::stride,0,q,0,1);
            require(!std::memcmp(output+r,&expected,sizeof(float)),"concurrent scores");
        }
    });
    for (auto & peer:peers) peer.join();
    require(audit->built.load()==prev+Tile::chunks,"duplicate conversion");
    for (auto & state:slot.state) require(state.load()==2,"unpublished ticket");
    checked+=3*rows;
}

int main(int argc,char ** argv) {
    require(argc==2,"expected slot count");
    int limit=std::atoi(argv[1]);
    require(limit>=0 && limit<=2,"expected slot count");
    ggml_cpu_init();
    Fixture fixture(limit);
    int idx=0;
    for (int n:{1,3}) {
        auto cfg=ggml_threadpool_params_default(n);
        cfg.cpumask[0]=true;
        if (n==3) cfg.cpumask[2]=cfg.cpumask[4]=true;
        cfg.strict_cpu=true;
        auto pool=ggml_threadpool_new(&cfg);
        require(pool,"threadpool");
        for (int slots:{1,4}) {
            auto * w=fixture.w[idx++];
            run(w,n,pool,slots,1,{1,2,3,4});
            if (!limit) continue;
            auto * m=static_cast<Matrix *>(w->extra);
            run(w,n,pool,slots,slots==4 && n==3 ? 32 : 2,{0,31,1,2});
            run(w,n,pool,slots,1,{0,31,1,2});
            run(w,n,pool,slots,1,{3,0,31,4});
            run(w,n,pool,slots,1,{31,3,0,4});
            require(!m->published.load(),"premature promotion");
            run(w,n,pool,slots,1,{2,1,31,0});
            require(m->published.load()==limit && m->slot[0].expert==0 &&
                    (limit==1 || m->slot[1].expert==31),"promotion order");
            run(w,n,pool,slots,1,{31,-1,0,1});
            run(w,n,pool,slots,1,{0,31,2,3},true);
            run(w,n,pool,slots,1,{0,0,31,2});
            run(w,n,pool,slots,2,{3,4,0,31});
            run(w,n,pool,slots,1,{31,2,3,0});
            require(m->published.load()==limit && m->slot[0].expert==0,"eviction");
        }
        ggml_threadpool_free(pool);
    }
    if (limit) {
        require(absent==4,"inactive route");
        concurrent(fixture.w[4]);
    }
    std::printf("PASS slots=%d graphs=%d checked=%d inactive=%d\n",limit,graphs,checked,absent);
}
