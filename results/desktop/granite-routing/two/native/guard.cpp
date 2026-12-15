// Direct checks of the candidate GGML entry point with real CPU buffer types.
// No model file is needed. Existing b13171 kernels provide the reference scores.
#include <cstddef>
#include "repack.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "routes.hpp"
#include "rows.h"
#include "cpu.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

extern "C" {
void stock_q8k_quant(const float *,void *,int64_t);
void stock_q4raw(int,float *,size_t,const void *,size_t,const void *,size_t,int);
void stock_q6k(int,float *,size_t,const void *,size_t,const void *,size_t,int);
void stock_q4k(int,float *,size_t,const void *,const void *,int,int);
const ggml_type_traits_cpu * __real_ggml_get_type_traits_cpu(ggml_type);
}

namespace {
constexpr int fan=8, experts=32, pad=17;
int workers=0;
using Route=std::array<int32_t,fan>;
constexpr Route routes[]={
    {0,1,2,3,4,5,6,7},
    {15,14,13,12,11,10,9,8},
    {19,23,21,22,18,16,20,17},
    {24,25,26,27,28,29,30,31},
    {31,0,12,26,5,1,14,8},
    {5,20,31,19,6,18,0,9}
};
constexpr float sentinel=-0x1.21f43ap+91f;
int ncase=0, nvalid=0, nreject=0, nactive=0, nhints=0, npieces=0;
long long nrows=0;
const char * label="initial";
int layout=-1, k, m, route=-1;
thread_local int caller=-1;
thread_local bool observing=false;
thread_local int converted[fan], conversions;
std::atomic<int> observed[2]{};

void check(bool ok,const char *message) {
    if (!ok) {
        std::fprintf(stderr,"Guard failure %s (%s layout=%d K=%d M=%d route=%d caller=%d)\n",
                     message,label,layout,k,m,route,caller);
        std::exit(2);
    }
}

struct Hint {
    const ggml_tensor *w=nullptr,*x=nullptr;
    bool accept=false;
    std::atomic<int> calls{0};
} hint;

// Only the guard executable intercepts the trait lookup. Preserve the
// original quantizer and record its actual source column for each worker.
void record(const float *p,void *out,int64_t width) {
    check(observing && hint.accept && caller>=0 && caller<workers && width==k &&
          out && conversions<fan,"unexpected activation conversion");
    const uintptr_t base=reinterpret_cast<uintptr_t>(hint.x->data);
    const uintptr_t offset=reinterpret_cast<uintptr_t>(p)-base;
    check(offset<ggml_nbytes(hint.x) && !(offset%hint.x->nb[1]),"quantizer input pointer");
    converted[conversions++]=int(offset/hint.x->nb[1]);
    observed[k==512].fetch_add(1,std::memory_order_relaxed);
    __real_ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(p,out,width);
}
} // namespace

extern "C" const ggml_type_traits_cpu * __wrap_ggml_get_type_traits_cpu(ggml_type t) {
    const auto *actual=__real_ggml_get_type_traits_cpu(t);
    if (!observing || t!=GGML_TYPE_Q8_K) return actual;
    static const auto probe=[] {
        auto table=*__real_ggml_get_type_traits_cpu(GGML_TYPE_Q8_K);
        table.from_float=record;
        return table;
    }();
    return &probe;
}

namespace {

void hook(const ggml_tensor *w,const int64_t *counts,int n,const ggml_tensor *x) {
    check(hint.accept && caller==0 && counts && n==experts && hint.w==w && hint.x==x,
          "unexpected hint");
    for (int id=0;id<experts;++id)
        check(counts[id]==std::count(routes[route].begin(),routes[route].end(),id),"wrong hint counts");
    check(hint.calls.fetch_add(1)==0,"duplicate hint");
}

uint32_t rng=0x5b76937b;
uint32_t next_bits() {
    rng^=rng<<13; rng^=rng>>17; rng^=rng<<5;
    return rng;
}

void fill_weights(ggml_tensor *w) {
    const size_t bytes=ggml_nbytes(w), block=ggml_type_size(w->type);
    std::vector<uint8_t> raw(bytes);
    for (size_t i=0;i<bytes;i+=4) {
        const auto bits=next_bits();
        std::memcpy(raw.data()+i,&bits,4);
    }
    for (size_t i=0;i<bytes;i+=block) {
        const uint16_t d=uint16_t(0x0800+next_bits()%0x1400);
        if (w->type==GGML_TYPE_Q4_K) {
            const uint16_t minimum=uint16_t(0x0a00+next_bits()%0x1000);
            std::memcpy(raw.data()+i,&d,2);
            std::memcpy(raw.data()+i+2,&minimum,2);
        } else {
            std::memcpy(raw.data()+i+offsetof(block_q6_K,d),&d,2);
            raw[i+offsetof(block_q6_K,scales)]=0x80;
            raw[i+offsetof(block_q6_K,scales)+1]=0x7f;
        }
    }
    // CPU_REPACK converts the same GGUF bytes to its actual x8 layout here.
    ggml_backend_tensor_set(w,raw.data(),0,bytes);
}

void fill_input(ggml_tensor *x) {
    for (int j=0;j<x->ne[1];++j) {
        auto *p=static_cast<float *>(x->data)+k*j;
        for (int i=0;i<k;++i) p[i]=float(int(next_bits()%2049)-1024)*(1+j)/4096.0f;
        if (route==2) {
            p[0]=(j%2 ? 5.f : -5.f);
            p[4]=-p[0];
        }
        if (route==3) std::fill_n(p,k,0.f);
        if (route==5) std::fill_n(p+256*(j%2),256,-0.f);
    }
}

std::vector<float> reference(const ggml_tensor *w,const ggml_tensor *x,bool packed) {
    std::vector<float> output(m*fan), current(m*fan);
    for (int rank=0;rank<fan;++rank) {
        const auto *src=static_cast<const float *>(x->data)+(rank%x->ne[1])*k;
        alignas(64) block_q8_K act[4]{}, check_act[4]{};
        stock_q8k_quant(src,act,k);
        ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(src,check_act,k);
        check(!std::memcmp(act,check_act,sizeof(act)),"activation quantization");
        const char *weights=static_cast<const char *>(w->data)+routes[route][rank]*w->nb[2];
        float *o=output.data()+rank*m,*c=current.data()+rank*m;
        if (packed) {
            stock_q4k(k,o,m,weights,act,1,m);
            ggml_gemv_q4_K_8x8_q8_K(k,c,m,weights,act,1,m);
        } else {
            const auto stock=w->type==GGML_TYPE_Q6_K ? stock_q6k : stock_q4raw;
            const auto dot=ggml_get_type_traits_cpu(w->type)->vec_dot;
            for (int i=0;i<m;++i) {
                stock(k,o+i,0,weights+i*w->nb[1],0,act,0,1);
                dot(k,c+i,0,weights+i*w->nb[1],0,act,0,1);
            }
        }
    }
    for (float f:output) check(std::isfinite(f) && f!=sentinel,"bad reference");
    check(!std::memcmp(output.data(),current.data(),output.size()*4),"current vs stock dots");
    return output;
}

struct Guard {
    ggml_tensor *w,*x,*ids,*y;
    bool packed;
    std::array<std::vector<int>,4> columns;
    std::vector<float> storage;
    Guard(ggml_tensor *weight,ggml_tensor *input,ggml_tensor *selected,ggml_tensor *result,bool repack)
        :w(weight),x(input),ids(selected),y(result),packed(repack),storage(fan*m+2*pad,sentinel) {
        y->data=storage.data()+pad;
        hint.w=w; hint.x=x;
    }
    void reset(bool active) {
        std::fill(storage.begin(),storage.end(),sentinel);
        hint.accept=active;
        hint.calls.store(0);
    }
    void borders() const {
        for (int i=0;i<pad;++i)
            check(storage[i]==sentinel && storage[storage.size()-1-i]==sentinel,"output guard");
    }
    bool invoke(int ith,int nth,bool repack) {
        caller=ith;
        conversions=0;
        observing=true;
        const bool done=llmcpu_direct_experts(y,ith,nth,repack);
        observing=false;
        if (done) {
            check(hint.accept && nth==workers && ith>=0 && ith<workers,"unexpected worker success");
            check(int(columns[ith].size())==conversions &&
                  std::equal(columns[ith].begin(),columns[ith].end(),converted),
                  "activation conversion count or order");
        } else {
            check(!conversions,"conversion before decline");
        }
        caller=-1;
        return done;
    }
    void reject(const char *name,int nth=workers,bool opposite=false) {
        label=name;
        reset(false);
        for (int i=0;i<nth;++i) {
            check(!invoke(i,nth,packed!=opposite),"unexpected admission");
            ++nreject;
            for (float f:storage) check(f==sentinel,"rejection wrote output");
        }
        check(!hint.calls.load(),"rejected hint");
    }
    template<class T> void bad(T &field,T value,const char *name) {
        const T original=field;
        field=value;
        reject(name);
        field=original;
    }
    void malformed() {
        auto *v=static_cast<int32_t *>(ids->data);
        for (int i=0;i<fan;++i) {
            bad(v[i],int32_t(-1),"missing expert");
            bad(v[i],int32_t(32),"out of range");
            bad(v[i],v[(i+1)%fan],"duplicate");
        }
        bad(v[7],INT32_MIN,"min ID");
        bad(v[7],INT32_MAX,"max ID");
        for (int n:{1,5,6,7,8,9,12,16,24,32,64}) reject("worker count",n);
        label="invalid worker";
        reset(false);
        for (int ith:{-1,workers}) {
            check(!invoke(ith,workers,packed),"invalid worker index");
            for (float f:storage) check(f==sentinel,"worker index wrote output");
            ++nreject;
        }
        reject("layout flag",workers,true);
        for (auto *t:{w,x,ids,y}) bad(t->data,static_cast<void *>(nullptr),"null data");
        bad(w->buffer,static_cast<ggml_backend_buffer_t>(nullptr),"missing buffer");
        if (!packed) bad(w->extra,static_cast<void *>(this),"raw extra");
        bad(w->type,GGML_TYPE_Q5_K,"weight type");
        bad(w->ne[0],int64_t(768),"weight width");
        bad(w->ne[1],int64_t(m-16),"weight rows");
        bad(w->ne[2],int64_t(31),"expert count");
        bad(w->ne[3],int64_t(2),"expert batch");
        for (int j=0;j<3;++j) bad(w->nb[j],w->nb[j]+16,"weight stride");
        bad(ids->type,GGML_TYPE_I16,"ID type");
        bad(ids->ne[0],int64_t(7),"ID count");
        bad(ids->ne[1],int64_t(2),"ID matrix");
        bad(ids->nb[0],size_t(8),"ID stride");
        bad(x->type,GGML_TYPE_F16,"input type");
        bad(x->ne[0],int64_t(k+64),"input width");
        bad(x->ne[1],int64_t(k==1024 ? 8 : 1),"input columns");
        bad(y->type,GGML_TYPE_F16,"output type");
        bad(y->ne[0],int64_t(m-4),"output rows");
        bad(y->ne[1],int64_t(7),"output slots");
        for (auto *t:{x,y}) {
            bad(t->ne[2],int64_t(2),"multiple tokens");
            bad(t->ne[3],int64_t(2),"fourth axis");
            for (int j=0;j<2;++j) bad(t->nb[j],t->nb[j]+4,"matrix stride");
        }
        bad(y->src[3],x,"output scaling");
        llmcpu_set_verify({1,2,15,0,nullptr,nullptr});
        reject("ordered verification");
        const llmcpu_records records{};
        llmcpu_set_verify({0,1,0,0,nullptr,&records});
        reject("prepared records");
        llmcpu_set_verify({});
    }

    void valid() {
        label="valid";
        const auto expected=reference(w,x,packed);
        const auto &r=routes[route];
        // Independent inverse mapping. Count physical IDs below this rank
        // and map every 16-row group to its owning worker.
        const int total=fan*m/16;
        std::vector<int> owner(fan*m);
        for (int slot=0;slot<fan;++slot) {
            const int lower=int(std::count_if(r.begin(),r.end(),[&](int a){return a<r[slot];}));
            for (int i=0;i<m;++i) {
                const int group=lower*(m/16)+i/16;
                owner[slot*m+i]=((group+1)*workers-1)/total;
            }
        }
        int pieces=0;
        for (int ith=0;ith<workers;++ith) {
            auto &cols=columns[ith];
            cols.clear();
            for (int slot=0;slot<fan;++slot) {
                const int first=slot*m;
                const int count=int(std::count(owner.begin()+first,owner.begin()+first+m,ith));
                if (workers!=3) check(count==0 || count==m,"divided whole expert");
                if (count) cols.push_back(slot);
            }
            if (workers!=3) check(int(cols.size())==fan/workers,"whole expert count per worker");
            std::sort(cols.begin(),cols.end(),[&](int a,int b) {return r[a]<r[b];});
            if (x->ne[1]==1) cols.assign(1,0);
        }
        const auto before=observed[k==512].load();
        for (int i=0;i<workers;++i) {
            const int ith=(i+workers-1)%workers;
            reset(true);
            check(invoke(ith,workers,packed),"valid worker declined");
            check(hint.calls.load()==int(ith==0),"worker hint count");
            borders();
            int actual=0;
            for (int j=0;j<fan*m;++j) {
                const bool mine=owner[j]==ith;
                const auto &want=mine ? expected[j] : sentinel;
                check(!std::memcmp(&storage[pad+j],&want,4),"worker row or sentinel mismatch");
                if (mine && (j%m==0 || owner[j-1]!=ith)) ++pieces;
                actual+=storage[pad+j]!=sentinel;
            }
            const int rows=16*(total*(ith+1)/workers-total*ith/workers);
            check(actual==rows,"worker visit count");
            nhints+=hint.calls.load();
        }
        check(pieces==(workers==3 ? 10 : 8),"expert strip total");
        npieces+=pieces;
        // Run all workers on the same output only after validating disjoint ownership.
        reset(true);
        const auto worker=[this](int ith) {check(invoke(ith,workers,packed),"concurrent worker declined");};
        std::array<std::thread,3> threads;
        for (int i=1;i<workers;++i) threads[i-1]=std::thread(worker,i);
        worker(0);
        for (int i=1;i<workers;++i) threads[i-1].join();
        borders();
        check(!std::memcmp(storage.data()+pad,expected.data(),fan*m*4),"concurrent result");
        check(hint.calls.load()==1,"concurrent hint count");
        check(!std::memcmp(ids->data,r.data(),fan*4),"input IDs modified");
        check(observed[k==512].load()-before==2*(k==1024 ? workers : pieces),
              "quantizer total for both passes");
        ++nhints;
        nactive+=workers*2;
        nrows+=fan*m;
        ++nvalid;
    }
};

void matrix(ggml_type type,int width,bool active) {
    k=width;
    m=k==1024 ? 512 : 1024;
    const bool packed=layout==2;
    auto *wc=ggml_init({ggml_tensor_overhead()*2,nullptr,true});
    auto *w=ggml_new_tensor_3d(wc,type,k,m,experts);
    ggml_set_name(w,k==1024 ? "blk.0.ffn_gate_exps.weight" : "blk.0.ffn_down_exps.weight");
    auto buf=ggml_backend_alloc_ctx_tensors_from_buft(wc,packed ? ggml_backend_cpu_repack_buffer_type()
                                                           : ggml_backend_cpu_buffer_type());
    check(buf && w->data && bool(w->extra)==packed,"weight allocation");
    if (active) fill_weights(w);
    auto mapped=layout==1 ? ggml_backend_cpu_buffer_from_ptr(w->data,ggml_nbytes(w)) : nullptr;
    if (layout==1) {
        check(mapped,"mapped allocation");
        w->buffer=mapped;
    }
    const char *tags[]={"CPU","CPU_Mapped","CPU_REPACK"};
    check(!std::strcmp(ggml_backend_buffer_name(w->buffer),tags[layout]),"buffer tag");
    auto *ctx=ggml_init({2u<<20,nullptr,false});
    auto *x=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,k,k==1024 ? 1 : fan);
    auto *ids=ggml_new_tensor_1d(ctx,GGML_TYPE_I32,fan);
    auto *y=ggml_mul_mat_id(ctx,w,x,ids);
    Guard guard(w,x,ids,y,packed);
    for (route=0;route<(active ? int(sizeof routes/sizeof *routes) : 1);++route) {
        std::memcpy(ids->data,routes[route].data(),fan*4);
        fill_input(x);
        if (!active) guard.reject("disabled");
        else {
            if (route==0) guard.malformed();
            guard.valid();
        }
    }
    ++ncase;
    ggml_free(ctx);
    if (mapped) {
        w->buffer=buf;
        ggml_backend_buffer_free(mapped);
    }
    ggml_backend_buffer_free(buf);
    ggml_free(wc);
}
} // namespace

int main(int argc,char **argv) {
    const bool active=argc==2;
    check(active || (argc==3 && !std::strcmp(argv[2],"disabled")),"usage");
    workers=std::atoi(argv[1]);
    check(workers==2 || workers==3 || workers==4,"expected worker count");
    ggml_cpu_init();
    if (active) check(llmcpu_vnni() && llmcpu_avx512(),"required AVX-512 VNNI");
    llmcpu_set_hint(hook);
    for (layout=0;layout<3;++layout) {
        matrix(GGML_TYPE_Q4_K,1024,active);
        matrix(GGML_TYPE_Q4_K,512,active);
        if (layout!=2) matrix(GGML_TYPE_Q6_K,512,active);
    }
    llmcpu_set_hint(nullptr);
    const int pieces=workers==3 ? 10 : 8;
    const int invalid_workers=1+5+6+7+8+9+12+16+24+32+64+2;
    const int expected_rejects=active ? 8*((26+35)*workers+invalid_workers)+6*workers : 8*workers;
    check(nreject==expected_rejects,"rejection count");
    check(ncase==8 && (!active || (nvalid==48 && nrows==319488 && npieces==48*pieces && nhints==96 &&
          observed[0].load()==2*18*workers && observed[1].load()==2*30*pieces)),
          "total coverage");
    std::printf("PASS Granite workers=%d enabled=%d shapes=%d cases=%d scores=%lld pieces=%d positive_workers=%d declined_workers=%d hints=%d gate_calls=%d down_calls=%d\n",
                workers,int(active),ncase,nvalid,nrows,npieces,nactive,nreject,nhints,
                observed[0].load(),observed[1].load());
}
