// Synthetic page states plus actual three-worker GGML tickets.
// No model file or mapped weights are opened by this test.
#include <raw_ready.hpp>
#include <rows.h>
#include <routes.hpp>
#include <ggml-cpu.h>
#include <atomic>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace {
constexpr size_t stride=4406400,page=4096;
using Counts=std::array<int64_t,32>;
using Ids=std::array<unsigned,4>;
constexpr Ids layouts[]={{0,1,2,3},{3,9,22,31},{3,4,5,31}};
struct Layer {
    const ggml_tensor * ffn_gate_up_exps=nullptr;
    const ggml_tensor * ffn_up_exps=nullptr;
    const ggml_tensor * ffn_gate_exps=nullptr;
    const ggml_tensor * ffn_down_exps=nullptr;
};
using Graph=llmcpu::RawDemand<Layer>;
using Ready=llmcpu::RawReady;
using Mailbox=std::array<unsigned char,8>;
void need(bool ok,int line) {
    if (!ok) { std::fprintf(stderr,"Failed native ready check at line %d\n",line); std::abort(); }
}
#define CHECK(x) need(bool(x),__LINE__)

struct Window { uintptr_t start; size_t bytes,payload; };
enum Damage { none,probe,late_probe,advice,missing,reversed,repeated,oversized };
struct Visit {
    int mode=2;
    Ids ids=layouts[0];
    bool up=false;
    unsigned mask=1;
    Damage damage=none;
    int reject=0;
    bool nested=false;

    // Mask 16 faults the page containing the second expert's first byte.
    // A page which straddles two selected experts invalidates both.
    bool fault(uintptr_t base,uintptr_t key) const {
        if (mask==16) return (base+ids[1]*stride)/page==key;
        for (unsigned i=0;i<4;++i)
            if ((mask&(1u<<i)) && key==(base+ids[i]*stride+stride/2)/page) return true;
        return false;
    }

    bool cold(uintptr_t base,unsigned i) const {
        if (mask!=16) return mask&(1u<<i);
        const uintptr_t a=base+stride*ids[i], edge=(base+ids[1]*stride)/page;
        return a/page<=edge && edge<=(a+stride-1)/page;
    }

    void operator()(const ggml_tensor * t,const int64_t * active,int n,const ggml_tensor * input) const {
        CHECK(n==32);
        const auto base=uintptr_t(t->data);
        ggml_tensor other=*t,down=*t;
        other.data=reinterpret_cast<void *>(base+(1u<<28));
        down.data=reinterpret_cast<void *>(base+(2u<<28));
        std::vector<Layer> layers(24);
        auto & layer=layers[3];
        layer={nullptr,up?t:&other,up?&other:t,&down};
        Graph graph(layers);
        auto & stats=graph.ready;
        stats.mode=unsigned(mode);
        llmcpu::RawRuns runs(active,32);
        for (const auto * w : std::array<const ggml_tensor *,3>{t,&other,&down})
            runs.planes[runs.count++]={uintptr_t(w->data),stride};
        size_t page_size=page;
        switch(reject) {
            case 1: layer.ffn_gate_up_exps=t; break;
            case 2: other.ne[0]--; break;
            case 3: runs.planes[2].stride++; break;
            case 4: runs.planes[2].address=runs.planes[1].address; break;
            case 5: runs.count--; break;
            case 6: page_size=8192; break;
            case 7: layer.ffn_down_exps=&other; break;
            case 8: other.type=GGML_TYPE_Q4_K; break;
            case 9: stats.mode=0; break;
            case 10: input=nullptr; break;
            case 11: runs.experts=31; break;
            case 12: layer.ffn_gate_exps=&down; break;
            case 13: break; // malformed counts
            case 14: runs.active=nullptr; break;
        }
        auto * r=Ready::begin(graph,t,input,runs,page_size);
        if (reject) { CHECK(!r); return; }
        // A scale, another worker count, prompt or reference run still
        // calls the ordinary hint, outside a readiness scope.
        if (!r) return;
        CHECK(!Ready::begin(graph,t,input,runs,page_size));
        std::vector<Window> windows;
        CHECK(runs.each([&](uintptr_t ptr,size_t nbytes) {
            return llmcpu::raw_page_runs(ptr,nbytes,page,[&](uintptr_t a,size_t n,size_t b) {
                windows.push_back({a,n,b});
                return true;
            });
        }));
        CHECK(windows.size()>4);
        if (damage==reversed) std::swap(windows[0],windows[1]);
        if (damage==repeated) windows[1]=windows[0];
        if (damage==oversized) windows[0].payload=windows[0].bytes+1;
        if (damage==missing) windows.resize(1);
        for (size_t i=0;i<windows.size();++i) {
            const auto & w=windows[i];
            unsigned char status[512];
            const size_t pages=(w.bytes+page-1)/page;
            CHECK(pages<=sizeof(status));
            bool warm=true;
            for (size_t j=0;j<pages;++j) {
                const bool absent=fault(base,w.start/page+j);
                status[j]=absent ? 0x80 : 0x81;
                warm&=!absent;
            }
            const bool failed=(damage==probe && !i) || (damage==late_probe && i+1==windows.size());
            r->sample(w.start,w.bytes,w.payload,failed ? nullptr : status,warm);
            if (nested && !i) {
                Mailbox m;
                m.fill(255);
                Ready inner(t,active);
                inner.hint(m.data(),[]{});
                CHECK(m==Mailbox{});
            }
            if (damage==advice && !i) break;
        }
        r->finish(stats,damage!=advice);
        CHECK(stats.routes==1 && stats.errors==unsigned(damage!=none));
        CHECK(stats.warm+stats.cold+stats.mixed+stats.errors==1);
        if (damage!=none) { CHECK(!stats.ready_experts && !stats.reordered); return; }
        unsigned count=0;
        for (unsigned i=0;i<4;++i) count+=!cold(base,i);
        CHECK(stats.ready_experts==count && stats.warm==(count==4) && stats.cold==(count==0));
        CHECK(stats.reordered==(mode==2 && stats.mixed));
    }
};
Visit test;
void hint(const ggml_tensor * t,const int64_t * counts,int n,const ggml_tensor * input) {
    test(t,counts,n,input);
}
std::atomic<int> visits{0},applied{0};
}

extern "C" bool __real_llmcpu_ready_order(const void *,int,const int64_t *,unsigned char *);
extern "C" bool __wrap_llmcpu_ready_order(const void * box,int worker,const int64_t * active,unsigned char * out) {
    ++visits;
    const bool ok=__real_llmcpu_ready_order(box,worker,active,out);
    if (ok) ++applied;
    return ok;
}

namespace {
void selection(const Visit & v,int skew) {
    test=v;
    ggml_tensor t{},x{};
    std::strcpy(t.name,"blk.3.ffn_up_exps.weight");
    t.type=GGML_TYPE_MXFP4;
    t.ne[0]=t.ne[1]=2880;
    t.ne[2]=32; t.ne[3]=1;
    t.nb[2]=stride;
    const uintptr_t base=(uintptr_t(1)<<32)+skew;
    t.data=reinterpret_cast<void *>(base);
    x.type=GGML_TYPE_F32;
    x.ne[0]=2880; x.ne[1]=x.ne[2]=x.ne[3]=1;
    Counts active{};
    for (unsigned i : v.ids) ++active[i];
    if (v.reject==13) active[v.ids[0]]=2;
    Mailbox box;
    box.fill(255);
    llmcpu_ready_hint(&t,active.data(),&x,box.data());
    unsigned n=0;
    for (unsigned i=0;i<4;++i) n+=v.cold(base,i);
    const bool ordered=v.mode==2 && !v.reject && !v.damage && n && n<4;
    CHECK((box!=Mailbox{})==ordered);
    for (int worker=0;worker<3;++worker) {
        unsigned char out[4]={255,255,255,255};
        CHECK(__real_llmcpu_ready_order(box.data(),worker,active.data(),out)==ordered);
        if (!ordered) { CHECK(out[0]==255); continue; }
        auto want=v.ids;
        std::stable_sort(want.begin(),want.end(),[&](unsigned a,unsigned b) {
            const auto pos=[&](unsigned j){ return unsigned(std::find(v.ids.begin(),v.ids.end(),j)-v.ids.begin()); };
            return v.cold(base,pos(a))==(!worker) && v.cold(base,pos(b))==bool(worker);
        });
        CHECK(std::equal(want.begin(),want.end(),out));
        auto bad=box;
        bad[5]=bad[4];
        CHECK(!__real_llmcpu_ready_order(bad.data(),worker,active.data(),out));
        bad=box;
        bad[0]=32;
        CHECK(!__real_llmcpu_ready_order(bad.data(),worker,active.data(),out));
        auto changed=active;
        changed[17]=1;
        CHECK(!__real_llmcpu_ready_order(box.data(),worker,changed.data(),out));
    }
}

// Exercise the generated C hook and the actual MXFP4 computation. Weight
// memory is private. Only four planes need touching. The hint callback
// simulates the page snapshot and never accesses a filesystem mapping.
void graph(int workers,int tokens,bool scaled,bool reference,unsigned mask) {
    constexpr int width=2880;
    auto * ctx=ggml_init({4u<<20,nullptr,true});
    auto * w=ggml_new_tensor_3d(ctx,GGML_TYPE_MXFP4,width,width,32);
    CHECK(w->nb[2]==stride);
    std::strcpy(w->name,"blk.3.ffn_gate_exps.weight");
    std::unique_ptr<unsigned char[]> memory(new unsigned char[32*stride]);
    w->data=memory.get();
    test=Visit{};
    test.mask=mask;
    test.ids=layouts[1];
    for (unsigned e:test.ids) {
        auto * row=memory.get()+e*stride;
        for (size_t i=0;i<stride;i+=17) {
            row[i]=static_cast<unsigned char>(123+(i+e)%5);
            for (int j=1;j<17;++j) row[i+j]=static_cast<unsigned char>(i+7*j+e);
        }
    }
    auto * x=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,width,1,tokens);
    std::vector<float> floats(width*tokens);
    for (int i=0;i<width*tokens;++i) floats[i]=float((i*19)%109-54)/64.f;
    x->data=floats.data();
    auto * ids=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,4,tokens);
    std::vector<int32_t> keys(4*tokens);
    for (int j=0;j<4*tokens;++j) keys[j]=int32_t(test.ids[(j+1)%4]);
    ids->data=keys.data();
    float factor=0.5f;
    auto * scale=scaled ? ggml_new_tensor_1d(ctx,GGML_TYPE_F32,1) : nullptr;
    if (scale) scale->data=&factor;
    auto * out=ggml_mul_mat_id_ext(ctx,w,x,ids,scale,nullptr);
    std::vector<float> y(width*4*tokens),before;
    out->data=y.data();
    CHECK(ggml_nbytes(out)==y.size()*sizeof(float));
    auto * g=ggml_new_graph_custom(ctx,16,false);
    ggml_build_forward_expand(g,out);
    auto plan=ggml_graph_plan(g,workers,nullptr);
    plan.use_ref=reference;
    std::vector<uint8_t> tmp(plan.work_size+64);
    plan.work_data=reinterpret_cast<uint8_t *>((uintptr_t(tmp.data())+63)&~uintptr_t(63));
    const bool eligible=workers==3 && tokens==1 && !scaled && !reference;
    for (bool simulate:{false,true}) {
        llmcpu_set_hint(simulate ? hint : nullptr);
        std::fill(y.begin(),y.end(),simulate ? -77.f : 11.f);
        applied=0;
        visits=0;
        CHECK(ggml_graph_compute(g,&plan)==GGML_STATUS_SUCCESS);
        CHECK(visits==(eligible ? 3 : 0));
        CHECK(applied==(eligible && simulate && mask!=0 && mask!=15 ? 3 : 0));
        if (simulate) CHECK(!std::memcmp(before.data(),y.data(),ggml_nbytes(out)));
        else before=y;
    }
    ggml_free(ctx);
}
}

int main(int argc,char ** argv) {
    if (argc==2) {
        CHECK(llmcpu_ready_mode()==std::atoi(argv[1]));
        return 0;
    }
    CHECK(argc==1 && llmcpu_ready_mode()==2);
    ggml_cpu_init();
    llmcpu_set_hint(hint);
    unsigned combinations=0;
    for (auto layout : layouts) for (int skew:{0,1,896,4095})
        for (bool up:{false,true}) for (unsigned mask=0;mask<=16;++mask) for (int mode:{1,2}) {
            Visit v;
            v.ids=layout; v.mask=mask; v.up=up; v.mode=mode; v.nested=true;
            selection(v,skew);
            ++combinations;
        }
    CHECK(combinations==816);
    for (int j=1;j<=14;++j) {
        Visit v;
        v.reject=j;
        selection(v,4095);
    }
    for (Damage d:{probe,late_probe,advice,missing,reversed,repeated,oversized}) {
        Visit v;
        v.damage=d;
        selection(v,1);
    }
    std::puts("PASS 816 page snapshots, 14 metadata rejections and 7 interrupted or invalid traces");
    for (unsigned mask=0;mask<16;++mask) graph(3,1,false,false,mask);
    graph(1,1,false,false,1);
    graph(4,1,false,false,1);
    graph(3,2,false,false,1);
    graph(3,1,true,false,1);
    graph(3,1,false,true,1);
    std::puts("PASS 21 paired MXFP4 graphs, 14 mixed, three active workers, exact FP32 output");
}
