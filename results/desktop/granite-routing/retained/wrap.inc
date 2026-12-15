#include "gate.hpp"

namespace {
constexpr int workers=3, layers=24, out_width=49155, prefill=128;
constexpr int cpus[workers]={0,2,4};
constexpr int projections=12, fan=8, experts=32, width=512, rows=1024, grain=64;
constexpr int per=rows/grain, strips=projections*fan*per;
std::atomic<int> mode{-1}; // -1 outside the trial, 0 old row dot, 1 retained, 2 checked retained
bool use_repack=false;

struct alignas(64) Counts {
    std::atomic<int> tid{0};
    int products=0, gates=0, taken=0;
    const ggml_tensor * target=nullptr;
    uint16_t seen[projections][fan]{};
};
Counts counters[workers];
Counts & local_counts();
} // namespace

extern "C" decltype(llmcpu_use_pairs) __real_llmcpu_use_pairs;
extern "C" decltype(llmcpu_pairs) __real_llmcpu_pairs;
extern "C" bool __real_llmcpu_direct_experts(ggml_tensor *,int,int,bool);

extern "C" bool __wrap_llmcpu_direct_experts(ggml_tensor * dst,int ith,int nth,bool packed) {
    const bool active=__real_llmcpu_direct_experts(dst,ith,nth,packed);
    if (mode.load(std::memory_order_relaxed)<0) return active;
    auto & c=local_counts();
    c.target=nullptr;
    const auto * w=dst->src[0];
    if (w->type!=GGML_TYPE_Q6_K) return active;
    const auto * x=dst->src[1];
    const auto * ids=dst->src[2];
    require(!active && !packed && nth==workers && w->ne[0]==width && w->ne[1]==rows &&
            w->ne[2]==experts && w->ne[3]==1 && !w->extra && w->data && w->nb[1]==420 &&
            w->nb[2]==420*rows && x->ne[0]==width && x->ne[1]==fan && x->ne[2]==1 &&
            ids->type==GGML_TYPE_I32 && ids->ne[0]==fan && ggml_is_vector(ids) &&
            ids->nb[0]==sizeof(int32_t) && dst->type==GGML_TYPE_F32 && dst->ne[0]==rows &&
            dst->ne[1]==fan && dst->nb[1]==sizeof(float)*rows,"Q6 down projection layout");
    ++c.products;
    c.target=dst;
    return false;
}

extern "C" bool __wrap_llmcpu_use_pairs(ggml_type t,int64_t k,size_t pitch,int64_t m,int64_t n) {
    const bool active=__real_llmcpu_use_pairs(t,k,pitch,m,n);
    const int selected=mode.load(std::memory_order_relaxed);
    if (selected<0 || t!=GGML_TYPE_Q6_K || k!=width || m!=grain || pitch!=420 || n!=1) return active;
    auto & c=local_counts();
    require(c.target && !active && retained::eligible(t,k,pitch,m,n),"unexpected singleton gate");
    ++c.gates;
    return selected!=0;
}

extern "C" void __wrap_llmcpu_pairs(ggml_type t,int64_t k,const char * w,size_t pitch,
                                    int64_t m,const llmcpu_row * v,int n) {
    const int selected=mode.load(std::memory_order_relaxed);
    if (selected<0 || t!=GGML_TYPE_Q6_K || k!=width || m!=grain || pitch!=420 || n!=1)
        return __real_llmcpu_pairs(t,k,w,pitch,m,v,n);
    auto & c=local_counts();
    require(selected>0 && c.target && c.taken<c.gates,"unexpected retained row call");
    if (selected==2) {
        const auto * dst=c.target;
        const auto offset=reinterpret_cast<uintptr_t>(v->output)-reinterpret_cast<uintptr_t>(dst->data);
        require(offset<fan*rows*sizeof(float) && offset%(grain*sizeof(float))==0,"output location");
        const int slot=int(offset/(rows*sizeof(float)));
        const int row=int((offset/sizeof(float))%rows);
        int32_t expert;
        std::memcpy(&expert,static_cast<const char *>(dst->src[2]->data)+slot*sizeof(int32_t),4);
        require(expert>=0 && expert<experts && c.products>=1,"expert number");
        const auto * base=static_cast<const char *>(dst->src[0]->data);
        require(w==base+(expert*rows+row)*pitch,"expert weight address");
        auto & seen=c.seen[(c.products-1)%projections][slot];
        const uint16_t bit=uint16_t(1u<<(row/grain));
        require(!(seen&bit),"ticket repeated on same worker");
        seen|=bit;
    }
    require(retained::compute(t,k,w,pitch,m,v,n),"candidate declined");
    ++c.taken;
}

namespace {
void check_coverage() {
    for (int layer=0;layer<projections;++layer)
        for (int slot=0;slot<fan;++slot) {
            uint16_t total=0;
            for (auto & c:counters) {
                auto & mask=c.seen[layer][slot];
                require(!(total&mask),"workers overlapped");
                total|=mask;
                mask=0;
            }
            require(total==0xffff,"missing output rows");
        }
}
