// Link the real split routine and the ordinary GGML graph builder.
#include "ops.h"
#include "ggml-cpu.h"
#include "ggml-cpu-impl.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <random>
#include <vector>

extern "C" {
bool llmcpu_avx512();
bool llmcpu_use_f32();
bool llmcpu_kv_chunk(const ggml_compute_params *,ggml_tensor *,int64_t,int64_t,float *,int64_t,bool);
}
#include "paired_attention.inc"

static int graph(int columns, int visible, int workers, const char * path) {
    if (columns<1024 || columns>2304 || visible<1024 || visible>columns ||
        (workers<1 || workers>4)) return 2;
    constexpr int d=128, kv=8, heads=16;
    auto * ctx=ggml_init({40u<<20,nullptr,false});
    GGML_ASSERT(ctx);
    auto * q=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,d,1,heads);
    auto * keys=ggml_new_tensor_3d(ctx,GGML_TYPE_F16,d,kv,columns);
    auto * values=ggml_new_tensor_3d(ctx,GGML_TYPE_F16,d,kv,columns);
    auto * mask=ggml_new_tensor_2d(ctx,GGML_TYPE_F16,columns,1);
    std::mt19937 rng(23204);
    auto random_value=[&] { return (int(rng()%2049)-1024)/512.f; };
    for (int i=0;i<d*heads;++i) static_cast<float *>(q->data)[i]=random_value();
    std::array<ggml_fp16_t,1024> samples;
    for (auto & sample : samples) sample=ggml_fp32_to_fp16(random_value());
    for (auto * cache : {keys,values}) {
        auto * data=static_cast<ggml_fp16_t *>(cache->data);
        uint32_t state=rng();
        for (int j=0;j<columns*kv*d;++j) {
            state=1664525u*state+1013904223u;
            data[j]=samples[state>>22];
        }
    }
    for (int i=0;i<columns;++i) {
        const bool hole=i==1023 || i==1025 || i==2047 || i==2049 || (i>=421 && i<493);
        static_cast<ggml_fp16_t *>(mask->data)[i]=ggml_fp32_to_fp16(hole || i>=visible ? -INFINITY : 0.f);
    }
    auto * k=ggml_permute(ctx,keys,0,2,1,3);
    auto * v=ggml_permute(ctx,values,0,2,1,3);
    GGML_ASSERT(k->nb[1]==2048 && v->nb[1]==2048);
    auto * y=ggml_flash_attn_ext(ctx,q,k,v,mask,1.f/std::sqrt(float(d)),0.f,0.f);
    auto * gf=ggml_new_graph_custom(ctx,16,false);
    ggml_build_forward_expand(gf,y);
    // Keep the worker split fixed. GGML's use_ref flag on a full graph
    // would disable the split and change the summation order.
    auto plan=ggml_graph_plan(gf,workers,nullptr);
    GGML_ASSERT(plan.n_threads==workers && plan.work_size && !plan.use_ref);
    std::vector<uint8_t> scratch(plan.work_size+127,0xa5);
    const size_t offset=32+((64-(reinterpret_cast<uintptr_t>(scratch.data()+32)%64))%64);
    plan.work_data=scratch.data()+offset;
    GGML_ASSERT(y->type==GGML_TYPE_F32 && ggml_nelements(y)==heads*d && ggml_is_contiguous(y));
    std::memset(y->data,0xff,ggml_nbytes(y));
    GGML_ASSERT(ggml_graph_compute(gf,&plan)==GGML_STATUS_SUCCESS);
    for (size_t i=0;i<scratch.size();++i)
        if (i<offset || i>=offset+plan.work_size) GGML_ASSERT(scratch[i]==0xa5);
    for (int j=0;j<heads*d;++j) GGML_ASSERT(std::isfinite(static_cast<float *>(y->data)[j]));
    auto * out=std::fopen(path,"wb");
    GGML_ASSERT(out && std::fwrite(y->data,sizeof(float),heads*d,out)==heads*d);
    GGML_ASSERT(!std::fclose(out));
    ggml_free(ctx);
    return 0;
}

int main(int argc, char ** argv) {
    ggml_cpu_init();
    if (argc==6 && !std::strcmp(argv[1],"graph"))
        return graph(std::atoi(argv[2]),std::atoi(argv[3]),std::atoi(argv[4]),argv[5]);
    if (argc!=2) return 2;
    const auto * mode=argv[1];
    if (!std::strcmp(mode,"medium")) check_paired_ranges(false,-1,16,true);
    else if (!std::strcmp(mode,"four")) check_paired_ranges(false,-1,32);
    else if (!std::strcmp(mode,"long")) check_paired_ranges(true);
    else if (std::strlen(mode)==1 && mode[0]>='1' && mode[0]<='3')
        check_paired_ranges(false,mode[0]-'0',16,true);
    else return 2;
}
