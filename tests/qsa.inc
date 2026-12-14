#include "qsa.hpp"

// Compare the actual row-list consumers, including their padding and
// visibility masks. Intermediate scores and permutations need not agree.
static void check_qsa(bool full) {
    using namespace llmcpu::qsa;
    std::mt19937 gen(241030);
    int cases=0, removed=0;
    for (int n : {1,2,7,8,9,31,64,257,511,512,513,1025}) {
        for (int group : {1,8}) {
            const int top=std::min(n,512);
            const int original=group*((top*4+3+255)/256)*256;
            const int span=int(extent(n,top,4,group,3));
            if (span>original || span%256 || span<4*std::min(n,group*top)+3*group) std::exit(2);
            if (!full && n!=31 && n!=513) continue;
            const int tokens=group==1 ? 5 : 11;
            auto * ctx=ggml_init({32u<<20,nullptr,false});
            auto * q=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,128,4,tokens);
            auto * k=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,128,1,n);
            auto * w=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,4,tokens);
            auto * m=ggml_new_tensor_2d(ctx,GGML_TYPE_F16,n,tokens);
            auto * b=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,4,n);
            auto * e=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,3,tokens);
            for (auto * src : {q,k,w}) {
                auto * p=static_cast<float *>(src->data);
                for (int i=0;i<ggml_nelements(src);++i) p[i]=float(int(gen()%127)-63)*.0031f;
                p[0]=0x1p30f;
                p[ggml_nelements(src)-1]=-0x1p30f;
            }
            for (int i=0; i<n*tokens; ++i) {
                // Include ties, fully masked rows and holes.
                static_cast<ggml_fp16_t *>(m->data)[i]=i<n || i%7==1 ? 0xfc00 : i%4 ? 0 : 0xfbff;
            }
            const int cells=n*4+3;
            for (int i=0; i<4*n; ++i) static_cast<int32_t *>(b->data)[i]=i%93==0 ? cells : i;
            for (int i=0; i<3*tokens; ++i) static_cast<int32_t *>(e->data)[i]=i%5 ? 4*n+i%3 : -1;

            struct Result { ggml_tensor * score, * ids, * rows, * mask; ggml_cgraph * graph; };
            auto build=[&](int cols,int mode) {
                auto * score=ggml_lightning_indexer(ctx,q,k,w,m);
                auto * ids=ggml_top_k(ctx,score,top);
                tag(ids,score,mode);
                if ((ids->op_params[0]==full_set)!=(mode>=2 && n==top) ||
                    (score->op_params[0]==mask_only)!=(mode==3 && n==top)) std::exit(2);
                ggml_tensor * args[]={ids,score,b,e};
                auto make=[&](ggml_type type) {
                    const int nr=(tokens+group-1)/group;
                    auto * result=ggml_custom_4d(ctx,type,cols,type==GGML_TYPE_I32 ? nr : nr*group,1,1,
                        args,4,nullptr,GGML_N_TASKS_MAX,const_cast<char *>("ggml_internal_top_k_rows"));
                    result->op_params[GGML_INTERNAL_OP_PARAMS]=cells;
                    result->op_params[GGML_INTERNAL_OP_PARAMS+1]=group;
                    return result;
                };
                auto * graph=ggml_new_graph_custom(ctx,32,false);
                auto * rows=make(GGML_TYPE_I32);
                auto * mask=make(GGML_TYPE_F16);
                ggml_build_forward_expand(graph,rows);
                ggml_build_forward_expand(graph,mask);
                return Result{score,ids,rows,mask,graph};
            };
            auto ref=build(original,0);
            auto fast=build(span,3);
            auto run=[&](const Result & result, int nth) {
                if (ggml_graph_compute_with_ctx(ctx,result.graph,nth)!=GGML_STATUS_SUCCESS) std::exit(2);
            };
            run(ref,1);
            if (n==top) {
                std::vector<float> scratch(n*tokens,-9.f);
                auto target=*fast.score;
                target.data=scratch.data();
                const int start=n>1 ? 1 : 0;
                if (!support(&target,start,n) || (start && scratch[0]!=-9.f)) std::exit(2);
                for (int t=0; t<tokens; ++t) for (int i=start; i<n; ++i) {
                    const int at=t*n+i;
                    if ((scratch[at]>-INFINITY)!=(static_cast<float *>(ref.score->data)[at]>-INFINITY))
                        std::exit(2);
                }
                // A failed guard must leave all destinations for this
                // worker unchanged, even at the last element.
                for (auto * src : {q,k,w}) {
                    auto & last=static_cast<float *>(src->data)[ggml_nelements(src)-1];
                    const float save=last;
                    for (float bad : {0x1.000002p30f,-0x1.000002p30f,INFINITY,-INFINITY,NAN}) {
                        last=bad;
                        std::fill(scratch.begin(),scratch.end(),-9.f);
                        if (support(&target,start,n) ||
                            !std::all_of(scratch.begin(),scratch.end(),[](float v){return v==-9.f;}))
                            std::exit(2);
                    }
                    last=save;
                }
            } else if (support(fast.score,0,n)) std::exit(2);
            for (int workers : {1,3,8}) {
                if (!full && workers!=3) continue;
                run(fast,workers);
                for (auto pair : {std::make_pair(ref.rows,fast.rows),std::make_pair(ref.mask,fast.mask)}) {
                    auto * a=pair.first;
                    auto * c=pair.second;
                    for (int r=0; r<c->ne[1]; ++r) {
                        auto * p=static_cast<const char *>(a->data)+r*a->nb[1];
                        auto * x=static_cast<const char *>(c->data)+r*c->nb[1];
                        if (std::memcmp(p,x,span*a->nb[0])) {
                            std::fprintf(stderr,"QSA list or mask mismatch at %d pools, group %d, row %d\n",n,group,r);
                            std::exit(2);
                        }
                        for (int i=span; i<original; ++i) {
                            if (a->type==GGML_TYPE_I32 ? reinterpret_cast<const int32_t *>(p)[i]!=-1 :
                                                        reinterpret_cast<const ggml_fp16_t *>(p)[i]!=0xfc00)
                                std::exit(2);
                            ++removed;
                        }
                    }
                }
                ++cases;
            }
            if (full && group==8 && (n==64 || n==512 || n==1025)) {
                std::printf("QSA %d pools, %d -> %d padded cells per group\n",n,original,span);
            }
            ggml_free(ctx);
        }
    }
    std::printf("QSA matched %d row-list and mask graphs. Checked %d removed padding entries.\n",cases,removed);
}
