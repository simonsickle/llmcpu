// The ordinary graph still owns the selected IDs, router weights and
// ordered sum. Fuse only a complete, unobserved singleton SwiGLU subgraph.
#include "ggml-cpu-impl.h"
#include "vec.h"

#ifdef LLMCPU_TEST_GRANITE_PIPE
extern "C" void llmcpu_test_granite_hidden(int worker, int rank, int expert,
        const void * input, const float * gate, const float * up,
        const float * activation, const void * hidden, const float * out);
#endif

extern "C" bool llmcpu_granite_pipe(const ggml_cgraph * graph, int first,
                                     const ggml_compute_params * params) {
    static const bool opted_in=[] {
        auto value=[](const char *key,const char *want) {
            const auto *s=std::getenv(key);
            return s && !std::strcmp(s,want);
        };
        return value("LLMCPU_GRANITE_PIPE","1") && value("LLMCPU_GRANITE_ROWS","1") &&
               value("LLMCPU_STOCK","0") && llmcpu_avx512() && llmcpu_vnni() &&
               !std::getenv("LLMCPU_NO_PAIRS") && !std::getenv("LLMCPU_DIRECT_Q4") &&
               !std::getenv("LLMCPU_DIRECT_RAW");
    }();
    if (!opted_in || !params || params->use_ref ||
        (params->nth!=2 && params->nth!=4) || params->ith<0 || params->ith>=params->nth ||
        !graph || !graph->nodes || !graph->use_counts || !graph->visited_hash_set.used ||
        graph->grads || first<0 || first>graph->n_nodes-4 || verifying.flags || verifying.records ||
        hint_fn.load(std::memory_order_acquire)) return false;
#ifdef __linux__
    if (llmcpu_after_hint()) return false;
#endif
    // Subgraph validation checks all compute flags, outside consumers,
    // observed outputs and views. The only externally visible result is down.
    constexpr ggml_op ops[]={GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU, GGML_OP_MUL_MAT_ID};
    const int last=first+3;
    if (!ggml_can_fuse_subgraph(graph,first,4,ops,&last,1)) return false;
    auto **nodes=graph->nodes+first;
    const auto *act=nodes[2];
    const auto *g=act->src[0], *u=act->src[1];
    auto *out=nodes[3];
    if (!g || !u || g==u || !((g==nodes[0] && u==nodes[1]) || (u==nodes[0] && g==nodes[1])) ||
        ggml_get_glu_op(act)!=GGML_GLU_OP_SWIGLU || act->op_params[1] || act->src[2] ||
        out->src[1]!=act) return false;
    const auto *x=g->src[1], *ids=g->src[2];
    const auto *gate=g->src[0], *up=u->src[0], *down=out->src[0];
    constexpr int width=1024, hidden=512, fan=8, experts=32;
    const auto f32=[](const ggml_tensor *t,int k,int n) {
        return t && t->type==GGML_TYPE_F32 && t->data && !t->extra &&
               t->ne[0]==k && t->ne[1]==n && t->ne[2]==1 && t->ne[3]==1 &&
               t->nb[0]==sizeof(float) && t->nb[1]==sizeof(float)*k;
    };
    if (!f32(x,width,1) || u->src[1]!=x || !ids || ids->type!=GGML_TYPE_I32 ||
        !ids->data || ids->extra || ids->ne[0]!=fan || !ggml_is_vector(ids) || ids->nb[0]!=4 ||
        u->src[2]!=ids || out->src[2]!=ids || !f32(g,hidden,fan) ||
        !f32(u,hidden,fan) || !f32(act,hidden,fan) || !f32(out,width,fan) ||
        g->view_src || u->view_src || act->view_src || out->view_src) return false;
    const auto plain=[](const ggml_tensor *t) {
        for (int i=3;i<GGML_MAX_SRC;++i) if (t->src[i]) return false;
        for (int32_t value:t->op_params) if (value) return false;
        return true;
    };
    if (!plain(g) || !plain(u) || !plain(out)) return false;

    const auto mapped=[](const ggml_tensor *w,int k,int rows,bool allow6) {
        if (!w || !w->data || !w->buffer || w->extra || w->view_src || w->op!=GGML_OP_NONE ||
            (w->type!=GGML_TYPE_Q4_K && !(allow6 && w->type==GGML_TYPE_Q6_K)) ||
            w->ne[0]!=k || w->ne[1]!=rows || w->ne[2]!=experts || w->ne[3]!=1 ||
            w->nb[0]!=ggml_type_size(w->type) || w->nb[1]!=ggml_row_size(w->type,k) ||
            w->nb[2]!=w->nb[1]*size_t(rows) ||
            std::strcmp(ggml_backend_buffer_name(w->buffer),"CPU_Mapped")) return false;
        return w->type==GGML_TYPE_Q6_K || llmcpu_use_pairs(w->type,k,w->nb[1],rows,1);
    };
    if (!mapped(gate,width,hidden,false) || !mapped(up,width,hidden,false) ||
        !mapped(down,hidden,width,true)) return false;
    // The allocator may recycle a no-longer-used graph input for down.
    // Avoid crossing such a lifetime boundary without the original barriers.
    const auto overlaps=[&](const ggml_tensor *t) {
        const auto a=reinterpret_cast<uintptr_t>(out->data), b=reinterpret_cast<uintptr_t>(t->data);
        return a<=b ? b-a<ggml_nbytes(out) : a-b<ggml_nbytes(t);
    };
    if (overlaps(x) || overlaps(ids) || overlaps(gate) || overlaps(up) || overlaps(down)) return false;

    // All workers validate the complete ID set and derive the same physical
    // order before writing. Scatter by the original router rank.
    struct Selection { int id,rank; };
    Selection order[fan];
    uint32_t selected=0;
    for (int rank=0;rank<fan;++rank) {
        int32_t id;
        std::memcpy(&id,static_cast<const char *>(ids->data)+4*rank,sizeof(id));
        if (id<0 || id>=experts || (selected&(1u<<id))) return false;
        selected|=1u<<id;
        int pos=rank;
        while (pos && order[pos-1].id>id) {
            order[pos]=order[pos-1];
            --pos;
        }
        order[pos]={id,rank};
    }
    if (params->ith==0) {
        static const bool trace=std::getenv("LLMCPU_TRACE")!=nullptr;
        if (trace) std::fprintf(stderr,"llmcpu Granite mapped pipeline AVX-512 VNNI %d %s %s\n",
                params->nth,ggml_type_name(down->type),down->name);
    }

    const auto quantize=ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float;
    const auto dot6=ggml_get_type_traits_cpu(GGML_TYPE_Q6_K)->vec_dot;
    alignas(64) char input[4*sizeof(block_q8_K)]{}, mid[2*sizeof(block_q8_K)]{};
    alignas(64) float gate_row[hidden], up_row[hidden], activated[hidden];
    quantize(static_cast<const float *>(x->data),input,width);
    const int count=fan/params->nth;
    for (int i=count*params->ith;i<count*(params->ith+1);++i) {
        const auto project=[&](const ggml_tensor *w,const char *panel,float *dst) {
            const auto *weights=static_cast<const char *>(w->data)+order[i].id*w->nb[2];
            if (w->type==GGML_TYPE_Q6_K) {
                for (int j=0;j<width;++j)
                    dot6(hidden,dst+j,0,weights+j*w->nb[1],0,panel,0,1);
            } else {
                const llmcpu_row v{panel,dst};
                llmcpu_pairs(w->type,w->ne[0],weights,w->nb[1],w->ne[1],&v,1);
            }
        };
        project(gate,input,gate_row);
        project(up,input,up_row);
        ggml_vec_swiglu_f32(hidden,activated,gate_row,up_row);
        // Q8_K leaves bsums untouched on zero blocks. Reuse the same
        // zero-initialized scratch in the same expert order as granite_rows.
        quantize(activated,mid,hidden);
        auto *dst=static_cast<float *>(out->data)+order[i].rank*width;
        project(down,mid,dst);
#ifdef LLMCPU_TEST_GRANITE_PIPE
        llmcpu_test_granite_hidden(params->ith,order[i].rank,order[i].id,input,
                                  gate_row,up_row,activated,mid,dst);
#endif
    }
    return true;
}
