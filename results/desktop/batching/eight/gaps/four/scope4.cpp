// Dummy context and data owners. scope4.py imports the exact fourgap64 guards.
#include <cassert>
#include <memory>
#include <thread>
#include <vector>
#include <slots.hpp>

struct memory_base { virtual ~memory_base() = default; };
using llama_seq_id = int32_t;
struct llama_ubatch {
    std::shared_ptr<int> data;
    int32_t * seq_id_unq=nullptr;
    int32_t * n_seq_id=nullptr;
    int32_t ** seq_id=nullptr;
    uint32_t n_seqs_unq=0, n_seqs=0, n_seq_tokens=0, n_pos=0, n_tokens=0, b_equal_seqs=0;
    llama_ubatch() = default;
    explicit llama_ubatch(int32_t (&ids)[3]) : data(std::make_shared<int>(1)), seq_id_unq(ids), n_seqs_unq(3) {}
};
struct llama_kv_cache : memory_base {
    struct info {
        uint32_t s0=0,s1=0;
        std::vector<int> strm;
        std::vector<std::vector<uint32_t>> idxs;
    };
    uint32_t pitch=512, logical=256, write=255;
    bool remap=false;
    int get_n_stream() const { return 4; }
    uint32_t get_size() const { return pitch; }
    uint32_t get_n_kv(const info &) const { return logical; }
    info find_slot(const llama_ubatch & u,bool contiguous) const {
        assert(!contiguous && !u.data && u.n_tokens==u.n_seqs && u.n_tokens==u.n_seqs_unq);
        assert(u.n_pos==1 && u.b_equal_seqs && u.n_seq_tokens==1);
        info s;
        for (uint32_t i=0; i<u.n_tokens; ++i) {
            assert(u.n_seq_id[i]==1 && *u.seq_id[i]==u.seq_id_unq[i]);
            const int id=*u.seq_id[i];
            if (!i) s.s0=id;
            s.s1=id;
            s.strm.push_back(remap ? id+1 : id);
            s.idxs.push_back({write});
        }
        return s;
    }
};
struct llama_context {
    int n_seq_max=4, n_ctx_seq=512;
    llama_kv_cache cache;
    const llama_context & get_cparams() const { return *this; }
    const memory_base * get_memory() const { return &cache; }
};
struct token {
    bool has_embd=false, has_state=false, output=true, span=false, attn_scope=false;
    int pos[1]={13}, embd_row=-1, state_row=-1;
    std::vector<int> seq_ids;
    explicit token(int id) : seq_ids{id} {}
};
struct llama_batch_ext {
    std::vector<token> tokens;
    int n_seq_max=4, n_pos_per_embd=1;
    const memory_base * mem=nullptr;
    explicit llama_batch_ext(std::initializer_list<int> ids) {
        for (int id : ids) tokens.emplace_back(id);
    }
};
static constexpr int LLAMA_PROCESS_TYPE_DECODE=1;
static int32_t llama_process(llama_context *, int, llama_batch_ext *);
llmcpu_slots::policy llmcpu_slots::supported(const llama_context *) { return exact; }
bool llmcpu_slots::four_gaps(const llama_context *) { return true; }
#define GGML_ASSERT(expr) assert(expr)
#include <slot_context.inc>

using namespace llmcpu_slots;
static llama_context first, second;
static llama_batch_ext outer{0,1,3}, inner{0,2,3}, dense{0,1,2}, invalid{0,2,2};
static int32_t a[]={0,1,3}, b[]={0,2,3}, c[]={0,1,2};
static llama_ubatch one(a), two(b), contiguous(c), reserve(a);
static bool enabled;

static void check_live(const llama_ubatch & u, bool mapped) {
    auto * plan=gap_rows(u.data.get());
    assert(!gap_rows(nullptr) && !gap_rows(reserve.data.get()));
    assert((plan!=nullptr)==mapped);
    if (plan) {
        const auto * other=u.seq_id_unq==a ? b : a;
        assert(plan->matches(u.seq_id_unq,3) && !plan->matches(other,3));
        assert(!plan->matches(nullptr,3) && !plan->matches(u.seq_id_unq,2));
    }
}

static int32_t llama_process(llama_context * ctx, int mode, llama_batch_ext * batch) {
    const bool mapped=enabled && batch!=&dense;
    const auto & u=batch==&dense ? contiguous : batch==&outer ? one : two;
    auto * other=ctx==&first ? &second : &first;
    assert(mode==LLAMA_PROCESS_TYPE_DECODE && active.owner==ctx && active.count==3);
    assert(sparse_cache(&ctx->cache)==mapped && !sparse_cache(&other->cache) && !sparse_cache(nullptr));
    // A reserve graph may have the same IDs but owns different storage.
    check_live(u,false);
    {
        execution_scope live(ctx,u);
        check_live(u,mapped);
        auto copy=u;
        check_live(copy,mapped);
        if (ctx==&second) {
            assert(!gap_rows(one.data.get()));
            if (batch==&dense) throw 17;
            return -7; // Simulate a failed allocation after graph creation.
        }
        {
            execution_scope unrelated(other,u);
            check_live(u,false);
        }
        check_live(u,mapped);
        if (mapped) {
            std::thread worker([] {
                assert(!active.owner && !sparse_cache(&first.cache));
                check_live(one,false);
            });
            worker.join();
            assert(process(other,&invalid,3)==-1);
            check_live(u,true);
        }
        assert(process(other,&inner,3)==-7);
        check_live(u,mapped);
        try {
            process(other,&dense,3);
            std::abort();
        } catch (int code) {
            assert(code==17);
        }
        check_live(u,mapped);
        assert(active.owner==ctx && sparse_cache(&ctx->cache)==mapped);
    }
    check_live(u,false);
    return 0;
}

// Inspect the arguments of the actual slab code with independent dummy tensor metadata.
constexpr int GGML_TYPE_F16=1;
struct ggml_context { int64_t rows; bool padded,seen=false; };
struct ggml_tensor { int type; int64_t ne[4]; size_t nb[4]; };
static size_t ggml_nbytes(const ggml_tensor * x) {
    size_t n=2;
    for (int i=0; i<4; ++i) n+=size_t(x->ne[i]-1)*x->nb[i];
    return n;
}
static ggml_tensor * ggml_view_3d(ggml_context * ctx,ggml_tensor * x,int64_t d,int64_t h,int64_t rows,
                                  size_t head,size_t width,size_t offset) {
    assert(ctx->padded && ctx->rows==rows && d==x->ne[0] && h==8 && !offset);
    assert(head==2*size_t(d) && width==8*head && size_t(rows)*width==ggml_nbytes(x));
    ctx->seen=true;
    return x;
}
static ggml_tensor * ggml_reshape_4d(ggml_context * ctx,ggml_tensor * x,int64_t d,int64_t h,int64_t rows,int64_t ns) {
    assert(!ctx->padded && ctx->rows==rows && d==x->ne[0] && h==8 && ns==1);
    ctx->seen=true;
    return x;
}
#include <gap_matrix.inc>

static void probes() {
    int selection[]={1,3};
    assert(early_cache(&first,selection,2));
    first.cache.logical=512;
    assert(!early_cache(&first,selection,2));
    first.cache.logical=256;
    first.cache.write=256;
    assert(!early_cache(&first,selection,2));
    first.cache.write=255;
    first.cache.remap=true;
    assert(!early_cache(&first,selection,2));
    first.cache.remap=false;
    for (int pitch : {256,512}) for (int dim : {64,128}) {
        gap_plan p{4,pitch};
        assert(p.push(1) && p.push(3));
        const size_t head=2*size_t(dim);
        ggml_tensor input{1,{dim,8,256,3},{2,head,head*8,head*8*pitch}};
        ggml_context ctx{2*pitch+256,pitch==512};
        assert(slab(&ctx,&input,p)==&input && ctx.seen);
    }
}
int main(int argc, char ** argv) {
    probes();
    inner.mem=dense.mem=invalid.mem=&second.cache;
    outer.mem=&first.cache;
    assert(argc==2);
    enabled=std::strcmp(argv[1],"on")==0;
    assert(allow_gaps()==enabled);
    assert(process(&first,&outer,3)==0);
    assert(!active.owner && !sparse_cache(&first.cache));
    check_live(one,false);
    assert(process(&second,&inner,3)==-7);
    check_live(two,false);
    assert(!active.owner && !sparse_cache(&second.cache));
}
