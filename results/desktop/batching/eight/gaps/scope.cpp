// Dummy context and data owners. scope.py imports the exact guards from gapsafe62.
#include <cassert>
#include <memory>
#include <thread>
#include <vector>
#include <slots.hpp>

struct memory_base { virtual ~memory_base() = default; };
struct llama_kv_cache : memory_base {};
struct llama_context {
    int n_seq_max = 8;
    llama_kv_cache cache;
    const llama_context & get_cparams() const { return *this; }
    const memory_base * get_memory() const { return &cache; }
};
struct token {
    bool has_embd=false, has_state=false, output=true, span=false, attn_scope=false;
    int pos[1]={13};
    std::vector<int> seq_ids;
    explicit token(int id) : seq_ids{id} {}
};
struct llama_batch_ext {
    std::vector<token> tokens;
    explicit llama_batch_ext(std::initializer_list<int> ids) {
        for (int id : ids) tokens.emplace_back(id);
    }
};
struct llama_ubatch {
    std::shared_ptr<int> data = std::make_shared<int>(1);
    const int32_t * seq_id_unq;
    uint32_t n_seqs_unq;
    explicit llama_ubatch(const int32_t (&ids)[3]) : seq_id_unq(ids), n_seqs_unq(3) {}
};

static constexpr int LLAMA_PROCESS_TYPE_DECODE=1;
static int32_t llama_process(llama_context *, int, llama_batch_ext *);
llmcpu_slots::policy llmcpu_slots::supported(const llama_context *) { return pool8; }
#define GGML_ASSERT(expr) assert(expr)
#include <slot_context.inc>

using namespace llmcpu_slots;
static llama_context first, second;
static llama_batch_ext outer{0,3,4}, inner{1,2,7}, dense{2,3,4}, invalid{0,2,2};
static int32_t a[]={0,3,4}, b[]={1,2,7}, c[]={2,3,4};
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

int main(int argc, char ** argv) {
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
