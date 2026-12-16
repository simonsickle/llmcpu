// Model-free check of the generated server and draft-simple code. The sampler
// consumes scripted IDs and both contexts use ordinary vectors as caches.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>
#include "simple_kv.hpp"

using llama_token=int32_t;
using llama_tokens=std::vector<llama_token>;
using IDs=llama_tokens;
constexpr int anchor=100, base=31, eot=151645, eos=151643;
constexpr int SERVER_TASK_TYPE_COMPLETION=1;
static void check(bool ok) {
    if (!ok) throw std::logic_error("Unexpected draft cache, sample or batch");
}

struct llama_context {};
using llama_vocab=llama_context;
struct common_sampler { IDs script, taken; };
static llama_context * llama_get_model(llama_context * ctx) { return ctx; }
static const llama_vocab * llama_model_get_vocab(llama_context * ctx) { return ctx; }
static bool llama_vocab_is_eog(const llama_vocab *, llama_token id) { return id==eot || id==eos; }
static llama_token common_sampler_sample(common_sampler * s, llama_context *, int idx, bool grammar) {
    check(idx==int(s->taken.size())+2 && !grammar);
    return s->script.at(idx-2);
}
static void common_sampler_accept(common_sampler * s, llama_token id, bool generated) {
    check(generated);
    s->taken.push_back(id);
}
#define GGML_ASSERT check
#include "sampler.inc"
#undef GGML_ASSERT

static IDs sample(const IDs & proposal, const IDs & target, int count) {
    common_sampler s{target,{}};
    llama_context ctx;
    std::vector<int> indices;
    for (int i=0;i<=int(proposal.size());++i) indices.push_back(i+2);
    const IDs ids=common_sampler_sample_and_accept_n(&s,&ctx,indices,proposal,false);
    check(ids==s.taken && ids==IDs(target.begin(),target.begin()+count));
    return ids;
}

// Match the server fields read by the opt-in guard.
struct Task {
    int type=SERVER_TASK_TYPE_COMPLETION, n_tokens_shared=0;
    bool parent=false, child=false;
    bool is_parent() const { return parent; }
    bool is_child() const { return child; }
    struct {
        int n_predict=64, n_cmpl=1, n_cache_reuse=0, t_max_predict_ms=0;
        bool cache_prompt=false;
        struct {
            float temp=0;
            bool backend_sampling=false, grammar_lazy=false;
            std::string grammar, json_schema;
        } sampling;
    } params;
};

struct Slot {
    Task settings;
    Task * task=&settings;
    int id=0, sampled=anchor, budget=64, cap=1, clears=0;
    bool allow_simple_pair=true, spec_is_replay=false;
    llmcpu::SimpleKV simple_kv;
    llmcpu::SimpleTail simple_tail;
    IDs spec_prompt, spec_draft;
    struct {
        struct Tokens : IDs {
            int pos_next() const { return int(size()); }
        } tokens;
    } prompt;
    IDs draft;
    Slot() {
        prompt.tokens.assign(base,7);
        draft.assign(base,7);
    }
    int n_remaining() const { return budget; }
    int get_n_draft_max() const { return cap; }
    void prompt_clear() {
        ++clears;
        prompt.tokens.clear();
        draft.clear();
    }
    void reset() {
#include "reset.inc"
    }
};

struct common_batch {
    struct Row { int id, pos; bool output; };
    std::vector<Row> rows;
    void add(int id,int pos,int seq,bool output) {
        check(seq==0);
        rows.push_back({id,pos,output});
    }
};

constexpr int COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE=1;
struct Impl { int type=COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE, n_max=1; };
struct DraftParams { int pos0=base, id_last=anchor; bool drafting=true, result_q=false; };
struct common_speculative {
    Slot * slot;
    Impl impl;
    std::vector<Impl *> impls{&impl};
    std::vector<DraftParams> dparams{DraftParams{}};
    explicit common_speculative(Slot * owner):slot(owner) {}
    int kept=-1, fills=0;
    common_speculative * get() { return this; }
};

static bool common_speculative_process(common_speculative * spec,const common_batch & batch) {
    auto & kv=spec->slot->draft;
    check(batch.rows.size()==1 && !spec->fills);
    const auto & r=batch.rows.front();
    check(r.output && r.pos==int(kv.size()));
    kv.push_back(r.id);
    ++spec->fills;
    return true;
}
static void common_speculative_accept(common_speculative * spec,int seq,size_t kept) {
    check(!seq && spec->kept==-1);
    spec->kept=int(kept);
}
static void accept(Slot & slot,common_speculative & spec,const IDs & accepted,bool use_ckpt_tgt=false) {
    const llama_vocab v{}, * vocab=&v;
#include "server.inc"
}

static void stage(Slot & slot,const IDs & proposal) {
    auto & saved=slot.simple_kv;
    check(saved.begin(base,base-1,anchor,int(proposal.size())));
    slot.draft.push_back(anchor);
    slot.draft.insert(slot.draft.end(),proposal.begin(),proposal.end()-1);
    check(saved.stage(proposal,int(slot.draft.size())-1));
}

// The target always commits the actual anchor and the accepted prefix.
// Only a fully accepted proposal can leave a one-token draft shortfall.
static void commit(Slot & slot,const IDs & ids,bool full,bool defer) {
    common_speculative spec{&slot};
    accept(slot,spec,ids);
    check(!slot.simple_kv.staged && spec.kept==int(ids.size())-1);
    check(spec.fills==int(full && !defer) && (slot.simple_tail.pos>=0)==defer);
    auto & prompt=slot.prompt.tokens;
    prompt.push_back(slot.sampled);
    prompt.insert(prompt.end(),ids.begin(),ids.end()-1);
    slot.sampled=ids.back();
    if (slot.draft.size()>prompt.size()) slot.draft.resize(prompt.size());
    check(slot.draft.size()+defer==prompt.size());
    check(std::equal(slot.draft.begin(),slot.draft.end(),prompt.begin()));
    if (defer) check(slot.simple_tail.valid(prompt,int(prompt.size()),int(slot.draft.size())-1,slot.sampled));
}

static void regression() {
    static_assert(llmcpu::SimpleKV::limit==15);
    int ordinary=0,early=0,last=0;
    for (int n=1;n<=15;++n) {
        IDs proposals;
        for (int i=0;i<n;++i) proposals.push_back(101+i);
        for (int k=0;k<=n;++k) {
            Slot slot;
            slot.allow_simple_pair=false;
            stage(slot,proposals);
            IDs target=proposals;
            target.push_back(300);
            target[k]=400;
            commit(slot,sample(proposals,target,k+1),k==n,false);
            ++ordinary;
            if (k==n) continue;
            // A matching final EOG still requires the target bonus.
            auto stopped=proposals;
            stopped[k]=eot;
            target=stopped;
            target.push_back(300);
            Slot stop;
            stop.allow_simple_pair=false;
            stage(stop,stopped);
            if (k+1==n) {
                check(stop.simple_kv.missing(stopped,true)==-1);
                ++last;
            } else ++early;
            commit(stop,sample(stopped,target,k+1+(k+1==n)),k+1==n,false);
        }
    }
    std::printf("Widths 1-15. Ordinary verdicts %d. Matching nonfinal EOG %d. Final EOG with bonus %d.\n",
                ordinary,early,last);
}

static void boundaries() {
    int cases=0,excluded=0,stops=0;
    for (int budget : {-1,0,2,3,4,48}) for (int cap : {0,1,17}) for (bool hit : {false,true}) {
        Slot slot;
        slot.budget=budget;
        slot.cap=cap;
        stage(slot,{101});
        const bool defer=hit && budget>=4 && cap>0;
        commit(slot,hit ? IDs{101,202} : IDs{203},hit,defer);
        slot.reset();
        check(slot.clears==int(defer) && slot.simple_tail.pos<0);
        ++cases;
    }
    for (int i=0;i<16;++i) {
        Slot slot;
        auto & task=slot.settings;
        auto & p=task.params;
        check(llmcpu::SimpleKV::can_pair(task));
        switch (i) {
            case 0: slot.allow_simple_pair=false; break;
            case 1: task.type=0; break;
            case 2: task.parent=true; break;
            case 3: task.child=true; break;
            case 4: task.n_tokens_shared=1; break;
            case 5: p.n_predict=0; break;
            case 6: p.n_predict=-1; break;
            case 7: p.n_cmpl=2; break;
            case 8: p.cache_prompt=true; break;
            case 9: p.n_cache_reuse=1; break;
            case 10: p.t_max_predict_ms=1; break;
            case 11: p.sampling.temp=1; break;
            case 12: p.sampling.backend_sampling=true; break;
            case 13: p.sampling.grammar="root"; break;
            case 14: p.sampling.grammar_lazy=true; break;
            case 15: p.sampling.json_schema="{}"; break;
        }
        stage(slot,{101});
        commit(slot,{101,202},true,false);
        ++excluded;
    }

    // Match on a stop, stop on a bonus, cancellation or a stop string.
    // Each must clear both the target prefix and the pending draft row.
    for (const IDs & target : {IDs{eot,202}, IDs{101,eos}, IDs{101,202}, IDs{102,203}}) {
        Slot slot;
        const IDs proposal{target.front()};
        stage(slot,proposal);
        commit(slot,sample(proposal,target,2),true,true);
        slot.reset();
        slot.reset();
        check(slot.clears==1 && slot.prompt.tokens.empty() && slot.draft.empty() &&
              slot.simple_tail.pos<0 && !slot.simple_kv.width);
        ++stops;
    }
    std::printf("Budget and context cases %d. Excluded settings %d. Stops or cancellations with pending rows %d.\n",
                cases,excluded,stops);
}

struct Context { int batch=2,ubatch=2,size=2048; };
static int llama_n_batch(const Context * c) { return c->batch; }
static int llama_n_ubatch(const Context * c) { return c->ubatch; }
static int llama_n_ctx_seq(const Context * c) { return c->size; }
struct Config {
    int cache_ram_mib=0;
    std::string slot_save_path;
    struct { struct { int n_max=1; } draft; } speculative;
};

static void setup() {
    for (int i=0;i<=9;++i) {
        Context dft,tgt;
        auto * ctx_dft=&dft;
        auto * ctx_tgt=&tgt;
        Slot slot;
        Config params_base;
        auto & dr=params_base.speculative.draft;
        auto flag=[&](const std::string & name,const std::string & value) {
            check(name=="LLMCPU_SIMPLE_PAIR" && value=="1");
            return i!=1;
        };
        switch (i) {
            case 1: break;
            case 2: dr.n_max=2; break;
            case 3: params_base.cache_ram_mib=1; break;
            case 4: params_base.slot_save_path="test"; break;
            case 5: dft.batch=1; break;
            case 6: dft.ubatch=1; break;
            case 7: tgt.batch=1; break;
            case 8: tgt.ubatch=1; break;
            case 9: dft.size=2047; break;
        }
        slot.allow_simple_pair=false;
#include "setup.inc"
        check(slot.allow_simple_pair==(i==0));
    }
}

static Slot * llama_get_memory(Slot * ctx) { return ctx; }
static int llama_memory_seq_pos_max(Slot * mem,int seq) {
    check(seq==0);
    return int(mem->draft.size())-1;
}
static void begin(Slot & slot) {
    Slot * ctx_dft=&slot;
    const Config params_base;
    const int n_draft_max=slot.get_n_draft_max();
    slot.spec_prompt=slot.prompt.tokens;
    {
#include "begin.inc"
    }
#include "pending.inc"
    check(slot.simple_kv.width==1);
}

static void validate(common_speculative * spec,llama_token tail) {
#include "validate.inc"
}

static void invalid() {
    // Refuse stale draft parameters, including null, shared, probabilistic
    // and incompatible draft implementations. No row may reach the cache.
    for (int i=0;i<8;++i) {
        Slot slot;
        common_speculative spec(&slot);
        validate(&spec,101);
        switch (i) {
            case 0: break;
            case 1: spec.impls.push_back(&spec.impl); break;
            case 2: spec.dparams.emplace_back(); break;
            case 3: spec.impl.type=0; break;
            case 4: spec.impl.n_max=2; break;
            case 5: spec.dparams[0].drafting=false; break;
            case 6: spec.dparams[0].result_q=true; break;
            case 7: spec.dparams[0].pos0=1; break;
        }
        try {
            validate(i ? &spec : nullptr,101);
            check(false);
        } catch (const std::runtime_error & e) {
            check(std::string(e.what())=="Unexpected paired draft configuration");
        }
    }
    for (int i=0;i<7;++i) {
        Slot slot;
        slot.prompt.tokens.insert(slot.prompt.tokens.end(),{anchor,101});
        slot.draft.push_back(anchor);
        slot.simple_tail={base+1,101,202};
        slot.sampled=202;
        switch (i) {
            case 0: slot.draft.pop_back(); break;
            case 1: slot.draft.push_back(101); break;
            case 2: slot.prompt.tokens.back()=102; break;
            case 3: slot.sampled=203; break;
            case 4: slot.prompt.tokens.pop_back(); break;
            case 5: slot.simple_tail.token=-1; break;
            case 6: slot.cap=0; break;
        }
        try {
            begin(slot);
            check(false);
        } catch (const std::runtime_error & e) {
            check(std::string(e.what())==(i==6 ? "Missing paired draft anchor" : "Mismatched paired draft prefix"));
        }
    }
}

static int ordinary=0,paired=0;
static llama_token common_sampler_sample(common_batch * smpl,Slot * ctx,int idx,bool grammar) {
    check(grammar && idx==int(smpl->rows.size())-1 && smpl->rows.at(idx).output);
    return 1200+int(ctx->draft.size());
}

void llmcpu_simple_draft(common_speculative * spec,llama_token tail) {
    validate(spec,tail);
    Slot * ctx_dft=spec->slot;
    auto & dp=spec->dparams[0];
    common_batch batch;
    const int seq_id=0, i=0, i_batch=0;
#include "batch.inc"
    auto & kv=ctx_dft->draft;
    const auto & prefix=ctx_dft->prompt.tokens;
    const bool pair=kv.size()<prefix.size();
    check((tail>=0)==pair && batch.rows.size()==1+size_t(pair));
    if (pair) {
        ++paired;
        check(!batch.rows[0].output && batch.rows[0].id==prefix.back());
    } else ++ordinary;
    check(batch.rows.back().id==ctx_dft->sampled && batch.rows.back().output);
    for (const auto & r : batch.rows) {
        check(r.pos==int(kv.size()));
        kv.push_back(r.id);
    }
    check(kv.size()==prefix.size()+1 && std::equal(prefix.begin(),prefix.end(),kv.begin()));
    auto * smpl=&batch;
#include "row.inc"
    ctx_dft->spec_draft={id_sampled};
}

static void common_speculative_draft(common_speculative * spec) {
    llmcpu_simple_draft(spec,-1);
}

static void dispatch(Slot & owner) {
    Slot * ctx_dft=&owner;
    std::vector<Slot *> drafting{&owner};
    common_speculative spec(&owner);
    spec.dparams[0].pos0=owner.prompt.tokens.pos_next();
    spec.dparams[0].id_last=owner.sampled;
#include "call.inc"
    check(owner.simple_tail.pos<0 && owner.spec_draft.size()==1);
    check(owner.simple_kv.stage(owner.spec_draft,int(owner.draft.size())-1));
}

static void chains() {
    for (int bits=0;bits<64;++bits) {
        Slot slot;
        for (int step=0;step<7;++step) {
            const bool hit=bits&(1<<step);
            begin(slot);
            dispatch(slot);
            const IDs result=sample(slot.spec_draft,{hit ? slot.spec_draft.front() : 400,300+step},1+int(hit));
            commit(slot,result,hit,hit);
            slot.budget-=int(result.size());
            slot.spec_draft.clear();
        }
        slot.reset();
        check(!slot.clears && slot.draft==slot.prompt.tokens);
    }
    std::printf("64 seven-window sequences. Paired calls %d. Ordinary calls %d. Every prefix matches replay.\n",
                paired,ordinary);
}

int main() {
    setup();
    regression();
    boundaries();
    invalid();
    chains();
}
