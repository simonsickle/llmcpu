// Compile the real draft controller, server conditions, sampler and cache
// update against scripted token choices and small vectors for KV storage.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
#include "simple_kv.hpp"

#define check(x) do { if (!(x)) throw std::logic_error("Failed: " #x); } while (0)
using llama_token=int32_t;
using llama_tokens=std::vector<llama_token>;
using IDs=llama_tokens;
constexpr int eog=151645, base=27, anchor=100;

// Oracle with an explicit list of verdicts and a real-valued probability.
// Check every possible current history and each possible next observation.
static void verify(const llmcpu::SimpleWindow & w, const int * outcomes, int count) {
    const int n=std::min(count,16);
    const int h=std::accumulate(outcomes+count-n,outcomes+count,0);
    const double p=(h+1.)/(n+2.);
    check(w.seen==n && w.hits==h);
    check(w.choose(-1)==0 && w.choose(0)==0 && w.choose(1)==1 && w.choose(2)==1);
    check(w.choose(3)==(p*p>.5 ? 3 : 1));
}

static void histories() {
    int states=0, outcomes=0;
    for (int n=0;n<=16;++n) for (int mask=0;mask<(1<<n);++mask) {
        llmcpu::SimpleWindow w;
        int bits[19]{};
        for (int i=0;i<n;++i) {
            bits[i]=(mask>>i)&1;
            w.observe(1,bits[i]);
        }
        verify(w,bits,n);
        ++states;
        for (int width : {1,3}) for (int k=0;k<=width;++k) {
            auto next=w;
            next.observe(width,k);
            std::fill_n(bits+n,k,1);
            if (k<width) bits[n+k]=0;
            verify(next,bits,n+k+(k<width));
            ++outcomes;
        }
    }
    std::printf("%d possible verdict histories and %d next outcomes match the independent rule.\n",
                states,outcomes);
}

struct llama_vocab {
    struct Token { std::string text="tok"; int attr=0; } token;
    uint32_t n_tokens() const { return 1; }
    std::string get_tokenizer_model() const { return "gpt2"; }
    std::string get_tokenizer_pre() const { return "qwen2"; }
    bool get_add_bos() const { return false; }
    bool get_add_eos() const { return false; }
    int token_eos() const { return 0; }
    int token_eot() const { return 0; }
    IDs get_suppress_tokens() const { return {}; }
    const Token & get_token_data(uint32_t i) const { check(!i); return token; }
    bool is_eog(uint32_t i) const { return i==0; }
    IDs get_bpe_merges() const { return {}; }
};

struct Model { const char * arch="qwen3"; int size=10; llama_vocab vocab; };
struct llama_context { Model model; IDs kv=IDs(base,5); int first=0; };
static int llama_model_n_params(const Model * m) { return m->size; }
static int llama_model_meta_val_str(const Model * m,const char * key,char * buf,size_t len) {
    check(!std::strcmp(key,"general.architecture"));
    return std::snprintf(buf,len,"%s",m->arch);
}
static const Model * llama_get_model(llama_context * c) { return &c->model; }
static const llama_vocab * llama_model_get_vocab(const Model * m) { return &m->vocab; }
static bool llama_vocab_is_eog(const llama_vocab *,int id) { return id==eog; }

struct common_sampler { IDs script, taken; };
static int common_sampler_sample(common_sampler * s,llama_context *,int i,bool grammar) {
    check(!grammar && i==int(s->taken.size())+2);
    return s->script.at(i-2);
}
static void common_sampler_accept(common_sampler * s,int id,bool generated) {
    check(generated);
    s->taken.push_back(id);
}
#define GGML_ASSERT check
#include "sampler.inc"
#undef GGML_ASSERT

static IDs sample(const IDs & draft,const IDs & target,int length) {
    common_sampler s{target,{}};
    llama_context ctx;
    std::vector<int> positions(draft.size()+1);
    std::iota(positions.begin(),positions.end(),2);
    auto ids=common_sampler_sample_and_accept_n(&s,&ctx,positions,draft,false);
    check(ids==s.taken && ids==IDs(target.begin(),target.begin()+length));
    return ids;
}

struct Row {
    int id, pos[1], seq_id=0;
    bool output=true;
    IDs seq_ids_extra{};
    struct { const void * data=nullptr; } embd{}, state{};
    int embd_row=-1,state_row=-1,span=0,span_type=0,attn_scope=0;
};
struct View { std::vector<Row> tokens; };
struct common_batch {
    int id=-1,pos=-1;
    void add(int token,int position,int seq,bool output) {
        check(!seq && output && id==-1);
        id=token;
        pos=position;
    }
};
struct Spec {
    llama_context draft;
    int kept=-1, fills=0, replays=0;
    bool enabled=true;
    Spec * get() { return this; }
    explicit operator bool() const { return enabled; }
};
static bool common_speculative_process(Spec * s,const common_batch & b) {
    check(b.pos==int(s->draft.kv.size()) && !s->fills);
    ++s->fills;
    s->draft.kv.push_back(b.id);
    return true;
}
static bool common_speculative_process(Spec * s,const View & v) {
    ++s->replays;
    for (auto & row:v.tokens) s->draft.kv.push_back(row.id);
    return true;
}
static void common_speculative_accept(Spec * s,int seq,size_t kept) {
    check(!seq && s->kept==-1);
    s->kept=int(kept);
}
static llama_context * llama_get_memory(llama_context * c) { return c; }
static int llama_memory_seq_pos_min(llama_context * c,int) { return c->first; }
static int llama_memory_seq_pos_max(llama_context * c,int) { return int(c->kv.size())-1; }
static bool llama_memory_seq_rm(llama_context * c,int seq,int start,int end) {
    check(!seq && start>=0 && start<=int(c->kv.size()) && end==-1);
    c->kv.resize(start);
    return true;
}

constexpr int COMMON_SPECULATIVE_TYPE_NONE=0, COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE=1;
constexpr int COMMON_CONTEXT_SEQ_RM_TYPE_PART=1;
struct Config {
    struct {
        struct {
            int n_gpu_layers=0, n_max=3, n_min=1;
            bool probabilistic=false, backend_sampling=false;
            float p_min=0;
        } draft;
        std::vector<int> types{COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE};
        bool synth=false;
        bool has_synth() const { return synth; }
    } speculative;
    int n_parallel=1, n_ctx_checkpoints=0, n_gpu_layers=0;
    bool ctx_shift=false, cache_prompt=false;
};
struct Task {
    struct {
        struct { float temp=0; } sampling;
        bool cache_prompt=false;
    } params;
};
struct Slot {
#include "fields.inc"
    Spec * spec=nullptr;
    int id=0, sampled=anchor;
    Task task_data;
    Task * task=&task_data;
    IDs inp_embd,lora,spec_prompt;
    struct {
        struct {
            IDs ids=IDs(base,5);
            int pos_next() const { return int(ids.size()); }
            IDs get_text_tokens() const { return ids; }
        } tokens;
    } prompt;
    struct { int pos_min=0,pos_max=base-1; } spec_ckpt;
    void reset() {
#include "reset.inc"
    }
};

static void option(const char * name,const char * value) {
    check((value ? setenv(name,value,1) : unsetenv(name))==0);
}

static bool setup(Slot & slot,Spec & spec,int variant) {
    Config params_base;
    int ctx_tgt_seq_rm_type=1, ctx_dft_seq_rm_type=1;
    bool mctx=false;
    llama_context tgt;
    auto * ctx_tgt=&tgt;
    auto * ctx_dft=&spec.draft;
    Model * model_tgt=&tgt.model;
    Model * model_dft=&spec.draft.model;
    model_dft->size=1;
    auto & d=params_base.speculative.draft;
    option("LLMCPU_STOCK","0");
    option("LLMCPU_STABLE","15");
    option("LLMCPU_SIMPLE_REQUIRED","1");
    option("LLMCPU_SIMPLE_KV","1");
    option("LLMCPU_SIMPLE_ADAPT","1");
    switch (variant) {
        case 0: break;
        case 1: model_tgt->arch=model_dft->arch="qwen2"; break;
        case 2: d.n_max=1; break;
        case 3: d.n_max=2; break;
        case 4: d.n_max=4; break;
        case 5: d.n_max=15; break;
        case 6: option("LLMCPU_SIMPLE_ADAPT",nullptr); break;
        case 7: option("LLMCPU_SIMPLE_ADAPT",""); break;
        case 8: option("LLMCPU_SIMPLE_ADAPT","01"); break;
        case 9: option("LLMCPU_SIMPLE_ADAPT"," 1"); break;
        case 10: option("LLMCPU_SIMPLE_ADAPT","0"); break;
        case 11: option("LLMCPU_SIMPLE_ADAPT","2"); break;
        case 12: option("LLMCPU_SIMPLE_REQUIRED",nullptr); break;
        case 13: option("LLMCPU_SIMPLE_KV","0"); break;
        case 14: option("LLMCPU_STOCK","1"); break;
        case 15: option("LLMCPU_STABLE","0"); break;
        case 16: params_base.n_parallel=2; break;
        case 17: params_base.ctx_shift=true; break;
        case 18: params_base.cache_prompt=true; break;
        case 19: params_base.n_ctx_checkpoints=1; break;
        case 20: params_base.n_gpu_layers=1; break;
        case 21: d.n_gpu_layers=1; break;
        case 22: mctx=true; break;
        case 23: spec.enabled=false; break;
        case 24: ctx_dft=ctx_tgt; break;
        case 25: ctx_dft=nullptr; break;
        case 26: model_dft=nullptr; break;
        case 27: params_base.speculative.synth=true; break;
        case 28: ctx_tgt_seq_rm_type=0; break;
        case 29: ctx_dft_seq_rm_type=0; break;
        case 30: d.probabilistic=true; break;
        case 31: d.backend_sampling=true; break;
        case 32: d.p_min=.5f; break;
        case 33: d.n_min=2; break;
        case 34: d.n_max=0; break;
        case 35: d.n_max=16; break;
        case 36: params_base.speculative.types={1,1}; break;
        case 37: params_base.speculative.types={1,2}; break;
        case 38: model_tgt->arch="qwen2"; break;
        case 39: model_dft->arch=model_tgt->arch="qwen4"; break;
        case 40: model_dft->size=model_tgt->size; break;
        case 41: model_dft->vocab.token.attr=2; break;
        default: check(false);
    }
#define SRV_ERR(...) ((void)0)
#include "setup.inc"
#undef SRV_ERR
    return true;
}

static int begin(Slot & slot,Spec & spec,int available) {
    const Config params_base;
    auto * ctx_dft=&spec.draft;
    int n_draft_max=available;
    if (n_draft_max>0) {
#include "begin.inc"
    }
    return n_draft_max;
}

static bool stage(Slot & slot,Spec & spec,const IDs & draft) {
    auto * ctx_dft=&spec.draft;
#include "stage.inc"
    return retain;
}

static void process(Slot & slot,Spec & spec,const View & view) {
    struct { const View & view; } batch{view};
    std::array<Slot,1> slots{slot};
    auto * ctx_dft=&spec.draft;
    bool ok=true;
    auto run=[&]() {
#include "replay.inc"
    };
    run();
    check(ok);
    slot.simple_window=slots.front().simple_window;
    slot.simple_kv=slots.front().simple_kv;
}

static void accept(Slot & slot,Spec & spec,const IDs & accepted,bool use_ckpt_tgt=false) {
    const llama_vocab v{}, * vocab=&v;
#include "server.inc"
}

static View propose(Slot & slot,Spec & spec,const IDs & proposal) {
    auto & kv=spec.draft.kv;
    const int first=int(kv.size());
    check(slot.simple_kv.base==first && slot.simple_kv.width==int(proposal.size()));
    kv.push_back(slot.sampled);
    kv.insert(kv.end(),proposal.begin(),proposal.end()-1);
    check(stage(slot,spec,proposal));
    View v;
    for (int i=0;i<=int(proposal.size());++i)
        v.tokens.push_back(Row{i ? proposal[i-1] : slot.sampled,{first+i}});
    return v;
}

static void controls() {
    for (int i=0;i<42;++i) {
        Slot slot;
        Spec spec;
        check(setup(slot,spec,i)==(i<=12));
        check(slot.simple_adapt==(i<2));
    }
    // A failed begin must leave the ordinary draft limit unchanged.
    for (int i=0;i<13;++i) {
        Slot slot;
        Spec spec;
        slot.allow_simple_kv=slot.simple_adapt=true;
        slot.simple_window.observe(3,3);
        switch (i) {
            case 0: slot.allow_simple_kv=false; break;
            case 1: slot.id=1; break;
            case 2: slot.task->params.sampling.temp=.5f; break;
            case 3: slot.task->params.cache_prompt=true; break;
            case 4: slot.inp_embd={1}; break;
            case 5: slot.lora={1}; break;
            case 6: slot.spec_is_replay=true; break;
            case 7: slot.spec_ckpt.pos_min=1; break;
            case 8: slot.spec_ckpt.pos_max=base-2; break;
            case 9: spec.draft.first=1; break;
            case 10: spec.draft.kv.pop_back(); break;
            case 11: slot.sampled=-1; break;
            case 12: spec.draft.kv.push_back(anchor); break;
        }
        check(begin(slot,spec,7)==7 && !slot.simple_kv.width);
        check(!stage(slot,spec,{101}) && !slot.simple_window.seen);
    }
    Slot slot;
    Spec spec;
    slot.allow_simple_kv=true;
    check(begin(slot,spec,7)==7 && slot.simple_kv.width==3);
    slot.reset();
    slot.simple_adapt=true;
    check(begin(slot,spec,0)==0 && !slot.simple_kv.width);
    slot.simple_window.observe(3,3);
    check(begin(slot,spec,7)==3);
    check(!stage(slot,spec,{101,102}) && !slot.simple_window.seen && !slot.simple_kv.width);
    // An incomplete batch forces a replay and cancels the pending history.
    slot.simple_window.observe(3,3);
    check(begin(slot,spec,7)==3);
    auto v=propose(slot,spec,{101,102,103});
    v.tokens.pop_back();
    process(slot,spec,v);
    check(spec.replays==1 && spec.draft.kv.size()==base+3 && spec.draft.kv[base]==anchor);
    check(!slot.simple_window.seen && !slot.simple_kv.width);
    slot.simple_window.observe(1,1);
    slot.spec_is_replay=true;
    slot.reset();
    check(!slot.spec_is_replay && !slot.simple_window.seen && slot.simple_window.choose(3)==1);
    std::puts("Startup guards, ineligible requests, failed staging, replay and resets passed.");
}

// Simulate the upstream rollback after the generated acceptance hook.
static void commit(Slot & slot,Spec & spec,const IDs & proposal,const IDs & ids) {
    process(slot,spec,propose(slot,spec,proposal));
    check(spec.replays==0 && slot.simple_kv.staged);
    spec.kept=-1;
    spec.fills=0;
    accept(slot,spec,ids);
    check(spec.kept==int(ids.size())-1 && !slot.simple_kv.staged);
    check(spec.fills==int(spec.kept==int(proposal.size())));
    auto & p=slot.prompt.tokens.ids;
    p.push_back(slot.sampled);
    p.insert(p.end(),ids.begin(),ids.end()-1);
    slot.spec_ckpt.pos_max=int(p.size())-1;
    slot.sampled=ids.back();
    check(spec.draft.kv.size()>=p.size());
    spec.draft.kv.resize(p.size());
    check(spec.draft.kv==p);
}

static void boundaries() {
    int ordinary=0, early=0, final=0;
    for (int n=1;n<=15;++n) {
        IDs proposal(n);
        std::iota(proposal.begin(),proposal.end(),101);
        for (int k=0;k<=n;++k) {
            Slot slot;
            Spec spec;
            check(slot.simple_kv.begin(base,base-1,anchor,n));
            IDs target=proposal;
            target.push_back(300);
            target[k]=400;
            commit(slot,spec,proposal,sample(proposal,target,k+1));
            check(!slot.simple_window.seen);
            ++ordinary;
            if (k==n) continue;
            Slot stop;
            Spec second;
            // Exercise the acceptance hook with the active flag on all
            // matching early and final EOG positions of the wider choice.
            stop.simple_adapt=n==3;
            check(stop.simple_kv.begin(base,base-1,anchor,n));
            auto stopped=proposal;
            stopped[k]=eog;
            target=stopped;
            target.push_back(300);
            const bool last=k+1==n;
            commit(stop,second,stopped,sample(stopped,target,k+1+last));
            if (n==3)
                check(stop.simple_window.hits==k+last && stop.simple_window.seen==k+1);
            stop.reset();
            check(!stop.simple_window.seen);
            last ? ++final : ++early;
        }
    }
    std::printf("Widths 1-15. Ordinary verdicts %d. Matching nonfinal EOG %d. Final EOG with bonus %d.\n",
                ordinary,early,final);
}

static void chains() {
    Slot slot;
    slot.allow_simple_kv=slot.simple_adapt=true;
    bool single=false, triple=false;
    for (int seed=0;seed<16;++seed) {
        Spec spec;
        slot.reset();
        slot.prompt.tokens.ids.assign(base,5);
        slot.spec_ckpt.pos_max=base-1;
        slot.sampled=anchor;
        int bits[96]{}, count=0;
        for (int step=0;step<32;++step) {
            const int limit=step==11 ? 1 : step==21 ? 2 : 7;
            verify(slot.simple_window,bits,count);
            const int n=begin(slot,spec,limit);
            check((n==1 || n==3) && n==slot.simple_kv.width && n<=limit);
            if (n==1) single=true; else triple=true;
            int k=std::min(n,(seed*step+seed*seed+step/7)%7);
            IDs proposal(n);
            std::iota(proposal.begin(),proposal.end(),1000+10*step);
            IDs target=proposal;
            target.push_back(300);
            target[k]=400+step;
            commit(slot,spec,proposal,sample(proposal,target,k+1));
            for (int j=0;j<k;++j) bits[count++]=1;
            if (k<n) bits[count++]=0;
            verify(slot.simple_window,bits,count);
        }
    }
    check(single && triple);
    std::puts("16 adaptive requests of 32 windows. Every retained cache prefix matches direct replay.");
}

int main() {
    histories();
    controls();
    boundaries();
    chains();
}
