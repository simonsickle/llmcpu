// Exercise the b13171 verification loop and generated draft-KV acceptance block.
// Stub only the source of sampled IDs, EOG classification and cache storage.
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>
#define llmcpu parent
#include "parent_kv.hpp"
#undef llmcpu
#include "simple_kv.inc"

using llama_token = int32_t;
using llama_tokens = std::vector<llama_token>;
using IDs = llama_tokens;
constexpr int anchor=100, base=31, end_turn=151645, end_text=151643;

static void check(bool condition) {
    if (!condition) throw std::logic_error("Unexpected acceptance or KV state");
}

struct llama_context {};
using llama_vocab = llama_context;
struct common_sampler { IDs scripted, consumed; };
static const llama_context * llama_get_model(llama_context * p) { return p; }
static const llama_vocab * llama_model_get_vocab(const llama_context * p) { return p; }
static bool llama_vocab_is_eog(const llama_vocab *, llama_token id) {
    return id==end_turn || id==end_text;
}
static llama_token common_sampler_sample(common_sampler * s, llama_context *, int index, bool grammar) {
    check(index==int(s->consumed.size())+3 && !grammar);
    return s->scripted.at(index-3);
}
static void common_sampler_accept(common_sampler * s, llama_token id, bool generated) {
    check(generated);
    s->consumed.push_back(id);
}
#define GGML_ASSERT check
#include "sampler.inc"
#undef GGML_ASSERT

static IDs sample(const IDs & draft, const IDs & target, int length) {
    llama_context ctx;
    common_sampler sampler{target,{}};
    std::vector<int> positions;
    for (int i=0;i<=int(draft.size());++i) positions.push_back(i+3);
    auto out=common_sampler_sample_and_accept_n(&sampler,&ctx,positions,draft,false);
    check(out==sampler.consumed && out==IDs(target.begin(),target.begin()+length));
    return out;
}

struct Slot { llmcpu::SimpleKV simple_kv; bool spec_is_replay=false; int id=0; };
struct Cache {
    IDs kv;
    int kept=-1, fills=0;
    Cache * get() { return this; }
};
struct common_batch {
    int id=-1,pos=-1;
    void add(int token, int position, int slot, bool output) {
        check(!slot && output && id==-1);
        id=token;
        pos=position;
    }
};
static bool common_speculative_process(Cache * c, const common_batch & row) {
    check(row.pos==int(c->kv.size()) && c->fills==0);
    c->kv.push_back(row.id);
    ++c->fills;
    return true;
}
static void common_speculative_accept(Cache * c,int slot,size_t kept) {
    check(slot==0 && c->kept==-1);
    c->kept=int(kept);
}
static void accept(Slot & slot, Cache & spec, const IDs & accepted, bool use_ckpt_tgt=false) {
    const llama_vocab v{}, * vocab=&v;
#include "server.inc"
}

template<class T> static T staged(const IDs & proposal) {
    T s;
    check(s.begin(base,base-1,anchor,int(proposal.size())));
    check(s.stage(proposal,base+int(proposal.size())-1));
    return s;
}

static void reject(const IDs & proposal, const IDs & result, bool replay=false, bool checkpoint=false) {
    Slot slot{staged<llmcpu::SimpleKV>(proposal),replay};
    Cache c;
    try {
        accept(slot,c,result,checkpoint);
    } catch (const std::runtime_error & e) {
        check(std::string(e.what())=="Invalid simple draft acceptance" && !c.fills && c.kept==-1);
        return;
    }
    throw std::logic_error("Expected rejection");
}

static void trial(const IDs & proposal, const IDs & target, int length, bool early=false) {
    const IDs result=sample(proposal,target,length);
    const auto old=staged<parent::SimpleKV>(proposal);
    const int fill=int(result.size()==proposal.size()+1);
    check(old.missing(result)==(early ? -1 : fill));
    Slot slot{staged<llmcpu::SimpleKV>(proposal)};
    check(slot.simple_kv.missing(result)==old.missing(result));
    check(slot.simple_kv.missing(result,early)==fill);
    // The draft initially holds the anchor and all but its last guess.
    Cache c;
    c.kv.assign(base,1);
    c.kv.push_back(anchor);
    c.kv.insert(c.kv.end(),proposal.begin(),proposal.end()-1);
    accept(slot,c,result);
    check(!slot.simple_kv.staged && c.kept==length-1 && c.fills==fill);
    // The normal server truncation retains the accepted prefix, excluding
    // the last sampled token. Compare with a direct replay of that prefix.
    IDs expected(base,1);
    expected.push_back(anchor);
    expected.insert(expected.end(),result.begin(),result.end()-1);
    check(c.kv.size()>=expected.size());
    c.kv.resize(base+1+c.kept);
    check(c.kv==expected);
}

int main() {
    check_simple_kv();
    static_assert(llmcpu::SimpleKV::limit==15 && parent::SimpleKV::limit==15);
    int normal=0,early=0,terminal=0,invalid=0,corrupt=0;
    for (int n=1;n<=15;++n) {
        IDs draft;
        for (int j=0;j<n;++j) draft.push_back(101+j);
        for (int k=0;k<=n;++k) {
            IDs target=draft;
            target.push_back(500);
            target[k]=400;
            trial(draft,target,k+1);
            target[k]=end_text;
            trial(draft,target,k+1);
            ++normal;
            if (k==n) break;
            reject(draft,IDs(draft.begin(),draft.begin()+k+1));
            ++invalid;

            auto proposed=draft;
            proposed[k]=end_turn;
            target=proposed;
            target.push_back(500);
            if (k+1<n) {
                trial(proposed,target,k+1,true);
                ++early;
            } else {
                // A matching final EOG still causes one bonus sample.
                trial(proposed,target,n+1);
                reject(proposed,proposed);
                check(staged<llmcpu::SimpleKV>(proposed).missing(proposed,true)==-1);
                ++terminal;
            }
            if (k) {
                IDs broken(proposed.begin(),proposed.begin()+k+1);
                ++broken[k-1];
                reject(proposed,broken);
                ++corrupt;
            }
        }
        reject(draft,{});
        reject(draft,{-1});
        reject(draft,IDs(n+2,100));
        reject(draft,{400},true);
        reject(draft,{400},false,true);
        check(llmcpu::SimpleKV{}.missing({end_turn},true)==-1);
    }
    std::printf("Widths 1-15. Ordinary verdicts %d. Target EOG verdicts %d.\n",normal,normal);
    std::printf("Matched nonfinal EOG rejected by parent and accepted by fix %d.\n",early);
    std::printf("Matched final EOG with bonus accepted %d. Without bonus rejected %d.\n",terminal,terminal);
    std::printf("Rejected truncated non-EOG matches %d, changed prefixes %d, invalid states or rows %d.\n",
                invalid,corrupt,15*6);
}
