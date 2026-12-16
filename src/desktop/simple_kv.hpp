#pragma once
#include <array>
#include <cstdint>
#include <vector>

namespace llmcpu {

// The target tokenizes every request. The two Qwen3 files can differ
// in the unused PAD and BOS IDs. No padding or automatic BOS is allowed.
// b13171's general check skips IDs 0-4 and allows unequal vocabulary sizes.
template<class Vocab>
bool simple_vocab(const Vocab & a, const Vocab & b) {
    if (!a.n_tokens() || a.n_tokens()!=b.n_tokens() ||
        a.get_tokenizer_model()!="gpt2" || b.get_tokenizer_model()!="gpt2" ||
        a.get_tokenizer_pre()!="qwen2" || b.get_tokenizer_pre()!="qwen2" ||
        a.get_add_bos() || b.get_add_bos() || a.get_add_eos()!=b.get_add_eos() ||
        a.token_eos()<0 || a.token_eos()!=b.token_eos() || a.token_eot()!=b.token_eot() ||
        a.get_suppress_tokens()!=b.get_suppress_tokens()) return false;
    for (uint32_t i=0;i<a.n_tokens();++i) {
        const auto & x=a.get_token_data(i);
        const auto & y=b.get_token_data(i);
        if (x.text!=y.text || x.attr!=y.attr || a.is_eog(i)!=b.is_eog(i)) return false;
    }
    return a.get_bpe_merges()==b.get_bpe_merges();
}

// Keep at most one draft-simple pass within one slot. A proposal of n
// tokens processed the real anchor and the first n-1 proposed IDs. The
// target still executes every row, including the uncommitted final ID.
struct SimpleKV {
    static constexpr int limit=15;
    int32_t base=-1;
    int width=0;
    bool staged=false;
    std::array<int32_t,limit+1> expected{};

    bool begin(int32_t next,int32_t earlier,int32_t anchor,int n) {
        *this={};
        if (next<=0 || next>INT32_MAX-limit || earlier!=next-1 ||
            anchor<0 || n<1 || n>limit) return false;
        base=next;
        width=n;
        expected[0]=anchor;
        return true;
    }

    bool stage(const std::vector<int32_t> & draft,int32_t latest) {
        if (staged || width<1 || int(draft.size())!=width || latest!=base+width-1) {
            *this={};
            return false;
        }
        for (int i=0;i<width;++i) {
            if (draft[i]<0) { *this={}; return false; }
            expected[i+1]=draft[i];
        }
        staged=true;
        return true;
    }

    // Only a complete, contiguous, unshared text batch may defer the
    // catch-up. The server restores the original draft prefix otherwise.
    template<class Rows>
    bool matches(const Rows & rows) const {
        if (!staged || int(rows.size())!=width+1) return false;
        for (int i=0;i<=width;++i) {
            const auto & r=rows[i];
            if (r.id!=expected[i] || r.pos[0]!=base+i || r.seq_id!=0 || !r.output ||
                !r.seq_ids_extra.empty() || r.embd.data || r.state.data ||
                r.embd_row>=0 || r.state_row>=0 || r.span || r.span_type || r.attn_scope) return false;
        }
        return true;
    }

    // The sampler returns accepted proposals followed by a target ID.
    // Rejecting even the last proposal requires no further draft work.
    int missing(const std::vector<int32_t> & result, bool target_eog=false) const {
        if (!staged || result.empty() || result.back()<0 || int(result.size())>width+1) return -1;
        const int kept=int(result.size())-1;
        for (int i=0;i<kept;++i) if (result[i]!=expected[i+1]) return -1;
        if (kept<width && result.back()==expected[kept+1]) {
            // The sampler stops on a matching nonfinal EOG. That last ID
            // is a target decision. The server drops it from the draft KV.
            // A match on the final proposal still requires a bonus ID.
            if (!target_eog || kept+1==width) return -1;
        }
        return int(kept==width);
    }
};

} // namespace llmcpu
