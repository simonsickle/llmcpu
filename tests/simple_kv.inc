#include "simple_kv.hpp"
#include <string>

static void check_simple_vocab() {
    using Text=std::string;
    struct Vocab {
        struct Row { Text text; int attr=0; };
        std::vector<Row> rows={{Text("A\0B",3)},{"B"},{"C"},{"D"},{"E"},{"<end>",1}};
        int bos=-1, pad=0, eos=5, eog=5;
        bool automatic=false;
        Text pre="qwen2", merge="B C";
        uint32_t n_tokens() const { return uint32_t(rows.size()); }
        Text get_tokenizer_model() const { return "gpt2"; }
        Text get_tokenizer_pre() const { return pre; }
        bool get_add_bos() const { return automatic; }
        bool get_add_eos() const { return false; }
        int token_eos() const { return eos; }
        int token_eot() const { return 5; }
        std::vector<int> get_suppress_tokens() const { return {}; }
        const Row & get_token_data(uint32_t i) const { return rows.at(i); }
        bool is_eog(int i) const { return i==eog; }
        std::vector<Text> get_bpe_merges() const { return {merge}; }
    };
    const Vocab a;
    Vocab b=a;
    b.bos=1;
    b.pad=1;
    if (!llmcpu::simple_vocab(a,b)) std::exit(1);
    auto reject=[&]() {
        if (llmcpu::simple_vocab(a,b)) std::exit(1);
        b=a;
    };
    b.automatic=true; reject();
    b.rows[0].text[2]='C'; reject();
    b.rows[4].attr=1; reject();
    b.rows.push_back({"extra"}); reject();
    b.pre="other"; reject();
    b.eos=0; reject();
    b.eog=0; reject();
    b.merge="B D"; reject();
}

static void check_simple_kv() {
    check_simple_vocab();
    using State=llmcpu::SimpleKV;
    using IDs=std::vector<int32_t>;
    struct Row {
        int32_t id, pos[1], seq_id=0;
        bool output=true;
        IDs seq_ids_extra;
        struct Embedding { const void * data=nullptr; } embd, state;
        int embd_row=-1, state_row=-1, span=0, span_type=0, attn_scope=0;
    };
    State s;
    if (s.begin(8,6,9,1) || s.begin(0,-1,9,1) || s.begin(8,7,-1,1) ||
        s.begin(8,7,9,0) || s.begin(8,7,9,16) ||
        s.begin(INT32_MAX,INT32_MAX-1,9,1)) std::exit(1);
    for (int n=1; n<=State::limit; ++n) {
        const int base=48;
        IDs proposals;
        std::vector<Row> rows(n+1);
        for (int i=0; i<=n; ++i) {
            rows[i].id=100+i;
            rows[i].pos[0]=base+i;
            if (i) proposals.push_back(100+i);
        }
        if (!s.begin(base,base-1,100,n) || s.stage(proposals,base+n) || s.staged ||
            !s.begin(base,base-1,100,n) || s.stage({},base+n-1) ||
            !s.begin(base,base-1,100,n) || !s.stage(proposals,base+n-1) ||
            !s.matches(rows) || s.missing({})!=-1 || s.missing({101})!=-1 ||
            s.missing({99,99})!=-1 || s.missing({-1})!=-1) std::exit(1);
        auto truncated=rows;
        truncated.pop_back();
        if (s.matches(truncated)) std::exit(1);
        for (int k=0;k<=n;++k) {
            auto corrupt=rows;
            ++corrupt[k].id;
            if (s.matches(corrupt)) std::exit(1);
            corrupt=rows;
            ++corrupt[k].pos[0];
            if (s.matches(corrupt)) std::exit(1);
            corrupt=rows;
            corrupt[k].seq_ids_extra.push_back(2);
            if (s.matches(corrupt)) std::exit(1);
            corrupt=rows;
            corrupt[k].embd.data=&s;
            if (s.matches(corrupt)) std::exit(1);
            // Compare the lagging draft cache after each possible target
            // verdict with an ordinary full replay followed by rollback.
            IDs result(proposals.begin(),proposals.begin()+k);
            result.push_back(300);
            const int fill=s.missing(result);
            if (fill!=int(k==n) || s.missing(result,true)!=fill) std::exit(1);
            if (k<n) {
                // A matching EOG can only end a nonfinal verification row.
                IDs stop=result;
                stop.back()=proposals[k];
                if (s.missing(stop)!=-1 || s.missing(stop,true)!=(k+1<n ? 0 : -1)) std::exit(1);
                if (k) {
                    ++stop[k-1];
                    if (s.missing(stop,true)!=-1) std::exit(1);
                }
            }
            IDs ref(base,1);
            ref.push_back(100);
            ref.insert(ref.end(),proposals.begin(),proposals.end());
            auto actual=ref;
            actual.pop_back();
            if (fill) actual.push_back(s.expected[s.width]);
            if (actual.size()<size_t(base+1+k)) std::exit(1);
            actual.resize(base+1+k);
            ref.resize(base+1+k);
            if (ref!=actual) std::exit(1);
        }
        s={};
        if (s.staged || s.matches(rows) || s.missing({100})!=-1) std::exit(1);
    }
    std::puts("Draft-simple prefix and all 135 target verdict lengths passed.");
}
