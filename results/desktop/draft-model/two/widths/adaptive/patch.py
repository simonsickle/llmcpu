"""Generate the one-or-three-token Qwen draft policy and its native checks."""
from argparse import ArgumentParser
from difflib import unified_diff
from pathlib import Path


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError("Expected one occurrence of "+old)
    return text.replace(old,new)


WINDOW = r'''// Per-request evidence for a single Qwen draft. Relative expected progress
// with three guesses instead of one is (1+p+p^2+p^3)/(1+p) = 1+p^2.
// The wider check must repay an estimated 1.5 times the cost of one.
struct SimpleWindow {
    uint16_t recent=0;
    int hits=0, seen=0;

    int choose(int available) const {
        if (available<=0) return 0;
        // A uniform prior gives p=(hits+1)/(seen+2). Require p^2 > 1/2.
        const int h=hits+1, n=seen+2;
        return available>=3 && 2*h*h>n*n ? 3 : 1;
    }

    void observe(int width, int kept) {
        if ((width!=1 && width!=3) || kept<0 || kept>width) return;
        // Only the accepted prefix and first mismatch were observed.
        // Drop the oldest bit on each shift and retain at most 16 verdicts.
        for (int i=0; i<width && i<=kept; ++i) {
            const int hit=int(i<kept);
            hits+=hit-(recent>>15);
            recent=uint16_t((recent<<1)|hit);
            if (seen<16) ++seen;
        }
    }
};

'''


def state(text):
    anchor="// Keep at most one draft-simple pass within one slot."
    return once(text,anchor,WINDOW+anchor)


def server(text):
    text=once(text,"    llmcpu::SimpleKV simple_kv;",'''    llmcpu::SimpleKV simple_kv;
    bool simple_adapt = false;
    llmcpu::SimpleWindow simple_window;''')
    text=once(text,"        simple_kv = {};","        simple_kv = {};\n        simple_window = {};")
    verified=r'                std::fprintf(stderr,"llmcpu simple tokenizer verified\n");'
    text=once(text,verified,'''                slot.simple_adapt=dr.n_max==3 && flag("LLMCPU_SIMPLE_ADAPT","1");
'''+verified)
    prompt='replace_once(SERVER_TEXT "                        slot.spec_prompt = slot.prompt.tokens.get_text_tokens();"'
    text=once(text,prompt,'''replace_once(SERVER_TEXT "                const int n_draft_max = slot.get_n_draft_max();"
                         "                int n_draft_max = slot.get_n_draft_max();")
'''+prompt)
    text=once(text,"                            slot.simple_kv.begin(slot.prompt.tokens.pos_next(),",
                    "                            if (slot.simple_kv.begin(slot.prompt.tokens.pos_next(),")
    text=once(text,"                                std::min(n_draft_max,params_base.speculative.draft.n_max));",
              r'''                                std::min(n_draft_max,params_base.speculative.draft.n_max)) && slot.simple_adapt) {
                                const auto & window=slot.simple_window;
                                n_draft_max=window.choose(slot.simple_kv.width);
                                slot.simple_kv.width=n_draft_max;
                                if (std::getenv("LLMCPU_TRACE_DRAFT"))
                                    std::fprintf(stderr,"llmcpu simple adapt %d %d %d\n",window.hits,window.seen,n_draft_max);
                            }''')
    text=once(text,"            if (ctx_dft && !retain) {",
                   "            if (slot.simple_adapt && !retain) slot.simple_window={};\n            if (ctx_dft && !retain) {")
    text=once(text,"                    saved={};\n                    if (!ok) return;",
                   "                    saved={};\n                    slots.front().simple_window={};\n                    if (!ok) return;")
    anchor="                    // The ordinary slot.mem.seq_rm below still truncates"
    return once(text,anchor,'''                    if (slot.simple_adapt)
                        slot.simple_window.observe(saved.width,int(accepted.size())-1);
'''+anchor)


TESTS = '''static void check_simple_window() {
    llmcpu::SimpleWindow w;
    if (w.choose(-1) || w.choose(0) || w.choose(3)!=1) std::exit(1);
    w.observe(1,1);
    if (w.choose(3)!=1) std::exit(1);
    w.observe(1,1);
    if (w.choose(3)!=3 || w.choose(2)!=1 || w.choose(1)!=1) std::exit(1);
    w.observe(3,0);
    if (w.hits!=2 || w.seen!=3 || w.choose(3)!=1) std::exit(1);
    w={};
    std::vector<int> history;
    for (int i=0; i<64; ++i) {
        const int kept=(i/4)%4;
        w.observe(3,kept);
        history.insert(history.end(),kept,1);
        if (kept<3) history.push_back(0);
        while (history.size()>16) history.erase(history.begin());
        int hits=0;
        for (int bit:history) hits+=bit;
        const double p=(hits+1.)/(history.size()+2.);
        if (w.seen!=int(history.size()) || w.hits!=hits ||
            w.choose(3)!=(p*p>.5 ? 3 : 1)) std::exit(1);
    }
    w={};
    w.observe(3,-1);
    w.observe(1,2);
    w.observe(2,1);
    if (w.seen || w.hits || w.choose(3)!=1) std::exit(1);
    std::puts("Simple draft window history and budget limits passed.");
}

'''


def tests(text):
    anchor="static void check_simple_kv() {\n"
    return once(text,anchor,TESTS+anchor+"    check_simple_window();\n")


def render(root):
    out=[]
    for name,edit in (("src/desktop/simple_kv.cmake",server),("src/desktop/simple_kv.hpp",state),
                      ("tests/simple_kv.inc",tests)):
        old=(root/name).read_bytes().decode()
        new=edit(old)
        out.append(f"diff --git a/{name} b/{name}\n")
        out.extend(unified_diff(old.splitlines(True),new.splitlines(True),"a/"+name,"b/"+name))
    return "".join(out).encode()


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    with a.out.open("xb") as f:
        f.write(render(a.source))
