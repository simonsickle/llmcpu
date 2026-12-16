"""Allow a matched end-of-generation token to end a draft before its last proposal."""
from argparse import ArgumentParser
from difflib import unified_diff
from pathlib import Path


def once(text,a,b):
    if text.count(a)!=1:
        raise ValueError("Expected one anchor "+a)
    return text.replace(a,b)


def state(text):
    text=once(text,
              '    int missing(const std::vector<int32_t> & result) const {',
              '    int missing(const std::vector<int32_t> & result, bool target_eog=false) const {')
    return once(text,'        if (kept<width && result.back()==expected[kept+1]) return -1;',
                '''        if (kept<width && result.back()==expected[kept+1]) {
            // The sampler stops on a matching nonfinal EOG. That last ID
            // is a target decision. The server drops it from the draft KV.
            // A match on the final proposal still requires a bonus ID.
            if (!target_eog || kept+1==width) return -1;
        }''')


def server(text):
    return once(text,'                    const int fill=saved.missing(accepted);',
                '''                    const bool early_eog=accepted.size()<size_t(saved.width) && !accepted.empty() &&
                        accepted.back()==saved.expected[accepted.size()] && llama_vocab_is_eog(vocab,accepted.back());
                    const int fill=saved.missing(accepted,early_eog);
                    if (fill==0 && early_eog && std::getenv("LLMCPU_TRACE_DRAFT"))
                        std::fprintf(stderr,"llmcpu simple matched EOG %zu %d\\n",accepted.size(),saved.width);''')


def tests(text):
    return once(text,'            if (fill!=int(k==n)) std::exit(1);',
                '''            if (fill!=int(k==n) || s.missing(result,true)!=fill) std::exit(1);
            if (k<n) {
                // A matching EOG can only end a nonfinal verification row.
                IDs stop=result;
                stop.back()=proposals[k];
                if (s.missing(stop)!=-1 || s.missing(stop,true)!=(k+1<n ? 0 : -1)) std::exit(1);
                if (k) {
                    ++stop[k-1];
                    if (s.missing(stop,true)!=-1) std::exit(1);
                }
            }''')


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
