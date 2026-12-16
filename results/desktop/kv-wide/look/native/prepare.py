"""Apply the four-arm comparison to pinned shipping code and the stride harness."""
from hashlib import sha256
from pathlib import Path
import sys

STRIDE = Path("results/desktop/kv-wide/stride/native")
SRC = Path("src/desktop")


def pinned(path, digest):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError("Unexpected input "+str(path))
    return raw.decode()


def edit(text, old, new):
    if text.count(old) != 1:
        raise ValueError("Unrecognized location "+old[:64])
    return text.replace(old, new)


def kernels():
    base = pinned(SRC/"kv512.inc","1654fd0bea9a9455230b3dc0b97078da7f24940db28ae4004bc7563c45f1651e")
    first = base.index("LLMCPU_ATTN_TARGET __attribute__((noinline))\nvoid scores(")
    body = base[first:base.index("#undef LLMCPU_ATTN_TARGET")]
    body = edit(body, "void scores(", "void scores_hint(")
    body = edit(body, "void values(", "void values_hint(")
    body = edit(body, "        const char * key=k+size_t(i)*stride;",
                "        key_hint(k,stride,i,n);\n        const char * key=k+size_t(i)*stride;")
    body = edit(body, "        const kv_step & step=steps[i];",
                "        if (i+ahead<n) hint(steps[i+ahead].value);\n        const kv_step & step=steps[i];")
    extended = edit(base,"#undef LLMCPU_ATTN_TARGET",'#include "look.inc"\n#undef LLMCPU_ATTN_TARGET')
    return {"wide.inc":extended, "plain_hints.inc":body}


def helper():
    text = pinned(SRC/"grouped_attention.inc","592d0420127704888420e45fbe06cc71fbc0d2de8e109039dcc0dddf9f8cd82e")
    body, _ = text.split("// A query may lie in a padded QSA slice")
    body = edit(body, '#include "kv512.inc"', '#include "wide.inc"')
    # One common grouped loop and exactly the same indirect call convention
    # for every arm, including the original score and value procedures.
    body = edit(body, "int64_t stride, int ith, int nth) {",
                "int64_t stride, int ith, int nth,\n"
                "              const kv512::look::Kernels & run=kv512::look::table[0]) {")
    body = edit(body, "kv512::scores(n,scores", "run.scores(n,scores")
    body = edit(body, "kv512::values(n,sums", "run.values(n,sums")
    body = edit(body, "bool kv_grouped(", "__attribute__((noinline,noclone)) bool kv_grouped(int arm,")
    body = edit(body, "    if (wide) return kv_heads<2,true>(dst,begin,end,partials,stride,ith,nth);",
                """    if (wide) {
        if (arm<0 || arm>=4 || !partials || ith!=0 || nth!=1 || group!=2) return false;
        const auto & run=kv512::look::select(arm,k->nb[1],v->nb[1]);
        return kv_heads<2,true>(dst,begin,end,partials,stride,ith,nth,run);
    }""")
    return body.rstrip()+"\n"


def benchmark():
    raw = pinned(STRIDE/"bench.cpp","1c02b1f316de156b5b5b068d2aee675e8c32ae21d2434459feabe73ecd0ddb30")
    text = raw[:raw.index("void guards() {")]+'#include "guard.inc"\n\n'+raw[raw.index("static long long stamp"):]
    text = edit(text, "for (int arm=0;arm<3;++arm)", "for (int arm=0;arm<4;++arm)")
    left = text.index("    for (int i=0;i<3;++i) one(i,-1,i);")
    right = text.index('    std::printf("PASS %d visible rows,', left)
    text = text[:left]+"""    for (int i=0;i<4;++i) one(i,-1,i);
    // Each group of four puts every arm in each slot. The full schedule
    // includes every permutation once and all ordered adjacencies equally.
    constexpr int base_order[][4]={
        {0,1,2,3},{0,1,3,2},{0,2,3,1},{0,2,1,3},{0,3,1,2},{0,3,2,1}
    };
    for (int r=0;r<24;++r) {
        const int shift=(r+r/4)%4;
        for (int p=0;p<4;++p) one((base_order[r/4][p]+shift)%4,r,p);
    }
"""+text[right:]
    text = edit(text,"12 rotations","24 permutations")
    return text


def files():
    return {**kernels(),"helpers.inc":helper(),"bench.cpp":benchmark()}


if __name__=="__main__":
    dest = Path(sys.argv[1])
    for name,body in files().items():
        with (dest/name).open("xb") as stream:
            stream.write(body.encode())
