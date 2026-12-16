"""Allow the three-worker paired kernel on the 16-head medium range."""
from argparse import ArgumentParser
from difflib import unified_diff
from pathlib import Path


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Expected one occurrence of {old!r}")
    return text.replace(old, new)


def eligibility(text):
    text = once(text, "k->ne[1]<=2048 || k->ne[1]>8192", "k->ne[1]<=1024 || k->ne[1]>8192")
    text = once(text, """    // Tensor lengths can include padded cells. Require a visible key after
    // the first 2048 positions and an ordinary, uncapped attention score.""",
                """    // Padded cells alone cannot enable a range. Require positive zero
    // at its first mask position and ordinary, uncapped attention.""")
    anchor = "    if (cap!=0.f || positions[2048]!=0) return false;"
    return once(text, anchor, """    if (k->ne[1]<=2048) {
        static const bool medium=[] {
            const char * value=std::getenv("LLMCPU_KV512_MID");
            return value && !std::strcmp(value,"1");
        }();
        float bias;
        std::memcpy(&bias,dst->op_params+1,sizeof(bias));
        return medium && params->nth==3 && q->ne[2]==16 && bias==0.f && cap==0.f &&
               q->type==GGML_TYPE_F32 && k->type==GGML_TYPE_F16 && v->type==GGML_TYPE_F16 &&
               q->nb[0]==4 && k->nb[0]==2 && v->nb[0]==2 && k->ne[3]==1 && v->ne[3]==1 &&
               v->ne[0]==width && v->ne[2]==8 && positions[1024]==0;
    }
""" + anchor)


def markers(text):
    anchor = "            if (dst->src[0]->ne[2]==32) {"
    return once(text, anchor, r'''            if (dst->src[1]->ne[1]<=2048) {
                static const bool logged=[] {
                    if (std::getenv("LLMCPU_TRACE")) std::fprintf(stderr,"llmcpu paired KV medium AVX-512\n");
                    return true;
                }();
                (void)logged;
            }
''' + anchor)


def tests(text):
    text = once(text, "static void check_paired_ranges(bool extended, int only_layout=-1, int heads=16) {",
                """static void check_paired_ranges(bool extended, int only_layout=-1, int heads=16, bool medium=false) {
    const char * mid=std::getenv("LLMCPU_KV512_MID");
    const bool use_mid=mid && !std::strcmp(mid,"1");""")
    text = once(text, "        {2048,2048,true,false,false},", "        {2048,2048,true,false,true},")
    anchor = "    constexpr Case regular[]={"
    text = once(text, anchor, """    constexpr Case middle[]={
        {1024,1024,true,false,false},
        {1025,1024,true,false,false},
        {1025,1025,true,false,true},
        {1280,1024,true,false,false},
        {1280,1025,true,false,true},
        {1536,1529,true,false,true},
        {2048,1025,true,false,true},
        {2048,2048,true,false,true},
        {2048,2048,false,false,false},
        {2048,2048,true,true,false},
        {2048,2048,true,false,false,1024},
        {2048,2048,true,false,false,1024,0,0x8000},
        {2048,2048,true,false,false,1024,0,0xbc00},
        {2048,2048,true,false,true,1023},
        {2048,2048,true,false,true,1025},
        {1792,1792,true,false,true,1025,1},
        {1792,1792,true,false,true,1025,2},
        {1792,1792,true,false,true,1025,3},
        {2049,2048,true,false,false},
        {2049,2049,true,false,true},
    };
""" + anchor)
    text = once(text, """    const auto * cases=extended ? longer : regular;
    const int common=extended ? int(std::size(longer)) : int(std::size(regular));""",
                """    const auto * cases=medium ? middle : extended ? longer : regular;
    const int common=medium ? int(std::size(middle)) :
                     extended ? int(std::size(longer)) : int(std::size(regular));""")
    text = once(text, "        const bool enabled=heads==32 ? workers==3 : workers<=4;",
                """        const bool enabled=c.columns<=2048 ? use_mid && heads==16 && workers==3 :
                           heads==32 ? workers==3 : workers<=4;""")
    return once(text, "    check_paired_ranges(false);", "    check_paired_ranges(false);\n    check_paired_ranges(false,-1,16,true);")


def render(root):
    rules = {"src/desktop/kv512.inc": eligibility,
             "src/desktop/grouped_attention.inc": markers,
             "tests/paired_attention.inc": tests}
    delta = []
    for name, edit in sorted(rules.items()):
        src = (root / name).read_bytes().decode()
        dst = edit(src)
        if src == dst or not dst.endswith("\n"):
            raise ValueError(name)
        delta.append(f"diff --git a/{name} b/{name}\n")
        delta.extend(unified_diff(src.splitlines(True), dst.splitlines(True), "a/"+name, "b/"+name))
    return "".join(delta).encode()


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    delta = render(args.source)
    with args.output.open("xb") as out:
        out.write(delta)
