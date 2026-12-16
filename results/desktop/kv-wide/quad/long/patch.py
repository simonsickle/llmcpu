"""Extend the guarded three-worker 32-head layout without changing the attention math."""
from argparse import ArgumentParser
from difflib import unified_diff
from pathlib import Path


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Expected one occurrence of {old!r}")
    return text.replace(old, new)


def eligibility(text):
    return once(text, "    const bool four=q->ne[2]==32 && params->nth==3 && k->ne[1]<=4096;",
                """    // Both head layouts share the length and visibility checks below.
    const bool four=q->ne[2]==32 && params->nth==3;""")


def markers(text):
    return once(text, "            } else if (dst->src[1]->ne[1]>4096) {",
                "            }\n            if (dst->src[1]->ne[1]>4096) {")


def tests(text):
    text = once(text, "    GGML_ASSERT(heads==16 || (heads==32 && !extended));",
                "    GGML_ASSERT(heads==16 || heads==32);")
    text = once(text, "    // visibility bit pattern at the threshold and both sides of the new cap.",
                "    // visibility bit patterns at both thresholds and the extended limit.")
    text = once(text, """        {4097,4097,true,false,false},
        {4352,4352,true,false,false},""", """        {4097,4097,true,false,false,4096,0,0x8000},
        {4352,4352,true,false,false,4096,0,0xbc00},
    };
    constexpr Case four_long[]={
        {4352,4352,true,false,true},
        {8191,8191,true,false,true,4098},
        {8192,8192,true,false,false,2048,0,0x8000},
        {8192,8192,true,false,false,2048,0,0xbc00},
        {8192,8192,true,false,false,4096,0,0x8000},
        {8192,8192,true,false,false,4096,0,0xbc00},""")
    text = once(text, "    const int count=common+(heads==32 ? int(std::size(four_per_key)) : 0);",
                """    const auto * four=extended ? four_long : four_per_key;
    const int extra_count=extended ? int(std::size(four_long)) : int(std::size(four_per_key));
    const int count=common+(heads==32 ? extra_count : 0);""")
    text = once(text, "cases[j] : four_per_key[j-common];", "cases[j] : four[j-common];")
    text = once(text, 'heads==32 ? "Four-query" : extended ? "Long" : "Paired",chunks,selected);',
                '''heads==32 ? (extended ? "Four-query long" : "Four-query") :
                (extended ? "Long" : "Paired"),chunks,selected);''')
    return once(text, "    check_paired_ranges(false,-1,32);",
                "    check_paired_ranges(false,-1,32);\n    check_paired_ranges(true,-1,32);")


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
