"""Render a two-file AVX2 experiment without changing the working tree."""
from argparse import ArgumentParser
from difflib import unified_diff
from pathlib import Path


HERE = Path(__file__).resolve().parent


def once(text, anchor, after):
    if text.count(anchor) != 1:
        raise ValueError("Unexpected source at " + anchor)
    return text.replace(anchor, anchor + after)


def assembly(text):
    # Include the routines exactly once in the baseline assembler, which
    # also builds with LLMCPU_TEST_AVX2_ONLY. No VL twin is required.
    return once(text, "end_kernel llmcpu_q4raw_prep_avx2,0\n",
                "\n" + (HERE/"kernel.inc").read_text())


def dispatch(text):
    text = once(text, "void llmcpu_q4raw_prep_avx2(int, void *, const void *);\n",
                """void llmcpu_q4raw2_prep_avx2(int, void *, const void *);
void llmcpu_q4raw2_avx2(int, float *, const void *, const void *, int);
""")
    anchor = r'''                std::fprintf(stderr,"llmcpu Q4_K raw GEMV %s\n",llmcpu_vnni() ? "AVX-VNNI" : "AVX2");
            (void)trace;
'''
    return once(text, anchor, r'''            static const bool two=[] {
                const char * flag=std::getenv("LLMCPU_Q4_GEMV2");
                return flag && !std::strcmp(flag,"1") && !llmcpu_vnni() &&
                       !std::getenv("LLMCPU_NO_PAIRS") && !std::getenv("LLMCPU_NO_SGEMM");
            }();
            if (two && dense_one && count==1 && stride==size_t(blocks)*sizeof(block_q4_K) &&
                    size_t(blocks)<=sizeof(row_panel)/576) {
                const int pairs=int(rows)&~1;
                llmcpu_q4raw2_prep_avx2(blocks,row_panel,vectors[0].input);
                llmcpu_q4raw2_avx2(blocks,vectors[0].output,weights,row_panel,pairs);
                if (pairs<rows)
                    llmcpu_q4raw_avx2(blocks,vectors[0].output+pairs,weights+pairs*stride,vectors[0].input);
                static const bool paired=std::getenv("LLMCPU_TRACE") &&
                    std::fprintf(stderr,"llmcpu Q4_K dense x2 AVX2\n");
                (void)paired;
                return;
            }
''')


def render(source):
    edits = {"src/desktop/q4raw_256.inc": assembly, "src/desktop/dispatch.cpp": dispatch}
    parts = []
    for path, edit in sorted(edits.items()):
        old = (source/path).read_bytes().decode()
        new = edit(old)
        if new == old or not new.endswith("\n"):
            raise ValueError(path)
        parts.append(f"diff --git a/{path} b/{path}\n")
        parts.extend(unified_diff(old.splitlines(True), new.splitlines(True), "a/"+path, "b/"+path))
    return "".join(parts).encode()


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    with args.output.open("xb") as out:
        out.write(render(args.source))
