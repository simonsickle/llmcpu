"""Emit a portable 522acd6 patch or two private source copies for quick linking."""
import argparse
from difflib import unified_diff
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
SRC = Path("src/desktop")
BASE = "522acd69fb19095d27988436a9ba377ac66cd4097f841fdd26bf48eebe56a384"
DECL = """bool llmcpu_granite_pipe(const struct ggml_cgraph *, int, const struct ggml_compute_params *);"""
MARK = "    if (node->op == GGML_OP_RMS_NORM) {"
HOOK = """    if (node->op == GGML_OP_MUL_MAT_ID && !cplan->abort_callback &&
        llmcpu_granite_pipe(cgraph, node_n, params)) return 3;

"""
BODY = """
#include "granite_pipe.inc"
"""


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError("Unexpected source marker " + old)
    return text.replace(old, new)


def patch():
    key = 'option(LLMCPU_PROFILE "Log per-graph operator times in microseconds" OFF)'
    extra = ('\nif(NOT LLMCPU_PROFILE)\n'
             '    # Leave the operator-by-operator profile complete.\n'
             f'    replace_once(MATMUL_TEXT [=[{MARK}]=] [=[{HOOK}{MARK}]=])\n'
             'endif()')
    header = "struct ggml_compute_params;\n"
    changes = {
        "CMakeLists.txt": lambda old: once(old, key, key+extra),
        "rows.h": lambda old: once(old, header, header+DECL+"\n"),
        "dispatch.cpp": lambda old: old+BODY,
        "granite_pipe.inc": lambda _: (HERE/"granite_pipe.inc").read_text(),
    }
    lines = []
    for file, change in changes.items():
        path = SRC/file
        fresh = file == "granite_pipe.inc"
        old = "" if fresh else path.read_text()
        new = change(old)
        lines.append(f"diff --git a/{path} b/{path}\n")
        if fresh:
            lines.append("new file mode 100644\n")
        lines.extend(unified_diff(old.splitlines(True), new.splitlines(True),
                                  "/dev/null" if fresh else f"a/{path}", f"b/{path}"))
    return "".join(lines)


def prepare(out, build):
    generated = (build/"desktop-matmul.c").read_text()
    if "struct llmcpu_profile profile" in generated:
        raise ValueError("Normal release CPU source required")
    private = once(generated, MARK, HOOK+MARK)
    # A private forward declaration keeps all includes on the very same
    # rows.h inode until production CMake picks up the new prototype.
    line = re.findall(r'^#include "[^"]+/rows.h"$', private, re.M)
    if len(line) != 1:
        raise ValueError("Missing generated rows header")
    private = once(private, line[0], line[0]+"\n"+DECL)
    dispatch = (SRC/"dispatch.cpp").read_text()
    dispatch = once(dispatch, '#include "rows.h"', '#include "rows.h"\nextern "C" '+DECL)+BODY
    (out/"desktop-matmul.c").write_text(private)
    (out/"dispatch.cpp").write_text(dispatch)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emit", action="store_true")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--build", type=Path, default=Path("build/linux"))
    args = parser.parse_args()
    expected = HERE/"candidate.patch"
    text = patch()
    if args.emit:
        expected.write_text(text)
    if expected.read_text() != text:
        raise ValueError("Candidate source and patch disagree")
    if args.out:
        prepare(args.out, args.build)
    print("Matched prototype patch against", BASE)
