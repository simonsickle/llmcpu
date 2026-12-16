"""Check an isolated pair candidate without editing or rebuilding the project."""
from argparse import ArgumentParser
import os
from pathlib import Path
import re
import shlex
import subprocess as sp
from patch import assembly, render

HERE = Path(__file__).resolve().parent
NAMES = {"llmcpu_q4raw2_prep_avx2", "llmcpu_q4raw2_avx2"}


def run(*cmd, read=False):
    print("+", shlex.join(str(s) for s in cmd), flush=True)
    result = sp.run(cmd, check=True, text=True, stdout=sp.PIPE if read else None)
    return result.stdout


def build(source, dest, *, time, windows):
    # Retain exactly the project's calling convention macros. The only
    # included implementation is the Q4/Q5 AVX2 assembler, with VNNI off.
    d = source/"src/desktop"
    common = (d/"kquants.S").read_text()
    start = common.index(".macro kernel name, tiles, save=1, vnni=0")
    macro = common.index(".macro finish name",start)
    stop = common.index(".endm\n",macro)+len(".endm\n")
    candidate = assembly((d/"q4raw_256.inc").read_text())
    full = (".intel_syntax noprefix\n#define LLMCPU_TEST_AVX2_ONLY\n" +
            common[start:stop] + candidate + '\n#ifndef _WIN32\n.section .note.GNU-stack,"",@progbits\n#endif\n')
    dest.mkdir()
    (dest/"candidate.patch").write_bytes(render(source))
    (dest/"probe.S").write_text(full)
    cc = os.environ.get("CC", "cc")
    cxx = os.environ.get("CXX", "c++")
    flags = ["-O3", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-mavx2", "-mfma", "-mf16c",
             "-ffp-contract=off", "-frounding-math", "-fno-fast-math"]
    run(cc, "-c", dest/"probe.S", "-o", dest/"probe.o")
    machine = run("objdump", "-d", "--insn-width=16", "-Mintel", dest/"probe.o", read=True)
    (dest/"disassembly.txt").write_text(machine)
    if not all("<"+symbol+">:" in machine for symbol in NAMES):
        raise ValueError("Missing candidate entry")
    if re.search(r"\b(?:zmm\d+|vpdp\w+|ud2)\b|^\s*[0-9a-f]+:\s+62\s",machine,re.M):
        raise ValueError("Expected VEX AVX2 code")
    run(cxx, *flags, HERE/"check.cpp", dest/"probe.o", "-o", dest/"probe")
    run(dest/"probe", *(["--time"] if time else []))
    if not windows:
        return
    # First assemble the unmodified Windows prologues and unwind metadata.
    # A second object substitutes ELF directives, retaining the register and
    # stack convention so a Linux test process can invoke the Windows body.
    tool = ([os.environ["ZIG"], "cc", "-target", "x86_64-windows-gnu"] if os.environ.get("ZIG") else
            [os.environ.get("CLANG", "clang"), "--target=x86_64-w64-windows-gnu"])
    run(*tool, "-c", dest/"probe.S", "-o", dest/"probe.obj")
    sections = run("objdump", "-h", dest/"probe.obj", read=True)
    if not all(name in sections for name in (".pdata", ".xdata", ".rdata")):
        raise ValueError("Incomplete Windows object")
    win = re.sub(r"^[ \t]*\.seh_[^\n]*", "", full, flags=re.M)
    win = win.replace('.section .rdata,"dr"', ".section .rodata")
    win += '\n.section .note.GNU-stack,"",@progbits\n'
    (dest/"bridge.S").write_text(win)
    run(cc, "-D_WIN32", "-c", dest/"bridge.S", "-o", dest/"bridge.o")
    run(cxx, *flags, "-DWIN_BRIDGE", HERE/"check.cpp", dest/"bridge.o", "-o", dest/"bridge")
    run(dest/"bridge")


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("dest", type=Path, help="New output directory only")
    cli.add_argument("--time", action="store_true")
    cli.add_argument("--windows", action="store_true")
    a = cli.parse_args()
    build(a.source.resolve(), a.dest.resolve(), time=a.time, windows=a.windows)
