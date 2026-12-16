"""Link only the new prompt operator, with a byte-identical control and matching compiler flags."""
from argparse import ArgumentParser
from pathlib import Path
import json
import re
import shlex
import shutil
import subprocess as sp
import sys

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p/"results/desktop/kv-wide/long/link.py").is_file())
sys.path.insert(0, str(ROOT/"results/desktop/kv-wide/long"))
from link import GGML, LIB, OBJECT, SERVER, link_command, need, ninja, sha

CPU = LIB+"libggml-cpu.a"
MARK = b"llmcpu tiled attention AVX-512"
PACK = b"llmcpu tiled attention K pack AVX-512"


def output(*command):
    return sp.check_output(command, text=True)


def code(obj, wide, packed):
    raw = obj.read_bytes()
    need((MARK in raw) == wide and (PACK in raw) == (wide and packed), "Unexpected trace strings")
    text = output("objdump", "-d", "-w", "-Mintel", "-C", obj)
    evex = len(re.findall(r"^\s*[a-f0-9]+:\t62 ", text, re.M))
    need((evex > 0) == wide, "Incorrect wide build")
    hot = {}
    for key in ("128, 64", "64, 128"):
        label = re.escape("::fa512::gemm<"+key+">(")
        matches = re.findall(r"^[0-9a-f]+ <void .*?"+label+r"[^\n]*\)>:\n((?:.+\n)+)", text, re.M)
        need(len(matches) == int(wide), "Missing or unexpected product "+key)
        if matches:
            body = matches[0]
            ins = [s.split("\t")[-1] for s in body.splitlines()]
            fmadd = sum(bool(re.search(r"vfmadd\d+ps\s+zmm", s)) for s in ins)
            need(fmadd >= 24, "Missing FMA block")
            hot[key] = dict(zmm_fma_sites=fmadd)
    return dict(evex_sites=evex, products=hot)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path, help="Clean parent CMake build")
    parser.add_argument("candidate", type=Path, help="New CMake directory with desktop-ops.cpp.o built")
    parser.add_argument("work", type=Path, help="Fresh output for the control link and receipt")
    parser.add_argument("--restricted", action="store_true")
    parser.add_argument("--pack", action="store_true")
    args = parser.parse_args()
    old, new, work = (p.resolve() for p in (args.base, args.candidate, args.work))
    inputs = link_command(old)
    need(inputs == link_command(new), "Changed server command")
    def flags(folder):
        return ninja(folder, "commands", OBJECT).splitlines()[-1].replace(str(folder.parent.parent), "ROOT")
    compile_line = flags(old)
    need(compile_line == flags(new), "Changed compile flags")
    need(("LLMCPU_TEST_AVX2_ONLY" in compile_line) == args.restricted, "Build selection")
    need(not (new/SERVER).exists() and all(not (new/k).exists() for k in GGML), "Fresh target required")
    work.mkdir()
    obj = new/OBJECT
    report = code(obj, not args.restricted, args.pack)
    old_files = [f for f in inputs if not f.startswith("-")]
    control = {k:sha(old/k) for k in [*old_files, OBJECT, SERVER]}
    for name in sorted(GGML):
        shutil.copyfile(old/name, new/name)
    lib = new/CPU
    names = output("ar", "t", lib).splitlines()
    need(names.count(obj.name) == 1, "Operator membership")
    need(sp.check_output(["ar", "p", lib, obj.name]) == (old/OBJECT).read_bytes(), "Old operator")
    sp.run(["ar", "rs", lib, obj], check=True)
    need(output("ar", "t", lib).splitlines() == names, "Archive membership or order")
    need(sp.check_output(["ar", "p", lib, obj.name]) == obj.read_bytes(), "New operator")
    (new/SERVER).parent.mkdir(exist_ok=True)
    for active, dest in [(False, work/"control"), (True, new/SERVER)]:
        cmd = ["/usr/bin/c++", "-O3", "-DNDEBUG", "-o", str(dest)]
        for item in inputs:
            folder = new if active and item == CPU else old
            cmd.append(item if item.startswith("-") else str(folder/item))
        print(shlex.join(cmd))
        sp.run(cmd, check=True)
        if not active:
            need(sha(dest) == control[SERVER], "Control changed")
        else:
            need((MARK in dest.read_bytes()) == (not args.restricted), "Candidate trace")
        sp.run([dest, "--version"], check=True)
    need(all(sha(old/k) == h for k, h in control.items()), "Changed parent inputs")
    files = {k:sha(new/k) for k in [*sorted(GGML), OBJECT, SERVER, "desktop-ops.cpp"]}
    report.update(compile=compile_line, link=inputs, control=control, candidate=files,
                  restricted=args.restricted, pack=args.pack, members=len(names))
    with (work/"link.json").open("x") as f:
        json.dump(report, f, sort_keys=True, indent=2)
        f.write("\n")
    print("PASS", files[SERVER], "EVEX", report["evex_sites"], report["products"])


if __name__ == "__main__":
    main()
