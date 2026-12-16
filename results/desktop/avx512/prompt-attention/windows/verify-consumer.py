"""Inspect the prompt operator after the Windows consumer comparison in windows-paired."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re
import shlex
import subprocess as sp
import sys

NAMES = {"llmcpu_fa512_"+k for k in ("scores", "values", "classify", "pack")}
EXTERNAL = "-DLLMCPU_FA512_EXTERNAL"
RESTRICTED = "-DLLMCPU_TEST_AVX2_ONLY"


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def options(record):
    return shlex.split(record["command"])


def preprocess(build, unit):
    flags = [f for f in options(unit) if f.startswith(("-D", "-I", "-m"))
             and not f.startswith(("-D_GNU_SOURCE", "-D_XOPEN_SOURCE", "-march"))]
    cmd = [sys.executable, "-m", "ziglang", "c++", "-target", "x86_64-windows-gnu", "-std=c++17",
           "-DNOMINMAX", "-DWIN32_LEAN_AND_MEAN", "-D_WIN32_WINNT=0x0A00", "-Wno-macro-redefined",
           "-E", "-P", *flags]
    for flag in ("", "-mavx512f", "-mno-avx2", "-mno-fma", "-mno-f16c", "-D__FAST_MATH__=1",
                 "-D_M_FP_FAST=1", "-ULLMCPU_FA512_EXTERNAL", RESTRICTED):
        raw = sp.check_output(cmd+([flag] if flag else [])+[unit["file"]], cwd=build, text=True)
        # Ignore the unconditional extern declarations in fa512_external.h.
        before, body = raw.split("namespace fa512 {")
        expected = set() if flag else NAMES
        need(all(name in before for name in NAMES), "Missing header declarations")
        calls = {name for name in NAMES if name in body}
        need(calls == expected and ('"LLMCPU_FA512"' in body) == bool(expected),
             f"{flag} produced unexpected references {sorted(calls)}")
        print("PASS", flag or "baseline", len(calls), "prompt references")


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("build", type=Path)
    cli.add_argument("restricted", choices=("OFF", "ON"))
    args = cli.parse_args()
    source, build = args.source.resolve(), args.build.resolve()
    ordinary = args.restricted == "OFF"
    units = json.loads((build/"compile_commands.json").read_bytes())
    unit, = [r for r in units if Path(r["file"]).name == "desktop-ops.cpp"]
    need(Path(unit["file"]).resolve() == build/"desktop-ops.cpp", "Generated source path")
    body = Path(unit["file"]).read_text()
    need(str(source/"src/desktop/fa512.inc") in body, "Wrong source export")
    need((EXTERNAL in options(unit)) == ordinary and (RESTRICTED in options(unit)) != ordinary,
         "Compile definitions")
    need(sum(EXTERNAL in options(r) for r in units) == int(ordinary), "Definition scope")
    recipe = sp.check_output(["ninja", "-C", build, "-t", "commands", "ggml-cpu"], text=True)
    for kernel in ("kv512", "fa512"):
        target = kernel+"_external.obj"
        need((target in recipe) == ordinary, "Unexpected "+target+" in recipe")
        need((build/target).is_file() == ordinary, "Object file "+target)
        if ordinary:
            need(target in recipe.splitlines()[-1], "Archive membership "+target)
            need(any(target in s and kernel+"_external.cpp" in s and "-ffp-contract=off" in s and
                     "x86_64-windows-msvc" in s for s in recipe.splitlines()), "Missing compile command")
    obj = build/"desktop-ops-consumer.obj"
    raw = obj.read_bytes()
    need(raw[:2] == b"\x64\x86", "Expected an x64 caller")
    undefined = sp.check_output(["nm", "-u", obj], text=True)
    found = set(re.findall(r"\bllmcpu_fa512_[a-z_]+", undefined))
    need(found == (NAMES if ordinary else set()), "Prompt symbols "+str(sorted(found)))
    dis = sp.check_output(["objdump","-d","-w","-Mintel",obj],text=True)
    lines = [s for s in dis.splitlines() if re.match(r"^\s*[0-9a-f]+:", s)]
    need(lines and not any(re.match(r"^\s*[0-9a-f]+:\t62 ", s) or "zmm" in s or
                           re.search(r"\bvpdp", s) for s in lines), "Wide instruction in AVX2 caller")
    print("PASS consumer", sha256(raw).hexdigest(), "instructions", len(lines),
          "zero EVEX or vpdp, prompt symbols", sorted(found))
    if ordinary:
        preprocess(build,unit)


if __name__ == "__main__":
    main()
