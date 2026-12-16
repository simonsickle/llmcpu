"""Reuse the independently built static libraries and replace only the two affected objects."""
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
# The verification helper shares the name of this script.
sys.path.insert(0, str(ROOT/"results/desktop/kv-wide/long"))
from link import SERVER, link_command, need, ninja, sha

MEMBERS = {
    "llama/src/libllama.a":"llama/src/CMakeFiles/llama.dir/Unity/unity_12_cxx.cxx.o",
    "llama/tools/server/libserver-context.a":
        "llama/tools/server/CMakeFiles/server-context.dir/__/__/__/desktop-server.cpp.o",
}
MARK = b"llmcpu_prefix_dense"


def collect(build):
    # Verify the generated context object includes slot_context.inc, and the
    # generated server includes slot_proof.hpp, which also consumes slots.hpp.
    seen = set()
    for line in ninja(build, "deps").splitlines():
        if ": #deps" in line:
            obj = line.partition(": #deps")[0]
        name = Path(line.strip()).name
        if name in ("slots.hpp","slot_context.inc","desktop-server.cpp","desktop-context.cpp"):
            need(obj in MEMBERS.values(), "Unexpected additional consumer "+obj)
            seen.add((obj,name))
    for obj in MEMBERS.values():
        need((obj,"slots.hpp") in seen, "Missing dependency "+obj)
    need(len(seen) == 5, "Dependency count")
    return sorted(seen)


def flags(build, obj):
    return ninja(build,"commands",obj).splitlines()[-1].replace(str(build.parent.parent), "SOURCE")


def main():
    cli = ArgumentParser(description=__doc__)
    for key in ("original", "candidate", "work"):
        cli.add_argument(key, type=Path)
    args = cli.parse_args()
    before, after, work = [p.resolve() for p in (args.original,args.candidate,args.work)]
    deps = collect(before)
    inputs = link_command(before)
    need(set(MEMBERS) <= set(inputs), "Missing link archive")
    need(all(not (after/k).exists() for k in [*MEMBERS,SERVER]), "Require fresh link destinations")
    options = {k:flags(before,k) for k in MEMBERS.values()}
    for key,line in options.items():
        need(line == flags(after,key), "Compiler flags differ "+key)
    paths = {key for key in inputs if not key.startswith("-")} | {SERVER,*MEMBERS.values()}
    pins = {k:sha(before/k) for k in sorted(paths)}
    dry = sp.check_output(["ninja","-n",*MEMBERS.values()],cwd=after,text=True)
    print(dry)
    need(len(re.findall(r"^\[\d+/2\] Building CXX", dry, re.M)) == 2, "Unexpected build requests")
    sp.run(["ninja","-j","1","-v",*MEMBERS.values()], cwd=after, check=True)
    need(collect(after) == deps, "Candidate dependencies")
    # Only two targets were built. The ordinary link helper checks the
    # original CPU dependencies, so use the raw Ninja line for the copy.
    need(ninja(before,"commands","llama-server").splitlines()[-1] ==
         ninja(after,"commands","llama-server").splitlines()[-1], "Link flags changed")
    work.mkdir()
    for lib, obj in MEMBERS.items():
        target = after/lib
        source = after/obj
        members = sp.check_output(["ar","t",before/lib],text=True).splitlines()
        need(members.count(source.name) == 1, "Original membership")
        need(sp.check_output(["ar","p",before/lib,source.name]) == (before/obj).read_bytes(),
             "Wrong archive object")
        shutil.copyfile(before/lib,target)
        sp.run(["ar","rs",target,source],check=True)
        need(sp.check_output(["ar","t",target],text=True).splitlines() == members, "Member list changed")
        need(sp.check_output(["ar","p",target,source.name]) == source.read_bytes(), "Replacement bytes")
        print("PASS replaced",lib,source.name)
    (after/SERVER).parent.mkdir(exist_ok=True)
    for active,dest in [(False,work/"original"),(True,after/SERVER)]:
        cmd = ["/usr/bin/c++","-O3","-DNDEBUG","-o",str(dest)]
        for k in inputs:
            root = after if active and k in MEMBERS else before
            cmd.append(k if k.startswith("-") else str(root/k))
        print(shlex.join(cmd))
        sp.run(cmd,check=True)
        need((sha(dest) == pins[SERVER]) != active, "Original or new link mismatch")
        need((MARK in dest.read_bytes()) == active, "Dense response marker")
        sp.run([dest,"--version"],check=True)
        print("PASS",dest,sha(dest))
    need(all(sha(before/name) == h for name,h in pins.items()), "Inputs changed")
    outputs = {name:sha(after/name) for name in sorted([*MEMBERS,*MEMBERS.values(),SERVER,
                                                       "desktop-server.cpp","desktop-context.cpp"])}
    record = dict(control=pins,candidate=outputs,compile=options,members=MEMBERS,
                  dependencies=deps,link=inputs,baseline=sha(work/"original"))
    with (work/"link.json").open("x") as f:
        json.dump(record, f, sort_keys=True, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
