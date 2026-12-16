"""Inspect targeted Windows x64 code generation for the paired attention prefetch change."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shlex
import subprocess as sp
import sys
from tempfile import TemporaryDirectory

def need(test, message):
    if not test:
        raise SystemExit(message)

def sha(path):
    return sha256(path.read_bytes()).hexdigest()

def compile_once(args, commands, work, source, variant):
    restricted = variant == "restricted"
    desktop = args.repo/"src/desktop"
    flags = ["-I"+str(desktop)]
    path = args.build/source if source.startswith("desktop-") else args.repo/"tests"/source
    use = [cmd for cmd in commands if Path(cmd["file"]).name == source]
    need(len(use)==1, "Need compilation recipe "+source)
    src = Path(use[0]["file"])
    need(src.is_file() and path.is_file(), "Source missing "+source)
    old = args.stage/"src/desktop"
    if source.startswith("desktop-"):
        need(path.samefile(src), "Generated translation unit differs")
        text = path.read_text()
        need(str(old/"grouped_attention.inc") in text, "Wrong generated operator")
        path = work/source
        path.write_text(text.replace(str(old),str(desktop)))
    else:
        need(src.read_bytes()==path.read_bytes(), "Different tests")
    flags += [opt.replace(str(old),str(desktop)) for opt in shlex.split(use[0]["command"])
              if opt.startswith(("-I","-D","-m")) and not opt.startswith(("-D_GNU_SOURCE","-D_XOPEN_SOURCE","-march"))]
    need(not any("LLMCPU_TEST_AVX2_ONLY" in opt for opt in flags), "Use the normal CMake build")
    if restricted:
        flags.append("-DLLMCPU_TEST_AVX2_ONLY")
    out = work/(source+"."+variant+".obj")
    cmd = [sys.executable,"-m","ziglang","c++","-target","x86_64-windows-gnu",
           "-std=c++17","-DNOMINMAX","-DWIN32_LEAN_AND_MEAN","-D_WIN32_WINNT=0x0A00",
           "-Wno-macro-redefined","-O1","-c",*flags,str(path),"-o",str(out)]
    print("INPUT",variant,source,sha(path),flush=True)
    sp.run(cmd,check=True)
    need(out.read_bytes()[:2]==b"d\x86","Unexpected COFF target")
    print("COFF",variant,source,out.stat().st_size,sha(out),flush=True)
    if source.startswith("desktop-"):
        text = sp.check_output(["objdump","-d","-C","--no-show-raw-insn","-M","intel",out],text=True)
        keep = {}
        body = None
        for line in text.splitlines():
            if re.match(r"^[0-9a-f]+ <",line):
                match = re.search(r"::kv512::(scores|values)<(true|false)>",line)
                body = keep.setdefault(match.groups(),[]) if match else None
            if body is not None:
                body.append(line)
        expected = set() if restricted else {(kernel,flag) for kernel in ("scores","values") for flag in ("false","true")}
        need(set(keep)==expected,"Missing or extra AVX-512 specialization "+str(sorted(keep)))
        for (kernel, flag), lines in sorted(keep.items()):
            data = "\n".join(lines)
            hints = data.count("prefetcht0")
            convert = len(re.findall(r"\bvcvtph2ps\s+zmm",data))
            fma = len(re.findall(r"\bvfmadd\d+ps\s+zmm",data))
            need(convert and fma and bool(hints)==(flag=="true"),"Different dispatch "+kernel+"/"+flag)
            print("LOOP",kernel,flag,"convert",convert,"fma",fma,"prefetcht0",hints,flush=True)
        print("SPECIALIZATIONS",variant,len(keep),flush=True)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",required=True,type=Path)
    p.add_argument("--stage",required=True,type=Path)
    p.add_argument("--build",required=True,type=Path)
    args = p.parse_args()
    args.repo, args.stage, args.build = (s.resolve() for s in (args.repo,args.stage,args.build))
    commands = json.loads((args.build/"compile_commands.json").read_bytes())
    for name in ["src/desktop/grouped_attention.inc","src/desktop/kv512.inc","tests/paired_attention.inc","tests/prefetch_attention.inc"]:
        need(sha(args.repo/name)==sha(args.stage/name),"Source divergence "+name)
        print("PIN",name,sha(args.repo/name),flush=True)
    with TemporaryDirectory(dir="/dev/shm") as tmp:
        work = Path(tmp)
        os.environ.update(TMPDIR=tmp,ZIG_GLOBAL_CACHE_DIR=str(work/"global"),ZIG_LOCAL_CACHE_DIR=str(work/"cache"))
        sp.run([sys.executable,"-m","ziglang","c++","--version"],check=True)
        for v in ("wide","restricted"):
            for f in ("desktop-ops.cpp","kquants.cpp"):
                compile_once(args,commands,work,f,v)
    print("PASS four Windows x64 translation units")

if __name__=="__main__":
    main()
