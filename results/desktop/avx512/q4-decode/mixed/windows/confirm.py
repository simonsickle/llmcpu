"""Exercise both four-row kernels through Windows x64 entry points on Linux."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess as sp
import sys
from types import ModuleType

HERE = Path(__file__).resolve().parent
BASE = Path("results/desktop/avx512/q4-decode/four")
FOUR = next(p/BASE for p in HERE.parents if (p/BASE/"windows/confirm.py").is_file())


def helper(path, expected):
    raw = (FOUR/path).read_bytes()
    if sha256(raw).hexdigest()!=expected:
        raise ValueError("Different Windows test helper")
    mod = ModuleType("abi_helper")
    mod.__file__ = str(FOUR/path)
    exec(compile(raw, mod.__file__, "exec"), mod.__dict__)
    return mod


q = helper("windows/confirm.py", "0b6930af1706fc6cf957c48b10705fc361320d66b7f116941bfc3e103b749da2")
abi = helper("prefetch/models/windows/confirm.py", "ba7dc0b3839255d3ed2cadddf1d5323b4392556e28c4391de8f4ce2cc82fcb37")
abi.SYMBOLS = tuple(row[3] for row in q.SETTINGS.values())
abi.FILES += ("tests/kquants.cpp", "src/desktop/CMakeLists.txt", "src/desktop/rows.h")
need = abi.need
CASES = {"off": {}, "q4": {"LLMCPU_Q4_GEMV4": "1"}, "q6": {"LLMCPU_Q6_GEMV": "1"}}
CASES["both"] = CASES["q4"] | CASES["q6"]
CASES["avx2"] = CASES["both"] | {"LLMCPU_AVX512":"0", "LLMCPU_VNNI":"0"}


def observe(config, build, work, ids):
    # The disabled Q6 fixture can decline every product without entering
    # assembly. Exercise a separate, checked byte read in every process.
    stub = work/"coverage.c"
    stub.write_text('#include <stdio.h>\n#include <stdlib.h>\nextern const unsigned char coverage[];\n'
                    'extern unsigned llmcpu_touch(unsigned,const void *,size_t);\n'
                    '__attribute__((constructor)) static void check(void) {\n'
                    '    unsigned char x=147; if (llmcpu_touch(1,&x,1)!=x) abort();\n}\n'
                    '__attribute__((destructor)) static void show(void) {\n' +
                    ''.join('    if (coverage[%d]) puts("Entered %s");\n' % (i,name)
                            for name,i in ids.items())+'}\n')
    sp.run([config["CMAKE_C_COMPILER"],"-c",stub,"-o",work/"coverage.o"],check=True)
    exe = work/"mixed-win64"
    tests = sorted((build/"CMakeFiles/check-kquants.dir").rglob("*.cpp.o"))
    objects = [work/(s+".o") for s in ("kquants","kquants_vl","entry","driver","coverage")]
    libs = [build/"llama/ggml/src"/f"libggml{s}.a" for s in ("","-cpu","-base")]
    sp.run([config["CMAKE_CXX_COMPILER"],"-o",exe,*tests,*objects,"-Wl,--start-group",*libs,
            "-Wl,--end-group","-ldl","-pthread","-lm"],check=True)
    return exe


def bridge(source, work):
    sys.path.insert(0, str(source/"scripts"))
    import check_win64_abi as call
    need(call.ROOT==source, "Different adapter source")
    build = source/"build/linux"
    config = call.build_config(build)
    call.link(config, build, work)
    entries = (work/"names").read_text().splitlines()
    indices = {name:entries.index(f"{name} win_{name}") for name in ("llmcpu_touch",*abi.SYMBOLS)}
    binary = observe(config, build, work, indices)
    env = {k:v for k,v in os.environ.items() if not k.startswith(("LLMCPU_", "GGML_", "LLAMA_"))}
    env.update(LLMCPU_TRACE="1", LLMCPU_STOCK="0")
    bad = sp.run([binary], capture_output=True, text=True, env=env|{"LLMCPU_ABI_CLOBBER":"1"})
    need(bad.returncode==90 and bad.stderr.splitlines().count(abi.CONTROL)==1, "XMM6 control")
    runs = {}
    for kernel, (_, flag, marker, _, proof) in q.SETTINGS.items():
        for tag, flags in CASES.items():
            child = sp.run([binary, flag], capture_output=True, text=True, check=True, env=env|flags)
            out, err = child.stdout.splitlines(), child.stderr.splitlines()
            hits, = re.findall(r"^Entered (\d+) of (\d+) Win64 assembly wrappers$", child.stderr, re.M)
            need(int(hits[1])==len(entries), "Different coverage table")
            if tag=="avx2":
                need(not any("AVX-512" in line or "VNNI" in line for line in err), "Unexpected AVX-512")
            runs[kernel+"-"+tag] = dict(flags=flags, test=flag, count=int(hits[0]), markers=err.count(marker),
                proof=[x for x in out if x==proof], symbols=[x[8:] for x in out if x.startswith("Entered ")])
    return dict(indices=indices, adapters=len(entries), negative=abi.CONTROL, runs=runs)


def validate(record, pins, build):
    need(set(record)=={"source","products","bridge","coff","zig"} and record["zig"], "Report")
    src, products = record["source"], record["products"]
    need(set(src)==set(abi.FILES) and set(products)=={"checker","server","test_object"}, "Build inputs")
    if pins:
        known = {k:h for h,k in (s.split("  ",1) for s in pins.read_text().splitlines())}
        need(src.items()<=known.items() and products["server"]==known[abi.SERVER], "Launch mismatch")
    if build:
        meta = json.loads(build.read_bytes())
        need(products==dict(server=meta["server"],checker=meta["checker"],
                           test_object=meta["units"]["tests/kquants.cpp"]["object"]), "Build mismatch")
    b = record["bridge"]
    idx = b["indices"]
    need(b["negative"]==abi.CONTROL and set(idx)=={"llmcpu_touch",*abi.SYMBOLS} and
         len(set(idx.values()))==3 and all(0<=i<b["adapters"] for i in idx.values()), "Adapter coverage")
    runs = b["runs"]
    need(len(runs)==2*len(CASES), "Run count")
    for kernel, (switch, flag, _, symbol, proof) in q.SETTINGS.items():
        for tag, flags in CASES.items():
            row = runs[kernel+"-"+tag]
            active = tag!="avx2" and flags.get(switch)=="1"
            need(row["test"]==flag and row["proof"]==[proof] and row["flags"]==flags, kernel+" fixture")
            expected = ["llmcpu_touch"] + ([symbol] if active else [])
            need(row["markers"]==int(active) and row["symbols"]==expected and
                 len(expected)<=row["count"]<=b["adapters"], kernel+" dispatch "+tag)
    coff = record["coff"]
    entries = coff["entries"]
    need(set(entries)==set(abi.SYMBOLS) and coff["command"]==abi.COMMAND and coff["unwind"]==abi.UNWIND.hex()
         and set(coff["sections"])=={".text",".xdata",".pdata"}, "COFF identity")
    first, second = sorted(entries.values(),key=lambda x:x["start"])
    need(first["end"]<=second["start"] and first["code"]!=second["code"] and
         first["xdata"]!=second["xdata"], "Overlapping symbols")
    hashes = [*src.values(), *products.values(), *coff["sections"].values(), coff["normalized"]]
    for info in entries.values():
        need(info["frame"]==abi.FRAME and not info["hints"] and info["xdata"]%4==0 and
             0<=info["start"]<info["end"], "Windows frame")
        hashes.append(info["code"])
    need(all(re.fullmatch("[0-9a-f]{64}",x) for x in hashes), "Invalid SHA-256")


if __name__=="__main__":
    ap = ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--source", type=Path)
    mode.add_argument("--check", type=Path)
    ap.add_argument("--pins", type=Path)
    ap.add_argument("--build", type=Path)
    ap.add_argument("--zig", default="zig")
    a = ap.parse_args()
    if a.check:
        validate(json.loads(a.check.read_bytes()),a.pins,a.build)
        print("PASS mixed Win64 entries, controls and COFF records")
    else:
        abi.bridge = bridge
        report = abi.capture(a.source.resolve(strict=True), a.zig)
        validate(report,a.pins,a.build)
        print(json.dumps(report, indent=2, sort_keys=True))
