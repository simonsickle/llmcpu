"""Check x4 prefetch calls through Win64 adapters and inspect x64 COFF unwind entries."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from shutil import which
import struct
import subprocess as sp
import sys
from tempfile import TemporaryDirectory


HINTS = ("t0_2", "t1_6")
SERVER = "build/linux/bin/llama-server"
RUN = ["check-win64","--raw-q4"]
CONTROL = "Win64 ABI mismatch in abi_probe, xmm6 not preserved"
FRAME = "1698fc42b54383a9412ee05287def8efaadb433d35601338257fb22e336d01b2"
SYMBOLS = ("llmcpu_q4raw4_512", *("llmcpu_q4raw4_prefetch_" + tag for tag in HINTS))
FILES = ("scripts/check_win64_abi.py", "tests/win64_abi.S", "tests/win64_abi.c", "tests/q4raw.inc",
         *("src/desktop/"+name for name in ("kquants.S", "kquants_vl.S", "q4rows_512.inc",
                                            "q4rows_512.hpp", "dispatch.cpp")))
ARCH = "x86_64-windows-msvc"
SOURCE = "src/desktop/kquants_vl.S"
COMMAND = ["cc", "-target", ARCH, "-c", SOURCE, "-o", "kquants_vl.obj"]
X4 = {"LLMCPU_Q4_GEMV4": "1"}
CASES = {"disabled": {"LLMCPU_Q4_PREFETCH":"t0_2"}, "plain": X4,
         "invalid": X4 | {"LLMCPU_Q4_PREFETCH":"t0_2 "}}
for tag in HINTS:
    CASES[tag] = X4 | {"LLMCPU_Q4_PREFETCH":tag}
    CASES[tag+"-avx2"] = CASES[tag] | {"LLMCPU_AVX512":"0", "LLMCPU_VNNI":"0"}
BASE = "llmcpu Q4_K dense x4 AVX-512 VNNI"
PROOF = "Raw Q4_K dots, panels and 36 full GGML graphs match stock."
# Stack arguments in R10D and R11, 168 bytes of stack and XMM6..XMM15 saved.
PROLOGUE = bytes.fromhex("448b5424284c8b5c24304881eca8000000")
UNWIND = bytes.fromhex("0152160052f8090049e8080040d807003ac8060034b805002ea8040028980300"
                       "228802001c7801001668000011011500")


def need(ok, label):
    if not ok:
        raise ValueError(label)


def digest(data):
    return sha256(data).hexdigest()


def run(*args):
    return sp.check_output(args, text=True)


def observe(config, build, work, ids):
    # Read the bridge's own coverage bytes at normal shutdown, independently
    # of the dispatch trace. Use the same wrappers, objects and static archives.
    stub = work/"coverage.c"
    stub.write_text('#include <stdio.h>\nextern const unsigned char coverage[];\n'
                    '__attribute__((destructor)) static void show(void) {\n' +
                    ''.join('    if (coverage[%d]) puts("Entered %s");\n' % (i, name)
                            for name, i in ids.items()) + '}\n')
    sp.run([config["CMAKE_C_COMPILER"], "-c", stub, "-o", work/"coverage.o"], check=True)
    objects = [work/(s+".o") for s in ("kquants","kquants_vl","entry","driver","coverage")]
    tests = sorted((build/"CMakeFiles/check-kquants.dir").rglob("*.cpp.o"))
    libs = [build/"llama/ggml/src"/f"libggml{s}.a" for s in ("","-cpu","-base")]
    exe = work/"check-win64"
    sp.run([config["CMAKE_CXX_COMPILER"], "-o", exe, *tests, *objects,
            "-Wl,--start-group", *libs, "-Wl,--end-group", "-ldl", "-pthread", "-lm"], check=True)
    return exe


def bridge(source, work):
    sys.path.insert(0, str(source/"scripts"))
    import check_win64_abi as abi
    need(abi.ROOT == source, "wrong adapter source")
    build = source/"build/linux"
    config = abi.build_config(build)
    abi.link(config, build, work)
    names = (work/"names").read_text().splitlines()
    ids = {name:names.index(name+" win_"+name) for name in SYMBOLS}
    exe = observe(config, build, work, ids)
    env = {k:v for k,v in os.environ.items() if not k.startswith(("LLMCPU_", "GGML_", "LLAMA_"))}
    env.update(LLMCPU_TRACE="1", LLMCPU_STOCK="0")
    bad = sp.run([exe], env=env|{"LLMCPU_ABI_CLOBBER":"1"}, capture_output=True, text=True)
    need(bad.returncode == 90 and bad.stderr.splitlines().count(CONTROL)==1, "clobber missed")
    cases = {}
    for case, flags in CASES.items():
        trial = sp.run([exe, *RUN[1:]], capture_output=True, env=env|flags, text=True, check=True)
        err, out = trial.stderr.splitlines(), trial.stdout.splitlines()
        hits = re.findall(r"^Entered (\d+) of (\d+) Win64 assembly wrappers$", trial.stderr, re.M)
        need(len(hits)==1 and int(hits[0][1])==len(names), "coverage summary")
        if case.endswith("-avx2"):
            need(not any("AVX-512" in line or "VNNI" in line for line in err), "restricted dispatch")
        cases[case] = dict(flags=flags, count=int(hits[0][0]),
            symbols=[s[8:] for s in out if s.startswith("Entered ")],
            markers=[s for s in err if s.startswith(("llmcpu Q4_K dense x4", "llmcpu Q4_K prefetch "))],
            reference=[s for s in out if s==PROOF])
    return dict(command=RUN, adapters=len(names), indices=ids, negative=CONTROL, runs=cases)


def inspect(obj):
    raw = obj.read_bytes()
    need(raw[:2]==b"\x64\x86", "expected AMD64 COFF")
    headers = run("objdump", "-h", obj)
    need("file format pe-x86-64" in headers, "wrong COFF format")
    data = {}
    for name, size, off in re.findall(r"^\s*\d+\s+(\.\w+)\s+(\w+)\s+\w+\s+\w+\s+(\w+) ", headers, re.M):
        data[name] = raw[int(off,16):int(off,16)+int(size,16)]
    symbols = run("nm", "-g", "--defined-only", obj)
    rel = {int(off,16):sec for off,sec in re.findall(r"^(\w+)\s+IMAGE_REL_AMD64_ADDR32NB\s+(\.\w+)\s*$",
             run("objdump","-r","-j",".pdata",obj), re.M)}
    entries = {}
    for name in SYMBOLS:
        pos = re.findall(r"^(\w+) T "+name+r"$",symbols,re.M)
        need(len(pos)==1, name)
        address = int(pos[0],16)
        [(index, end, uw)] = [(12*i,z,u) for i,(a,z,u) in enumerate(struct.iter_unpack("<III",data[".pdata"]))
                              if a==address]
        need([rel[index+j] for j in (0,4,8)] == [".text",".text",".xdata"], "unwind relocations")
        code = data[".text"][address:end]
        need(len(code)==end-address and code.startswith(PROLOGUE) and code.endswith(b"\xc3"),
             "six-argument Windows entry")
        need(data[".xdata"][uw:uw+len(UNWIND)]==UNWIND, "different Windows frame")
        disasm = run("objdump","-d","-Mintel","--disassemble="+name,obj)
        hints = [[kind,addr.replace("*1","")] for kind,addr in re.findall(
                  r"\b(prefetch\w*)\s+(?:BYTE PTR )?\[([^]]+)\]",disasm)]
        need(len(hints)==len(re.findall(r"\bprefetch\w*\s",disasm)), "undecoded hints")
        entries[name] = dict(start=address, end=end, xdata=uw,
                             frame=digest(code[:UNWIND[1]]), code=digest(code), hints=hints)
    return dict(command=COMMAND, normalized=digest(raw[:4]+bytes(4)+raw[8:]),
                sections={k:digest(data[k]) for k in (".text",".pdata",".xdata")},
                unwind=UNWIND.hex(), entries=entries)


def validate(record, pins=None, build=None):
    src = record["source"]
    need(set(src)==set(FILES), "source set")
    need(set(record)=={"source","products","bridge","coff","zig"} and record["zig"], "record headers")
    products = record["products"]
    need(set(products)=={"server","checker","test_object"}, "build products")
    if pins:
        known = {p:h for h,p in (line.split("  ",1) for line in pins.read_text().splitlines())}
        need(all(known[k]==v for k,v in src.items()) and known[SERVER]==products["server"],
             "different launch inputs")
    if build:
        meta = json.loads(build.read_bytes())
        need(products==dict(server=meta["server"],checker=meta["checker"],
                            test_object=meta["units"]["tests/kquants.cpp"]["object"]), "build mismatch")
    b = record["bridge"]
    need(CONTROL==b["negative"] and b["command"]==RUN, "negative or command")
    ids = b["indices"]
    need(set(ids)==set(SYMBOLS) and len(set(ids.values()))==3 and
         all(0<=i<b["adapters"] for i in ids.values()), "missing adapter")
    need(set(b["runs"])==set(CASES), "missing control")
    for case, flags in CASES.items():
        row = b["runs"][case]
        wide = not case.endswith("-avx2")
        enabled = wide and case!="disabled"
        expected = ([BASE] if enabled else []) + ([f"llmcpu Q4_K prefetch {case} AVX-512 VNNI"] if case in HINTS else [])
        active = list(SYMBOLS) if enabled else list(SYMBOLS[1:]) if wide else []
        need(row["symbols"]==active and row["flags"]==flags and row["reference"]==[PROOF] and
             row["markers"]==expected and len(active)<row["count"]<=b["adapters"], (case,row))
    counts = {k:r["count"] for k,r in b["runs"].items()}
    need(counts["t0_2-avx2"]==counts["t1_6-avx2"]<counts["disabled"] and
         all(counts[k]==counts["disabled"]+1 for k in ("plain","invalid",*HINTS)), "entry counts")
    coff = record["coff"]
    need(coff["command"]==COMMAND and coff["unwind"]==UNWIND.hex() and
         set(coff["sections"])=={".text",".pdata",".xdata"}, "COFF identity")
    entries = coff["entries"]
    need(set(entries)==set(SYMBOLS) and {r["frame"] for r in entries.values()}=={FRAME} and
         len({r["code"] for r in entries.values()})==3, "shared frame or distinct loops")
    hashes = [*src.values(), *products.values(), *coff["sections"].values(), coff["normalized"]]
    last = 0
    for name, (tier, distance) in zip(SYMBOLS, ((0,0),(0,2),(1,6))):
        row = entries[name]
        expected = [[f"prefetcht{tier}",f"{base}+{distance*144+delta:#x}"]
                    for base in ("r8","r8+r11","r10","r10+r11") for delta in (16,80)] if distance else []
        need(row["hints"]==expected and last<=row["start"]<row["end"] and row["xdata"]%4==0, name)
        hashes.extend((row["code"],row["frame"]))
        last = row["end"]
    need(all(re.fullmatch(r"[a-f0-9]{64}",s) for s in hashes), "digest")
    return record


def capture(source, zig):
    def files():
        return {name:digest((source/name).read_bytes()) for name in FILES}
    inputs = files()
    tree = source/"build/linux"
    obj, = (tree/"CMakeFiles/check-kquants.dir").rglob("kquants.cpp.o")
    products = dict(server=digest((source/SERVER).read_bytes()),
                    checker=digest((tree/"bin/check-kquants").read_bytes()), test_object=digest(obj.read_bytes()))
    zig = Path(which(zig) or zig).absolute()
    with TemporaryDirectory() as folder:
        w = Path(folder)
        b = bridge(source, w)
        obj = w/COMMAND[-1]
        sp.run([zig,*COMMAND[:-1],obj], cwd=source, check=True)
        coff = inspect(obj)
        need(files()==inputs, "changed ABI inputs")
        return dict(source=inputs, products=products, bridge=b, coff=coff, zig=run(zig,"version").strip())


if __name__=="__main__":
    ap = ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--source", type=Path)
    mode.add_argument("--check", type=Path)
    ap.add_argument("--pins", type=Path)
    ap.add_argument("--build", type=Path, help="Check original build.json including the test object")
    ap.add_argument("--zig", default="zig")
    a = ap.parse_args()
    if a.check:
        validate(json.loads(a.check.read_bytes()), a.pins, a.build)
        print("PASS Win64 adapter and COFF record")
    else:
        result = json.dumps(capture(a.source.resolve(strict=True), a.zig), indent=2, sort_keys=True)
        validate(json.loads(result), a.pins, a.build)
        print(result)
