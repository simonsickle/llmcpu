"""Check the three routed MXFP4 entries through Win64 adapters and in AMD64 COFF."""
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
from types import ModuleType


HERE = Path(__file__).resolve().parent
TEST = HERE.parent if (HERE.parent/"check.cpp").is_file() else HERE.parent/"native"
SERVER = "build/linux/bin/llama-server"
SOURCE = "src/desktop/kquants_vl.S"
COMMAND = ["cc","-target","x86_64-windows-msvc","-c",SOURCE,"-o","kquants_vl.obj"]
FILES = ("scripts/check_win64_abi.py","tests/win64_abi.S","tests/win64_abi.c","tests/kquants.cpp","tests/mxrows.inc",
         *("src/desktop/"+s for s in ("kquants.S","kquants_vl.S","mxrows_512.inc","mxrows_512.hpp","rows.h",
                                        "mxtriple_512.inc","mxtriple_512.hpp","experts.inc","dispatch.cpp")))
CONTROL = "Win64 ABI mismatch in abi_probe, xmm6 not preserved"
SYMBOLS = ("llmcpu_mxt_x8","llmcpu_mxt_w3","llmcpu_mxt_dot")
CHECK = "1fdeefb2313e5e0a224a36145e322526edea3c51da5f6658295620e5834e0a26"
MARKER = "llmcpu MXFP4 triple AVX-512 VNNI"
ON = {"LLMCPU_MX_TRIPLE":"1"}
CASES = {"unset":{},"invalid":{"LLMCPU_MX_TRIPLE":"1 "},"enabled":ON,
         "avx2":ON|{"LLMCPU_AVX512":"0","LLMCPU_VNNI":"0"}}
PROOFS = {"direct":"PASS 4 direct views and 64 signed-byte declines",
          "graphs":"PASS 9 expert graphs and 103680 scaled scores"}
# XMM6..XMM15, no stack arguments. The three-row weight packer is a leaf.
SAVES = bytes.fromhex("c5f8293424c5f8297c2410c57829442420c578294c2430c57829542440c578295c2450"
                      "c57829642460c578296c2470c57829b42480000000c57829bc2490000000")
PROLOGUE = bytes.fromhex("4881eca8000000")+SAVES
EPILOGUE = SAVES.replace(b"\x29",b"\x28")+bytes.fromhex("c5f8774881c4a8000000c3")
UNWIND = "0148160048f809003fe8080036d8070030c806002ab8050024a804001e98030018880200127801000c68000007011500"
OPS = {"llmcpu_mxt_x8":{"vpminsb":8,"vpmaddubsw":8,"vpmaddwd":8,"vcvtph2ps":1},
       "llmcpu_mxt_w3":{"vpshufb":3,"vpermd":3},
       "llmcpu_mxt_dot":{"vpdpbusd":24,"vfmadd231ps":24}}


def need(ok,message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def run(*argv):
    return sp.check_output(argv,text=True)


def observe(source,build,config,work,ids):
    # Include one ordinary byte read as a positive bridge control. Even
    # the completely disabled direct path must exercise one wrapper.
    stub = work/"coverage.c"
    stub.write_text('#include <stdio.h>\n#include <stdlib.h>\nextern const unsigned char coverage[];\n'
                    'extern unsigned llmcpu_touch(unsigned,const void *,size_t);\n'
                    '__attribute__((constructor)) static void check(void) {\n'
                    '    unsigned char x=117; if (llmcpu_touch(1,&x,1)!=x) abort();\n}\n'
                    '__attribute__((destructor)) static void show(void) {\n' +
                    ''.join('    if (coverage[%d]) puts("Entered %s");\n' % (i,name)
                            for name,i in ids.items())+'}\n')
    sp.run([config["CMAKE_C_COMPILER"],"-c",stub,"-o",work/"coverage.o"],check=True)
    # Use the same direct and graph tests, including the link-time call
    # counter, as the Linux study. Only assembly entry points change.
    sys.path.insert(0,str(TEST))
    import native
    need(Path(native.__file__).resolve()==TEST/"native.py","Wrong native verifier")
    (work/"fixtures.inc").write_bytes(native.fixtures(source))
    old = ModuleType("recipe")
    old.__file__ = str(native.PRIOR)
    exec(compile(native.pinned(native.PRIOR,"5189b3258102201c76a8c1254f9f2338d843d0fa91388e36af9a6ea436d19684"),
                 str(native.PRIOR),"exec"),old.__dict__)
    cxx = old.recipe(source,build,json.loads((build/"compile_commands.json").read_bytes()),"tests/kquants.cpp")
    objects = [work/(s+".o") for s in ("kquants","kquants_vl","entry","driver","coverage")]
    archives = [build/"llama/ggml/src"/f"libggml{s}.a" for s in ("-cpu","","-base")]
    exe = work/"mapped-win64"
    sp.run([*cxx,"-std=c++17","-march=x86-64-v3","-I",work,TEST/"check.cpp",*objects,
            "-Wl,--wrap=llmcpu_mxt_dot","-Wl,--start-group",*archives,"-Wl,--end-group",
            "-ldl","-pthread","-lm","-o",exe],check=True,cwd=build)
    return exe


def bridge(source,work):
    sys.path.insert(0,str(source/"scripts"))
    import check_win64_abi as abi
    need(abi.ROOT==source,"Wrong adapter source")
    build = source/"build/linux"
    config = abi.build_config(build)
    abi.link(config,build,work)
    names = (work/"names").read_text().splitlines()
    ids = {name:names.index(name+" win_"+name) for name in ("llmcpu_touch",*SYMBOLS)}
    exe = observe(source,build,config,work,ids)
    env = {k:v for k,v in os.environ.items() if not k.startswith(("LLMCPU_","GGML_","LLAMA_"))}
    env.update(LLMCPU_TRACE="1",LLMCPU_STOCK="0")
    bad = sp.run([exe],env=env|{"LLMCPU_ABI_CLOBBER":"1"},capture_output=True,text=True)
    need(bad.returncode==90 and bad.stderr.splitlines().count(CONTROL)==1,"Clobber missed")
    runs = {}
    for case,flags in CASES.items():
        for mode in PROOFS:
            trial = sp.run([exe,mode,str(int(case=="enabled"))],capture_output=True,
                           env=env|flags,text=True,timeout=120)
            if trial.returncode:
                raise RuntimeError((case,mode,trial.returncode,trial.stdout,trial.stderr))
            counts = re.findall(r"^Entered (\d+) of (\d+) Win64 assembly wrappers$",trial.stderr,re.M)
            need(len(counts)==1 and int(counts[0][1])==len(names),"Bridge coverage counts")
            syms = [x[8:] for x in trial.stdout.splitlines() if x.startswith("Entered ")]
            result = [x for x in trial.stdout.splitlines() if not x.startswith("Entered ")]
            markers = [s for s in trial.stderr.splitlines() if "MXFP4 triple" in s]
            runs[case+"-"+mode] = dict(flags=flags,count=int(counts[0][0]),symbols=syms,
                                       reference=result,markers=markers)
    return dict(adapters=len(names),indices=ids,negative=CONTROL,runs=runs)


def inspect(obj):
    raw = obj.read_bytes()
    need(raw[:2]==b"\x64\x86","AMD64 COFF expected")
    headers = run("objdump","-h",obj)
    need("file format pe-x86-64" in headers,"Wrong COFF format")
    data = {}
    for name,size,off in re.findall(r"^\s*\d+\s+(\.\w+)\s+(\w+)\s+\w+\s+\w+\s+(\w+) ",headers,re.M):
        data[name] = raw[int(off,16):int(off,16)+int(size,16)]
    symbols = run("nm","-g","--defined-only",obj)
    rel = {int(off,16):sec for off,sec in re.findall(r"^(\w+)\s+IMAGE_REL_AMD64_ADDR32NB\s+(\.\w+)\s*$",
           run("objdump","-r","-j",".pdata",obj),re.M)}
    entries = {}
    for name in SYMBOLS:
        address, = [int(h,16) for h in re.findall(r"^(\w+) T "+name+r"$",symbols,re.M)]
        (index,end,uw), = [(12*i,z,u) for i,(a,z,u) in enumerate(struct.iter_unpack("<III",data[".pdata"]))
                           if a==address]
        need([rel[index+j] for j in (0,4,8)]==[".text",".text",".xdata"],"Unwind relocations")
        code = data[".text"][address:end]
        leaf = name=="llmcpu_mxt_w3"
        pro,epi = (b"",bytes.fromhex("c5f877c3")) if leaf else (PROLOGUE,EPILOGUE)
        need(len(code)==end-address and code.startswith(pro) and code.endswith(epi),"Windows entry or return")
        frame = data[".xdata"][uw:uw+(4 if leaf else len(UNWIND)//2)].hex()
        disasm = run("objdump","-d","-Mintel","--start-address="+hex(address),"--stop-address="+hex(end),obj)
        need(not re.search(r"\b(?:push|pop|call)\b",disasm) and len(re.findall(r"\bret\b",disasm))==1,
             "Unexpected stack or transfer")
        if leaf:
            need(not re.search(r"\brsp\b|\b[xyz]mm(?:[6-9]|1[0-5])\b",disasm),"Leaf needs saved state")
        ops = {op:len(re.findall(r"\b"+op+r"\b",disasm)) for op in OPS[name]}
        entries[name] = dict(start=address,end=end,xdata=uw,unwind=frame,code=digest(code),
                             prologue=pro.hex(),epilogue=epi.hex(),operations=ops)
    return dict(command=COMMAND,normalized=digest(raw[:4]+bytes(4)+raw[8:]),
                sections={k:digest(data[k]) for k in (".text",".pdata",".xdata",".rdata")},entries=entries)


def validate(record,pins=None,build=None):
    need(set(record)=={"source","products","bridge","coff","zig","fixture"} and
         record["fixture"]==CHECK and record["zig"],"Wrong record or fixture")
    src,products = record["source"],record["products"]
    need(set(src)==set(FILES) and set(products)=={"server","checker","test_object"},"Wrong input set")
    need(src["src/desktop/mxtriple_512.inc"]=="e1370117270df86c8fb13f4d2e268cf6ed9fb9d600c33bdc3e180ee9c44ceb51"
         and src["src/desktop/mxtriple_512.hpp"]=="b81c160666e60f7261ed044b747e091713abd4cd5b71baa28195c28fb65e285d",
         "Changed triple kernel or panel")
    if pins:
        known = {p:h for h,p in (line.split("  ",1) for line in pins.read_text().splitlines())}
        need(all(known[k]==h for k,h in src.items()) and known[SERVER]==products["server"],
             "Different launch inputs")
    if build:
        meta = json.loads(build.read_bytes())
        need(products==dict(server=meta["server"],checker=meta["checker"],
                            test_object=meta["units"]["tests/kquants.cpp"]["object"]),"Build mismatch")
    b = record["bridge"]
    ids = b["indices"]
    need(b["negative"]==CONTROL and set(ids)=={"llmcpu_touch",*SYMBOLS} and
         len(set(ids.values()))==4 and all(0<=i<b["adapters"] for i in ids.values()),"Missing adapter or control")
    need(set(b["runs"])=={k+"-"+mode for k in CASES for mode in PROOFS},"Missing launch")
    for case,flags in CASES.items():
        for mode,proof in PROOFS.items():
            row = b["runs"][case+"-"+mode]
            expected = ["llmcpu_touch"] + (list(SYMBOLS) if case=="enabled" else [])
            need(row["flags"]==flags and row["reference"]==[proof] and row["symbols"]==expected and
                 row["markers"]==([MARKER] if case=="enabled" else []) and
                 len(expected)<=row["count"]<=b["adapters"],(case,mode,row))
    coff = record["coff"]
    need(coff["command"]==COMMAND and set(coff["sections"])=={".text",".pdata",".xdata",".rdata"} and
         set(coff["entries"])==set(SYMBOLS),"COFF inventory")
    hashes = [*src.values(),*products.values(),*coff["sections"].values(),coff["normalized"]]
    last = 0
    for name in SYMBOLS:
        row = coff["entries"][name]
        leaf = name=="llmcpu_mxt_w3"
        need(last<=row["start"]<row["end"] and row["xdata"]%4==0 and row["start"]%32==0 and
             row["operations"]==OPS[name] and row["unwind"]==("01000000" if leaf else UNWIND) and
             row["prologue"]==("" if leaf else PROLOGUE.hex()) and
             row["epilogue"]==("c5f877c3" if leaf else EPILOGUE.hex()),"Windows frame or operations "+name)
        last = row["end"]
        hashes.append(row["code"])
    need(len(set(hashes[-3:]))==3 and all(re.fullmatch("[0-9a-f]{64}",h) for h in hashes),"Invalid hashes")
    return record


def capture(source,zig):
    def files():
        return {name:digest((source/name).read_bytes()) for name in FILES}
    inputs = files()
    tree = source/"build/linux"
    obj, = (tree/"CMakeFiles/check-kquants.dir").rglob("kquants.cpp.o")
    products = dict(server=digest((source/SERVER).read_bytes()),
                    checker=digest((tree/"bin/check-kquants").read_bytes()),test_object=digest(obj.read_bytes()))
    zig = Path(which(zig) or zig).absolute()
    fixture = digest((TEST/"check.cpp").read_bytes())
    need(fixture==CHECK,"Unexpected direct or graph tests")
    with TemporaryDirectory() as folder:
        w = Path(folder)
        b = bridge(source,w)
        obj = w/COMMAND[-1]
        sp.run([zig,*COMMAND[:-1],obj],cwd=source,check=True)
        coff = inspect(obj)
        need(files()==inputs and digest((TEST/"check.cpp").read_bytes())==fixture,"Changed ABI inputs")
        return dict(source=inputs,products=products,bridge=b,coff=coff,fixture=fixture,zig=run(zig,"version").strip())


if __name__=="__main__":
    ap = ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--source",type=Path)
    mode.add_argument("--check",type=Path)
    ap.add_argument("--pins",type=Path)
    ap.add_argument("--build",type=Path)
    ap.add_argument("--zig",default="zig")
    a = ap.parse_args()
    if a.check:
        validate(json.loads(a.check.read_bytes()),a.pins,a.build)
        print("PASS Win64 adapter and COFF record")
    else:
        result = json.dumps(capture(a.source.resolve(strict=True),a.zig),indent=2,sort_keys=True)
        validate(json.loads(result),a.pins,a.build)
        print(result)
