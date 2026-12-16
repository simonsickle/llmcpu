"""Exercise mapped Q8_0 Win64 entry points and inspect their Windows unwind records."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shlex
from shutil import which
import struct
import subprocess as sp
import sys
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent
TEST = HERE.parent if (HERE.parent/"check.cpp").is_file() else HERE.parent/"native"
SERVER = "build/linux/bin/llama-server"
SOURCE = "src/desktop/kquants_vl.S"
ARCH = "x86_64-windows-msvc"
COMMAND = ["cc","-target",ARCH,"-c",SOURCE,"-o","kquants_vl.obj"]
FILES = ("scripts/check_win64_abi.py","tests/win64_abi.S","tests/win64_abi.c",
         "tests/kquants.cpp","tests/rows_512.inc",
         *("src/desktop/"+name for name in ("kquants.S","kquants_vl.S","rows.h","cpu.hpp",
                                             "rows_512.inc","rows_512.hpp","dispatch.cpp")))
CONTROL = "Win64 ABI mismatch in abi_probe, xmm6 not preserved"
TAGS = ("t0_8","t1_16","unroll")
BASE = "llmcpu_rows8_1"
SYMBOLS = (BASE, *(BASE+"_"+tag for tag in TAGS))
FLAG = "LLMCPU_Q8_PREFETCH"
PROOFS = {
    "pages":"PASS 165 guarded views with bounded final calls",
    "direct":"PASS dense, routed, padded, signed and tail checks",
    "graphs":"PASS 6 GGML graphs with exact singleton counts",
}
KERNEL = "a1a16123055061368941e67243ce34046b27d1da5a26f034986ccc41a1aa52a2"
CHECK = "6354512e75536b4ae2212d30c87763b8d8d00e9c7af135ba9a12e9db02e28ec8"
# Fifth argument at RSP+40, 168 stack bytes, low halves of XMM6..XMM15 saved.
SAVES = bytes.fromhex("c5f8293424c5f8297c2410c57829442420c578294c2430c57829542440c578295c2450"
                      "c57829642460c578296c2470c57829b42480000000c57829bc2490000000")
PROLOGUE = bytes.fromhex("4c8b5424284881eca8000000")+SAVES
EPILOGUE = SAVES.replace(b"\x29",b"\x28")+bytes.fromhex("c5f8774881c4a8000000c3")
UNWIND = "014d16004df8090044e808003bd8070035c806002fb8050029a80400239803001d88020017780100116800000c011500"
OPS = ("vpdpbusd","vfmadd231ps","vmulps","vsubps","vcvtph2ps")


def need(ok,message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def run(*argv):
    return sp.check_output(argv,text=True)


def cases():
    yield "guard",{},["pages","0","1"],["llmcpu_touch",*SYMBOLS],[]
    modes = {"unset":{}, "zero":{FLAG:"0"}, "empty":{FLAG:""}, "invalid":{FLAG:"t0_16"},
             "suffix":{FLAG:"t0_8 "}, **{tag:{FLAG:tag} for tag in TAGS}}
    for key,flags in modes.items():
        selected = TAGS.index(key)+1 if key in TAGS else 0
        entries = ["llmcpu_touch",BASE]
        markers = []
        if selected:
            entries.append(SYMBOLS[selected])
            markers.append(f"llmcpu Q8_0 prefetch {key} AVX-512 VNNI")
        for mode in ("direct","graphs"):
            yield key+"-"+mode,flags,[mode,str(selected),"1"],entries,markers
    disabled = {
        "stock":{FLAG:"t0_8","LLMCPU_STOCK":"1"},
        "vl":{FLAG:"t1_16","LLMCPU_AVX512":"256"},
        "vnni-off":{FLAG:"unroll","LLMCPU_VNNI":"0"},
        "pairs-off":{FLAG:"t1_16","LLMCPU_NO_PAIRS":"1"},
        "sgemm-off":{FLAG:"t0_8","LLMCPU_NO_SGEMM":"1"},
        "offsets-off":{FLAG:"t1_16","LLMCPU_NO_OFFSETS":"1"},
        "groups-off":{FLAG:"unroll","LLMCPU_NO_GROUPS":"1"},
        "stream":{FLAG:"t0_8","LLMCPU_STREAM_ROWS":"1"},
        **{"avx2-"+tag:{FLAG:tag,"LLMCPU_AVX512":"0","LLMCPU_VNNI":"0"} for tag in TAGS},
    }
    for key,flags in disabled.items():
        yield key+"-graphs",flags,["graphs","0","0"],["llmcpu_touch"],[]


def observe(source,build,config,work,ids):
    # A known byte read exercises a wrapper even if all Q8 switches are off.
    stub = work/"coverage.c"
    stub.write_text('#include <stdio.h>\n#include <stdlib.h>\nextern const unsigned char coverage[];\n'
                    'extern unsigned llmcpu_touch(unsigned,const void *,size_t);\n'
                    '__attribute__((constructor)) static void check(void) {\n'
                    '    unsigned char x=117; if (llmcpu_touch(1,&x,1)!=x) abort();\n}\n'
                    '__attribute__((destructor)) static void show(void) {\n' +
                    ''.join('    if (coverage[%d]) puts("Entered %s");\n' % (i,name)
                            for name,i in ids.items())+'}\n')
    sp.run([config["CMAKE_C_COMPILER"],"-c",stub,"-o",work/"coverage.o"],check=True)
    # Reuse the Linux graph fixture and its four link-time call counters.
    sys.path.insert(0,str(TEST))
    import native
    need(Path(native.__file__).resolve()==TEST/"native.py","Wrong native verifier")
    body = native.fixtures()
    need(digest(body)=="17f789e1d0f89e7c6370eba4a4082d0befd674a05db18912f54b1b6d6a0b6a19",
         "Different protected memory tests")
    (work/"fixtures.inc").write_bytes(body)
    rows = json.loads((build/"compile_commands.json").read_bytes())
    row, = [r for r in rows if Path(r["file"]).resolve()==source/"tests/kquants.cpp"]
    argv = shlex.split(row["command"])
    pos = argv.index("-o")
    need(Path(row["directory"]).resolve()==build and argv[pos+2:]==["-c",row["file"]] and
         "-DLLMCPU_TEST_AVX2_ONLY" not in argv,"Expected ordinary check-kquants compile")
    objects = [work/(s+".o") for s in ("kquants","kquants_vl","entry","driver","coverage")]
    archives = [build/"llama/ggml/src"/f"libggml{s}.a" for s in ("-cpu","","-base")]
    exe = work/"q8-win64"
    sp.run([*argv[:pos],"-std=c++17","-march=x86-64-v3","-I",work,TEST/"check.cpp",*objects,
            *("-Wl,--wrap="+s for s in SYMBOLS),"-Wl,--start-group",*archives,"-Wl,--end-group",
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
    for case,flags,args,entries,markers in cases():
        trial = sp.run([exe,*args],capture_output=True,env=env|flags,text=True,timeout=120)
        if trial.returncode:
            raise RuntimeError((case,trial.returncode,trial.stdout,trial.stderr))
        counts = re.findall(r"^Entered (\d+) of (\d+) Win64 assembly wrappers$",trial.stderr,re.M)
        need(len(counts)==1 and int(counts[0][1])==len(names),"Bridge coverage counts")
        actual = [x[8:] for x in trial.stdout.splitlines() if x.startswith("Entered ")]
        result = [x for x in trial.stdout.splitlines() if not x.startswith("Entered ")]
        trace = [s for s in trial.stderr.splitlines() if "Q8_0 prefetch" in s]
        need(actual==entries and trace==markers and result==[PROOFS[args[0]]],
             (case,actual,trace,result))
        runs[case] = dict(flags=flags,command=args,count=int(counts[0][0]),symbols=actual,
                          reference=result,markers=trace)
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
        need(len(code)==end-address and code.startswith(PROLOGUE) and code.endswith(EPILOGUE),
             "Wrong stack argument, register saves or restores")
        frame = data[".xdata"][uw:uw+len(UNWIND)//2].hex()
        disasm = run("objdump","-d","-Mintel","--start-address="+hex(address),"--stop-address="+hex(end),obj)
        need(not re.search(r"\b(?:push|pop|call)\b",disasm) and len(re.findall(r"\bret\b",disasm))==1,
             "Unexpected stack or transfer")
        hints = [[kind,addr.replace("*1","")] for kind,addr in re.findall(
                 r"\b(prefetch\w*)\s+(?:BYTE PTR )?\[([^]]+)\]",disasm)]
        need(len(hints)==len(re.findall(r"\bprefetch\w*\s",disasm)),"Undecoded hints")
        ops = {op:len(re.findall(r"\b"+op+r"\b",disasm)) for op in OPS}
        entries[name] = dict(start=address,end=end,xdata=uw,unwind=frame,code=digest(code),
                             prologue=PROLOGUE.hex(),epilogue=EPILOGUE.hex(),operations=ops,hints=hints)
    return dict(command=COMMAND,normalized=digest(raw[:4]+bytes(4)+raw[8:]),
                sections={k:digest(data[k]) for k in (".text",".pdata",".xdata",".rdata")},entries=entries)


def check_object(coff):
    need(coff["command"]==COMMAND and set(coff["sections"])=={".text",".pdata",".xdata",".rdata"} and
         set(coff["entries"])==set(SYMBOLS),"COFF inventory")
    hashes = [*coff["sections"].values(),coff["normalized"]]
    last = 0
    for name,blocks in zip(SYMBOLS,(0,8,16,0),strict=True):
        row = coff["entries"][name]
        expected = []
        if blocks:
            hint = "prefetcht0" if blocks==8 else "prefetcht1"
            expected = [[hint,f"{reg}{pitch}+{34*blocks:#x}"]
                        for reg in ("r8","rax","rax","rax") for pitch in ("","+r10")]
        ops = dict.fromkeys(OPS,4 if name==BASE else 8)
        need(last<=row["start"]<row["end"] and row["xdata"]%4==0 and row["start"]%32==0 and
             row["operations"]==ops and row["unwind"]==UNWIND and row["prologue"]==PROLOGUE.hex() and
             row["epilogue"]==EPILOGUE.hex() and row["hints"]==expected,("Frame, arithmetic or hints",name,row))
        last = row["end"]
        hashes.append(row["code"])
    need(len(set(hashes[-4:]))==4,"Non-distinct kernels")
    return hashes


def validate(record,pins=None,build=None):
    need(set(record)=={"source","products","bridge","coff","zig","fixture"} and
         record["fixture"]==CHECK and record["zig"],"Wrong record or fixture")
    src,products = record["source"],record["products"]
    need(set(src)==set(FILES) and set(products)=={"server","checker","test_object"},"Wrong input set")
    need(src["src/desktop/rows_512.inc"]==KERNEL,"Different Q8_0 assembly")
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
         len(set(ids.values()))==5 and all(type(i) is int and 0<=i<b["adapters"] for i in ids.values()),
         "Missing adapter or control")
    need(set(b["runs"])=={case[0] for case in cases()},"Missing launch")
    for case,flags,args,entries,markers in cases():
        row = b["runs"][case]
        need(row["flags"]==flags and row["command"]==args and row["reference"]==[PROOFS[args[0]]] and
             row["symbols"]==entries and row["markers"]==markers and
             type(row["count"]) is int and len(entries)<=row["count"]<=b["adapters"],(case,row))
    hashes = [*src.values(),*products.values(),*check_object(record["coff"]),record["fixture"]]
    need(all(re.fullmatch("[0-9a-f]{64}",h) for h in hashes),"Invalid hashes")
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
    need(fixture==CHECK,"Unexpected page or graph tests")
    with TemporaryDirectory() as folder:
        w = Path(folder)
        b = bridge(source,w)
        obj = w/COMMAND[-1]
        sp.run([zig,*COMMAND[:-1],obj],cwd=source,check=True)
        coff = inspect(obj)
        need(files()==inputs and digest((TEST/"check.cpp").read_bytes())==fixture,"Changed ABI inputs")
        return dict(source=inputs,products=products,bridge=b,coff=coff,fixture=fixture,zig=run(zig,"version").strip())


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--source",type=Path)
    mode.add_argument("--check",type=Path)
    parser.add_argument("--pins",type=Path)
    parser.add_argument("--build",type=Path)
    parser.add_argument("--zig",default="zig")
    args = parser.parse_args()
    if args.check:
        validate(json.loads(args.check.read_bytes()),args.pins,args.build)
        print("PASS Win64 adapter and COFF record")
    else:
        result = json.dumps(capture(args.source.resolve(strict=True),args.zig),indent=2,sort_keys=True)
        validate(json.loads(result),args.pins,args.build)
        print(result)
