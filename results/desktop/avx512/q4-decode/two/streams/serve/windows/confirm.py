"""Check both Q4_K two-input Win64 entries, their common stack frame and the shared final group."""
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
from tempfile import TemporaryDirectory
from types import ModuleType


HERE = Path(__file__).resolve().parent
TEST = HERE.parent if (HERE.parent/"check.cpp").is_file() else HERE.parent/"native"
SERVER = "build/linux/bin/llama-server"
SOURCE = "src/desktop/kquants_vl.S"
COMMAND = ["cc","-target","x86_64-windows-msvc","-c",SOURCE,"-o","kquants_vl.obj"]
FILES = ("scripts/check_win64_abi.py","tests/win64_abi.S","tests/win64_abi.c",
         "tests/kquants.cpp","tests/q4raw.inc",*("src/desktop/"+s for s in
            ("kquants.S","kquants_vl.S","q4rows_512.inc","q4rows_512.hpp","cpu.hpp",
             "rows.h","matrix.cpp","dispatch.cpp")))
KERNEL = "979f6d28720e5da4ad0d85ecb69d45391bbcfeaa28908f42e3c8abf1de4c3804"
ADAPTER = "84ede35a4af42974f567399ff51338265ec3b4311a532a37130212bdf01148b5"
CONTROL = "Win64 ABI mismatch in abi_probe, xmm6 not preserved"
SPLIT,HINT = "llmcpu_q4dual_split","llmcpu_q4dual_t0_2"
SYMBOLS = ("llmcpu_q4rows_pack2","llmcpu_q4rows_2",SPLIT,HINT)
SIZES = {SPLIT:0x774,HINT:0x7be}
TABLES = "277a64c2cedf534fb7f7aad256da1ec5291e235c4e2ff221175c3a0f3975d60d"
# Load rows from [rsp+40] and the second destination from [rsp+48].
# Reserve 168 bytes, including ten 16-byte nonvolatile register saves.
SAVES = bytes.fromhex("c5f8293424c5f8297c2410c57829442420c578294c2430c57829542440c578295c2450"
                      "c57829642460c578296c2470c57829b42480000000c57829bc2490000000")
PROLOGUE = bytes.fromhex("448b5424284c8b5c24304881eca8000000")+SAVES
EPILOGUE = SAVES.replace(b"\x29",b"\x28")+bytes.fromhex("c5f8774881c4a8000000c3")
# Version 1, 82 prologue bytes, 22 code slots. Ten UWOP_SAVE_XMM128
# operations in reverse order followed by UWOP_ALLOC_LARGE (21*8).
UNWIND = bytes.fromhex("0152160052f8090049e8080040d807003ac8060034b805002ea8040028980300"
                       "228802001c7801001668000011011500")
# Branch sites are relative to their own function. Targets use the start
# of split as a common origin. All three cross-entry branches land at
# its loop initialization, after both the prologue and the shared setup.
BRANCHES = {
    SPLIT:[[0x647,"jne",0xe0],[0x722,"jne",0x94]],
    HINT:[[0x9b,"jg",0x94],[0xa8,"je",0x94],[0x689,"jne",0x860],
          [0x767,"je",0x94],[0x76d,"jmp",0x82e]],
}
HINTS = [f"prefetcht0 BYTE PTR [{ptr}+{offset:#x}]" for ptr in ("r8","r8+r10","rax","rax+r10")
         for offset in (304,368)]


def need(ok,reason):
    if not ok:
        raise ValueError(reason)


def digest(data):
    return sha256(data).hexdigest()


def run(*args):
    return sp.check_output(args,text=True)


def sections(path,raw):
    headers = run("objdump","-h",path)
    out = {}
    for key,size,addr,off in re.findall(r"^\s*\d+\s+(\.\w+)\s+(\w+)\s+(\w+)\s+\w+\s+(\w+) ",headers,re.M):
        n = int(off,16)
        out[key] = int(addr,16),raw[n:n+int(size,16)]
    return out


def relocations(path,section):
    return {int(pos,16):(op,name) for pos,op,name in
            re.findall(r"^(\w+)\s+(IMAGE_REL_AMD64_\w+)\s+(\S+)",run("objdump","-r","-j",section,path),re.M)}


def instructions(path,coff):
    """Compare the linked Win64 bridge with the Windows COFF payloads."""
    raw = path.read_bytes()
    need(raw.startswith(b"\x64\x86" if coff else b"\x7fELF\x02\x01"),"Wrong x86-64 binary")
    data = sections(path,raw)
    text_va,text = data[".text"]
    rva,tables = data[".rdata" if coff else ".rodata"]
    if coff:
        pdata = list(struct.iter_unpack("<III",data[".pdata"][1]))
        pr = relocations(path,".pdata")
        tr = relocations(path,".text")
    symbols = run("nm","-g","--defined-only",path)
    kernels,frames = {},{}
    for name,size in SIZES.items():
        symbol = name if coff else "win_"+name
        start, = [int(n,16) for n in re.findall(r"^(\w+) T "+symbol+r"$",symbols,re.M)]
        if name==SPLIT:
            origin = start
        need(start==origin+(0 if name==SPLIT else 0x780) and start%32==0,"Unexpected entry placement")
        end = start+size
        if coff:
            (i,last,offset), = [(12*j,b,u) for j,(a,b,u) in enumerate(pdata) if a==start]
            need(last==end and offset%4==0 and
                 all(pr[i+k]==("IMAGE_REL_AMD64_ADDR32NB",s) for k,s in
                     ((0,".text"),(4,".text"),(8,".xdata"))),"Function bounds or unwind relocations")
            frame = data[".xdata"][1][offset:offset+len(UNWIND)]
            need(frame==UNWIND,"Different unwind information")
            frames[name] = dict(start=start,end=end,xdata=offset,unwind=frame.hex())
        code = text[start-text_va:end-text_va]
        need(len(code)==size and code.startswith(PROLOGUE) and code.endswith(EPILOGUE),
             "Wrong stack arguments, nonvolatile saves or return")
        listing = run("objdump","-dw","-Mintel","--start-address="+hex(start),"--stop-address="+hex(end),path)
        branches,hints = [],[]
        normalized,constants = bytearray(),bytearray()
        used = set()
        for line in listing.splitlines():
            if not re.match(r"\s*[0-9a-f]+:\t",line):
                continue
            address,blob,op = line.split("\t")
            pc = int(address[:-1],16)
            insn = bytes.fromhex(blob)
            need(pc==start+len(normalized) and code[pc-start:pc-start+len(insn)]==insn,"Disassembly mismatch")
            op = " ".join(op.split("#")[0].split())
            if start+len(PROLOGUE)<=pc<end-len(EPILOGUE):
                need(not re.search(r"\b(?:[er]sp|push|pop|call|ret)\b",op),"Stack change inside shared body")
            if op.startswith("j"):
                kind,dest = op.split()[:2]
                branches.append([pc-start,kind,int(dest,16)-origin])
            if op.startswith("prefetch"):
                hints.append(op.replace("*1",""))
            if "[rip" in op:
                need("ZMMWORD PTR" in op and len(insn)==10,"Unexpected table load")
                pos = pc+len(insn)-4
                if coff:
                    need(tr[pos]==("IMAGE_REL_AMD64_REL32",".rdata"),"Table relocation")
                    loc = int.from_bytes(insn[-4:],"little")
                else:
                    loc = pos+4+int.from_bytes(insn[-4:],"little",signed=True)-rva
                need(0<=loc<=len(tables)-64 and (rva+loc)%64==0,"Constant bounds")
                constants.extend(tables[loc:loc+64])
                used.add(pos)
                insn = insn[:-4]+bytes(4)
            # GAS and LLVM fill the same alignment gap with different NOPs.
            if "nop" in op.split() or op=="xchg ax,ax":
                insn = bytes(len(insn))
            normalized.extend(insn)
        need(len(normalized)==size and len(used)==17 and digest(constants)==TABLES,"Instruction or table coverage")
        if coff:
            need({p for p in tr if start<=p<end}==used,"Unexpected text relocation")
        need(branches==BRANCHES[name] and hints==(HINTS if name==HINT else []),"Traversal or shared exit")
        kernels[name] = dict(size=size,sha256=digest(normalized),tables=digest(constants),
                             branches=branches,hints=hints)
    if not coff:
        return kernels
    return dict(command=COMMAND,normalized=digest(raw[:4]+bytes(4)+raw[8:]),frames=frames,kernels=kernels,
                sections={k:digest(data[k][1]) for k in (".text",".rdata",".pdata",".xdata")})


CODE = {SPLIT:"26e65ac402354911b34647507d5bfb4d3a0f9eba947d24697ea66aa3bbe04696",
        HINT:"18cd8037588ec8d6846d550967da608934316f9fb324dcbcfa299ccae510bdd2"}
FIXTURE = {"native.py":"d8c830f87da92ae5f5fe0772424315ff89a7b7d98d27692a5fe8417f9b246dac",
           "check.cpp":"de0c8d56bebe5f142df1b1d2197f590674ce466738dd0e797abcf469fea22981",
           "fixtures.inc":"faf76347975fb2f60f11dbc85bd85b47a0109f13899b78388d8d8b073034d858"}


def module(path,expected):
    raw = path.read_bytes()
    need(digest(raw)==expected,"Changed verifier "+path.name)
    m = ModuleType(path.stem)
    m.__file__ = str(path)
    exec(compile(raw,m.__file__,"exec"),m.__dict__)
    return m


native = module(TEST/"native.py",FIXTURE["native.py"])
need(native.SYMBOLS==SYMBOLS,"Unexpected wrapper names")


def fixtures():
    body = native.fixtures()
    need(digest(body)==FIXTURE["fixtures.inc"] and digest((TEST/"check.cpp").read_bytes())==FIXTURE["check.cpp"],
         "Changed protected views or graphs")
    return body


def cases():
    yield "guard",{},["pages","0","1"],["llmcpu_touch",*SYMBOLS],[],native.PAGES
    for label,flags in native.CONTROLS.items():
        index = native.selected(label)
        wide = label in native.WIDE
        # Disabling SGEMM leaves the original two-input expert route available.
        active = ["llmcpu_touch"]
        if wide or label=="sgemm-off":
            active.extend(SYMBOLS[:2])
        markers = []
        if index:
            active.append(SYMBOLS[index+1])
            if flags.get("LLMCPU_TRACE","1")=="1":
                markers.append(f"llmcpu Q4_K two {native.NAMES[index]} AVX-512 VNNI")
        if wide:
            yield label+"-direct",flags,["direct",str(index),"1"],active,markers,native.DIRECT
        yield label+"-graphs",flags,["graphs",str(index),str(int(wide))],active,markers,native.GRAPHS


def observe(source,build,config,work,ids):
    # Read the adapter's own coverage bytes at shutdown, independently
    # of the fixture's linker counters and the dispatcher's trace.
    stub = work/"coverage.c"
    stub.write_text('#include <stdio.h>\n#include <stdlib.h>\nextern const unsigned char coverage[];\n'
                    'extern unsigned llmcpu_touch(unsigned,const void *,size_t);\n'
                    '__attribute__((constructor)) static void check(void) {\n'
                    '    unsigned char x=117; if (llmcpu_touch(1,&x,1)!=x) abort();\n}\n'
                    '__attribute__((destructor)) static void show(void) {\n' +
                    ''.join('    if (coverage[%d]) puts("Entered %s");\n' % (i,name)
                            for name,i in ids.items())+'}\n')
    sp.run([config["CMAKE_C_COMPILER"],"-c",stub,"-o",work/"coverage.o"],check=True)
    (work/"fixtures.inc").write_bytes(fixtures())
    rows = json.loads((build/"compile_commands.json").read_bytes())
    row, = [r for r in rows if (Path(r["directory"])/r["file"]).resolve()==source/"tests/kquants.cpp"]
    argv = shlex.split(row["command"])
    pos = argv.index("-o")
    need(Path(row["directory"]).resolve()==build and argv[pos+2:]==["-c",row["file"]] and
         "-DLLMCPU_TEST_AVX2_ONLY" not in argv,"Expected ordinary check-kquants compile")
    objects = [work/(s+".o") for s in ("kquants","kquants_vl","entry","driver","coverage")]
    archives = [build/"llama/ggml/src"/f"libggml{s}.a" for s in ("-cpu","","-base")]
    exe = work/"two-win64"
    sp.run([*argv[:pos],"-std=c++17","-march=x86-64-v3","-I",work,TEST/"check.cpp",*objects,
            *("-Wl,--wrap="+s for s in SYMBOLS),"-Wl,--start-group",*archives,"-Wl,--end-group",
            "-ldl","-pthread","-lm","-o",exe],check=True,cwd=build)
    return exe


def bridge(source,work):
    abi = module(source/FILES[0],ADAPTER)
    build = source/"build/linux"
    config = abi.build_config(build)
    abi.link(config,build,work)
    names = (work/"names").read_text().splitlines()
    ids = {name:names.index(name+" win_"+name) for name in ("llmcpu_touch",*SYMBOLS)}
    exe = observe(source,build,config,work,ids)
    kernels = instructions(exe,False)
    env = {k:v for k,v in os.environ.items() if not k.startswith(("LLMCPU_","GGML_","LLAMA_"))}
    env.update(LLMCPU_TRACE="1",LLMCPU_STOCK="0")
    bad = sp.run([exe],env=env|{"LLMCPU_ABI_CLOBBER":"1"},capture_output=True,text=True)
    need(bad.returncode==90 and bad.stderr.splitlines().count(CONTROL)==1,"Missed XMM6 clobber")
    runs = {}
    for case,flags,args,entries,markers,proof in cases():
        trial = sp.run([exe,*args],env=env|flags,capture_output=True,text=True,timeout=120)
        if trial.returncode:
            raise RuntimeError((case,trial.returncode,trial.stdout,trial.stderr))
        counts = re.findall(r"^Entered (\d+) of (\d+) Win64 assembly wrappers$",trial.stderr,re.M)
        need(len(counts)==1 and int(counts[0][1])==len(names),"Different adapter count")
        entered = [s[8:] for s in trial.stdout.splitlines() if s.startswith("Entered ")]
        result = [s for s in trial.stdout.splitlines() if not s.startswith("Entered ")]
        trace = [s for s in trial.stderr.splitlines() if "Q4_K two" in s]
        need((entered,result,trace)==(entries,[proof],markers),(case,entered,result,trace))
        runs[case] = dict(flags=flags,command=args,count=int(counts[0][0]),symbols=entered,
                          markers=trace,reference=result)
    return dict(kernels=kernels,negative=CONTROL,adapters=len(names),indices=ids,runs=runs)


def check_object(coff,kernels):
    need(set(coff)=={"command","normalized","frames","kernels","sections"} and coff["command"]==COMMAND
         and set(coff["sections"])=={".text",".rdata",".pdata",".xdata"} and set(coff["frames"])==set(SIZES),
         "Unexpected COFF inventory")
    expected = {s:dict(size=n,sha256=CODE[s],tables=TABLES,branches=BRANCHES[s],
                       hints=HINTS if s==HINT else []) for s,n in SIZES.items()}
    need(kernels==expected==coff["kernels"],"Different linked code, branches, hints or tables")
    origin = coff["frames"][SPLIT]["start"]
    for name,row in coff["frames"].items():
        need(set(row)=={"start","end","xdata","unwind"} and 0<=row["start"]<row["end"]
             and row["start"]==origin+(0 if name==SPLIT else 0x780) and row["start"]%32==0
             and row["end"]-row["start"]==SIZES[name] and row["xdata"]>=0 and row["xdata"]%4==0
             and row["unwind"]==UNWIND.hex(),"Wrong bounds or unwind record for "+name)


def validate(record,pins=None,build=None):
    need(set(record)=={"source","products","bridge","coff","zig","fixture"} and
         record["fixture"]==FIXTURE and record["zig"],"Record or fixture identity")
    fixtures()
    src,products = record["source"],record["products"]
    need(set(src)==set(FILES) and src[FILES[0]]==ADAPTER and src["src/desktop/q4rows_512.inc"]==KERNEL
         and set(products)=={"server","checker","test_object"},"Wrong source or product inventory")
    if pins:
        known = {p:h for h,p in (line.split("  ",1) for line in pins.read_text().splitlines())}
        need(src.items()<=known.items() and known[SERVER]==products["server"],"Different launch files")
    if build:
        meta = json.loads(build.read_bytes())
        need(products==dict(server=meta["server"],checker=meta["checker"],
                            test_object=meta["units"]["tests/kquants.cpp"]["object"]),"Build mismatch")
        for name in SIZES:
            entry = meta["identity"]["functions"][name]
            need(entry["tables_sha256"]==TABLES and entry["table_reads"]==17,"Different Linux tables")
    b = record["bridge"]
    ids = b["indices"]
    need(set(b)=={"adapters","indices","kernels","negative","runs"} and b["negative"]==CONTROL and
         set(ids)=={"llmcpu_touch",*SYMBOLS} and len(set(ids.values()))==5 and
         all(type(i) is int and 0<=i<b["adapters"] for i in ids.values()) and
         [ids[k] for k in sorted(ids)]==sorted(ids.values()),"Bridge identity or control")
    need(set(b["runs"])=={case[0] for case in cases()},"Missing launch")
    for case,flags,args,entries,markers,proof in cases():
        row = b["runs"][case]
        need(type(row["count"]) is int and len(entries)<=row["count"]<=b["adapters"] and
             row==dict(flags=flags,command=args,count=row["count"],symbols=entries,
                       markers=markers,reference=[proof]),(case,row))
    coff = record["coff"]
    check_object(coff,b["kernels"])
    hashes = [*src.values(),*products.values(),coff["normalized"],*coff["sections"].values()]
    need(all(re.fullmatch("[0-9a-f]{64}",h) for h in hashes),"Invalid digests")
    return record


def capture(source,zig):
    tree = source/"build/linux"
    obj, = (tree/"CMakeFiles/check-kquants.dir").rglob("kquants.cpp.o")
    def snapshot():
        return ({name:digest((source/name).read_bytes()) for name in FILES},
                dict(server=digest((source/SERVER).read_bytes()),checker=digest((tree/"bin/check-kquants").read_bytes()),
                     test_object=digest(obj.read_bytes())))
    inputs,products = snapshot()
    zig = Path(which(zig) or zig).absolute()
    with TemporaryDirectory() as folder:
        work = Path(folder)
        b = bridge(source,work)
        objwin = work/COMMAND[-1]
        sp.run([zig,*COMMAND[:-1],objwin],cwd=source,check=True)
        coff = instructions(objwin,True)
        need(snapshot()==(inputs,products),"Changed ABI inputs")
        return dict(source=inputs,products=products,bridge=b,coff=coff,fixture=FIXTURE,zig=run(zig,"version").strip())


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
        print("PASS Win64 adapters, shared terminal group and COFF unwind records")
    else:
        report = capture(args.source.resolve(strict=True),args.zig)
        validate(report,args.pins,args.build)
        print(json.dumps(report,sort_keys=True,indent=2))
