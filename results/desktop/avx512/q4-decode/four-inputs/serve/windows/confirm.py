"""Exercise the four-input Q4_K Win64 entry and inspect the complete Windows COFF object."""
from argparse import ArgumentParser
from collections import Counter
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


SERVER = "build/linux/bin/llama-server"
SOURCE = "src/desktop/kquants_vl.S"
COMMAND = ["cc","-target","x86_64-windows-msvc","-c",SOURCE,"-o","kquants_vl.obj"]
PINNED = {
    "scripts/check_win64_abi.py":"84ede35a4af42974f567399ff51338265ec3b4311a532a37130212bdf01148b5",
    "tests/win64_abi.S":"b3e1d0ea3de976518a411b049d3b48c49c780a028bb300c2166801a009ad1e6b",
    "tests/win64_abi.c":"a2088a112ca5941e3a6cc1dfcb2341e7f76c5c3b2f9f38df3d379adc4cc81656",
    "src/desktop/q4rows_512.inc":"6f8a40daf916f8ba8cca26346f70a0d6db18c65d98f5b9cf185cc19b1a15ac27",
}
FILES = (*PINNED,"tests/kquants.cpp","tests/q4raw.inc","tests/fold4.inc",SOURCE,
         *("src/desktop/"+s for s in ("kquants.S","q4rows_512.hpp","cpu.hpp","rows.h","matrix.cpp","dispatch.cpp")))
SPLIT = "llmcpu_q4quad_split"
PACK = "llmcpu_q4rows_pack4"
PAIR,HINT = "llmcpu_q4dual_split","llmcpu_q4dual_t0_2"
AVX2,VNNI = "llmcpu_q4m_avx2_4","llmcpu_q4m_vnni_4"
SYMBOLS = ("llmcpu_touch",PACK,SPLIT,PAIR,HINT,AVX2,VNNI)
CONTROL = "Win64 ABI mismatch in abi_probe, xmm6 not preserved"
PROOF = "Raw Q4_K dots, panels and 36 full GGML graphs match stock."
TILED = "Q4_K matches compiled tiled FP32 outputs with padded rows, extreme sums and partial tiles."
FLAG = "LLMCPU_Q4_FOUR"
ON = {FLAG:"1"}
MIXED = ON | {"LLMCPU_Q4_TWO":"split","LLMCPU_Q4_RAW_BATCH":"1"}
CASES = {
    "off":{}, "zero":{FLAG:"0"}, "invalid":{FLAG:"01"},
    "four":ON, "silent":ON | {"LLMCPU_TRACE":"0"},
    "mixed":MIXED, "hinted":MIXED | {"LLMCPU_Q4_TWO":"t0_2"},
    "narrow":MIXED | {"LLMCPU_AVX512":"256"},
    "avx2":MIXED | {"LLMCPU_AVX512":"0","LLMCPU_VNNI":"0"},
    "pairs-off":MIXED | {"LLMCPU_NO_PAIRS":"1"},
    "sgemm-off":MIXED | {"LLMCPU_NO_SGEMM":"1"},
    "raw-off":MIXED | {"LLMCPU_RAW_Q4":"0"},
    "stock":MIXED | {"LLMCPU_STOCK":"1"},
}
BLOCKS = (1,2,3,6,10,35,38,121)
ROWS = (8,12,68)
TABLES = "277a64c2cedf534fb7f7aad256da1ec5291e235c4e2ff221175c3a0f3975d60d"
SIZE = 0xba7
EXPECTED = dict(size=SIZE,sha256="fbeecb595ce31b4df8c5bba05636fd40c20a84ed55d1c8b701f3c9401aef2223",
                table_reads=17,tables_sha256=TABLES,branches=[[0x9b0,"jne",0xe0],[0xb55,"jne",0x8d]],
                instructions=dict(vpdpbusd=64,vpdpwssd=16,vfmadd231ps=12,vmovss=4,vextractps=12))
# The fifth argument is a 32-bit row count at entry RSP+40. The 168-byte
# frame holds ten saved low halves of the nonvolatile vector registers.
SAVES = bytes.fromhex("c5f8293424c5f8297c2410c57829442420c578294c2430c57829542440c578295c2450"
                      "c57829642460c578296c2470c57829b42480000000c57829bc2490000000")
PROLOGUE = bytes.fromhex("448b5424284881eca8000000")+SAVES
EPILOGUE = SAVES.replace(b"\x29",b"\x28")+bytes.fromhex("c5f8774881c4a8000000c3")
# Version 1, 77 prologue bytes, 22 unwind slots. Ten UWOP_SAVE_XMM128
# operations in reverse order followed by UWOP_ALLOC_LARGE (21*8).
UNWIND = bytes.fromhex("014d1600 4df80900 44e80800 3bd80700 35c80600 2fb80500 29a80400"
                       "23980300 1d880200 17780100 11680000 0c011500")


def need(ok,reason):
    if not ok:
        raise ValueError(reason)


def digest(data):
    return sha256(data).hexdigest()


def run(*args):
    return sp.check_output(args,text=True)


def sections(path,raw):
    out = {}
    headers = run("objdump","-h",path)
    for key,size,addr,off in re.findall(r"^\s*\d+\s+(\.\w+)\s+(\w+)\s+(\w+)\s+\w+\s+(\w+) ",headers,re.M):
        n = int(off,16)
        out[key] = int(addr,16),raw[n:n+int(size,16)]
    return out


def relocations(path,section):
    return {int(pos,16):(op,name) for pos,op,name in
            re.findall(r"^(\w+)\s+(IMAGE_REL_AMD64_\w+)\s+(\S+)",run("objdump","-r","-j",section,path),re.M)}


def instructions(path,coff):
    """Normalize only alignment NOPs and the displacements of resolved table reads."""
    raw = path.read_bytes()
    need(raw.startswith(b"\x64\x86" if coff else b"\x7fELF\x02\x01"),"Wrong x86-64 binary")
    data = sections(path,raw)
    text_va,text = data[".text"]
    rva,tables = data[".rdata" if coff else ".rodata"]
    symbols = run("nm","-g","--defined-only",path)
    symbol = SPLIT if coff else "win_"+SPLIT
    start, = [int(n,16) for n in re.findall(r"^(\w+) T "+symbol+r"$",symbols,re.M)]
    end = start+SIZE
    if coff:
        pdata = struct.iter_unpack("<III",data[".pdata"][1])
        pr = relocations(path,".pdata")
        tr = relocations(path,".text")
        (i,first,last,offset), = [(12*j,a,b,u) for j,(a,b,u) in enumerate(pdata) if a<end and start<b]
        need(first==start and last==end and offset%4==0 and
             all(pr[i+k]==("IMAGE_REL_AMD64_ADDR32NB",s) for k,s in
                 ((0,".text"),(4,".text"),(8,".xdata"))),"Function bounds or unwind relocations")
        frame = data[".xdata"][1][offset:offset+len(UNWIND)]
        need(frame==UNWIND,"Different unwind information")
    code = text[start-text_va:end-text_va]
    need(start>=text_va and start%32==0 and len(code)==SIZE and code.startswith(PROLOGUE)
         and code.endswith(EPILOGUE),"Wrong stack argument, nonvolatile saves or return")
    listing = run("objdump","-dw","-Mintel","--start-address="+hex(start),"--stop-address="+hex(end),path)
    normalized,constants = bytearray(),bytearray()
    branches,used,counts = [],set(),Counter()
    for line in listing.splitlines():
        if not re.match(r"\s*[0-9a-f]+:\t",line):
            continue
        address,blob,op = line.split("\t")
        pc = int(address[:-1],16)
        insn = bytes.fromhex(blob)
        need(pc==start+len(normalized) and code[pc-start:pc-start+len(insn)]==insn,"Disassembly mismatch")
        op = " ".join(op.split("#")[0].split())
        counts[op.split()[0]] += 1
        if start+len(PROLOGUE)<=pc<end-len(EPILOGUE):
            need(not re.search(r"\b(?:[er]sp|push|pop|call|ret)\b",op),"Stack change inside kernel")
        if op.startswith("j"):
            kind,dest = op.split()[:2]
            branches.append([pc-start,kind,int(dest,16)-start])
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
        if "nop" in op.split() or op=="xchg ax,ax":
            insn = bytes(len(insn))
        normalized.extend(insn)
    kernel = dict(size=len(normalized),sha256=digest(normalized),table_reads=len(used),
                  tables_sha256=digest(constants),branches=branches,
                  instructions={s:counts[s] for s in EXPECTED["instructions"]})
    need(kernel==EXPECTED,"Different kernel traversal, instructions or lookup tables")
    if not coff:
        return kernel
    need({p for p in tr if start<=p<end}==used,"Unexpected text relocation")
    return dict(command=COMMAND,normalized=digest(raw[:4]+bytes(4)+raw[8:]),kernel=kernel,
                frame=dict(start=start,end=end,xdata=offset,unwind=frame.hex()),
                sections={k:digest(data[k][1]) for k in (".text",".rdata",".pdata",".xdata")})


# Wrap the C++ gate and its packer, then observe the *Windows* arguments
# just before entering assembly. A pack from an ordinary row path is legal.
MONITOR = r"""
#include "rows.h"
#include "cpu.hpp"
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <xmmintrin.h>

extern "C" {
extern const unsigned char coverage[];
unsigned llmcpu_touch(unsigned,const void *,size_t);
decltype(llmcpu_q4_four) __real_llmcpu_q4_four;
void __real_llmcpu_q4rows_pack4(int,void *,const llmcpu_row *);

struct Request {
    int blocks,rows;
    const llmcpu_row *vectors;
    const void *weights,*panel;
    int phase;
};
static_assert(offsetof(Request,blocks)==0 && offsetof(Request,rows)==4 &&
              offsetof(Request,vectors)==8 && offsetof(Request,weights)==16 &&
              offsetof(Request,panel)==24 && offsetof(Request,phase)==32);
thread_local Request *llmcpu_four_request;
static void require(bool ok) { if (!ok) std::abort(); }

bool __wrap_llmcpu_q4_four(int64_t width,const char *w,size_t stride,int64_t rows,
                           const llmcpu_row *v,int n) {
    require(!llmcpu_four_request);
    const bool shape=n==4 && width>=256 && width<=121*256 && width%256==0 &&
                     stride==size_t(width/256)*144 && rows>=8 && rows<=INT32_MAX && rows%4==0;
    Request request{shape ? int(width/256) : 0,shape ? int(rows) : 0,v,w,nullptr,0};
    llmcpu_four_request=&request;
    const unsigned rounding=(_mm_getcsr()>>13)&3u;
    const bool ok=__real_llmcpu_q4_four(width,w,stride,rows,v,n);
    require(request.phase==(ok ? 2 : 0) && ((_mm_getcsr()>>13)&3u)==rounding);
    llmcpu_four_request=nullptr;
    std::printf("Gate %lld %zu %lld %d %u %d\n",static_cast<long long>(width),stride,
                static_cast<long long>(rows),n,rounding,int(ok));
    return ok;
}

void __wrap_llmcpu_q4rows_pack4(int k,void *p,const llmcpu_row *v) {
    if (auto *r=llmcpu_four_request) {
        require(r->phase==0 && k>0 && k==r->blocks && v && v==r->vectors && r->weights &&
                p && reinterpret_cast<uintptr_t>(p)%64==0);
        r->panel=p;
        r->phase=1;
    }
    __real_llmcpu_q4rows_pack4(k,p,v);
}
__attribute__((constructor)) static void start() {
    unsigned char x=117;
    require(llmcpu_touch(1,&x,1)==x);
}
__attribute__((destructor)) static void show() {
    std::printf("Dispatch %d %d\n",int(llmcpu_avx512()),int(llmcpu_vnni()));
"""

# Keep the original stack, including the return address and home area.
# Only RAX, R10 and the condition flags are scratch here. The callee still
# returns directly to the ABI checker with its saved-register state live.
STACK = r"""
.text
.globl __wrap_win_llmcpu_q4quad_split
.type __wrap_win_llmcpu_q4quad_split,@function
__wrap_win_llmcpu_q4quad_split:
    movq %fs:llmcpu_four_request@tpoff,%rax
    testq %rax,%rax
    jz .Lbad
    cmpl $1,32(%rax)
    jne .Lbad
    cmpl 0(%rax),%ecx
    jne .Lbad
    cmpq 8(%rax),%rdx
    jne .Lbad
    cmpq 16(%rax),%r8
    jne .Lbad
    cmpq 24(%rax),%r9
    jne .Lbad
    leaq 8(%rsp),%r10
    testl $15,%r10d
    jnz .Lbad
    movl 40(%rsp),%r10d
    cmpl 4(%rax),%r10d
    jne .Lbad
    movl $2,32(%rax)
    jmp __real_win_llmcpu_q4quad_split
.Lbad:
    ud2
.size __wrap_win_llmcpu_q4quad_split,.-__wrap_win_llmcpu_q4quad_split
.section .note.GNU-stack,"",@progbits
"""


def observe(source,build,work,ids):
    lines = "".join(f'    if (coverage[{i}]) std::puts("Entered {name}");\n' for name,i in ids.items())
    (work/"observer.cpp").write_text(MONITOR+lines+"}\n}\n")
    (work/"stack.S").write_text(STACK)
    db = json.loads((build/"compile_commands.json").read_bytes())
    row, = [r for r in db if (Path(r["directory"])/r["file"]).resolve()==source/"tests/kquants.cpp"]
    argv = shlex.split(row["command"])
    pos = argv.index("-o")
    need(Path(row["directory"]).resolve()==build and argv[pos+2:]==["-c",row["file"]] and
         "-DLLMCPU_TEST_AVX2_ONLY" not in argv,"Expected regular checker")
    sp.run([*argv[:pos],"-std=c++17","-c",work/"observer.cpp","-o",work/"observer.o"],cwd=build,check=True)
    tests = sorted((build/"CMakeFiles/check-kquants.dir").rglob("*.cpp.o"))
    objects = [work/(s+".o") for s in ("kquants","kquants_vl","entry","driver","observer")]
    libs = [build/"llama/ggml/src"/f"libggml{s}.a" for s in ("-cpu","","-base")]
    names = ("llmcpu_q4_four",PACK,"win_"+SPLIT)
    exe = work/"four-win64"
    sp.run([argv[0],"-o",exe,*tests,*objects,work/"stack.S",*("-Wl,--wrap="+s for s in names),
            "-Wl,--start-group",*libs,"-Wl,--end-group","-ldl","-pthread","-lm"],cwd=build,check=True)
    return exe


def outcomes(calls):
    raw = "".join(" ".join(map(str,row))+"\n" for row in sorted(calls)).encode()
    return dict(attempts=len(calls),products=sum(row[-1] for row in calls),sha256=digest(raw))


def expected_calls(active):
    # Each direct shape first declines nine malformed dimensions or
    # strides and five unsafe output layouts. The final call is disjoint.
    calls = []
    for k in (*BLOCKS,122):
        w,s = k*256,k*144
        for m in ROWS:
            bad = [(0,s,m,4),(w+1,s,m,4),(w,s+1,m,4),(w,2**64-1,m,4),(w,s,2**63-1,4),
                   (w,s,4,4),(w,s,m-1,4),(w,s,m,3),(w,s,m,5),*([(w,s,m,4)]*5)]
            for rounding in range(4):
                calls.extend((*args,rounding,0) for args in bad)
                calls.append((w,s,m,4,rounding,int(active and k<=121)))
    return outcomes(calls)


def bridge(source,work):
    helper = source/"scripts/check_win64_abi.py"
    raw = helper.read_bytes()
    need(digest(raw)==PINNED["scripts/check_win64_abi.py"],"Different Linux adapter helper")
    abi = ModuleType(helper.stem)
    abi.__file__ = str(helper)
    exec(compile(raw,abi.__file__,"exec"),abi.__dict__)
    build = source/"build/linux"
    abi.link(abi.build_config(build),build,work)
    names = (work/"names").read_text().splitlines()
    ids = {name:names.index(name+" win_"+name) for name in SYMBOLS}
    exe = observe(source,build,work,ids)
    kernel = instructions(exe,False)
    env = {k:v for k,v in os.environ.items() if not k.startswith(("LLMCPU_","GGML_","LLAMA_"))}
    env.update(LLMCPU_STOCK="0",LLMCPU_TRACE="1")
    bad = sp.run([exe],env=env|{"LLMCPU_ABI_CLOBBER":"1"},capture_output=True,text=True,timeout=120)
    need(bad.returncode==90 and bad.stderr.splitlines().count(CONTROL)==1,"Missed XMM6 clobber")
    runs = {}
    for key,flags in CASES.items():
        p = sp.run([exe,"--raw-q4"],env=env|flags,capture_output=True,text=True,timeout=120)
        need(p.returncode==0,(key,p.returncode,p.stdout[-1000:],p.stderr))
        (hits,total), = re.findall(r"^Entered (\d+) of (\d+) Win64 assembly wrappers$",p.stderr,re.M)
        need(int(total)==len(names),"Different adapter total")
        dispatch, = re.findall(r"^Dispatch ([01]) ([01])$",p.stdout,re.M)
        calls = [tuple(map(int,s.split()[1:])) for s in p.stdout.splitlines() if s.startswith("Gate ")]
        trace = ("llmcpu Q4_K four ","llmcpu Q4_K two ","llmcpu Q4_K raw rows ")
        runs[key] = dict(flags=flags,dispatch=list(map(int,dispatch)),calls=outcomes(calls),count=int(hits),
                         symbols=[s[8:] for s in p.stdout.splitlines() if s.startswith("Entered ")],
                         markers=sorted(s for s in p.stderr.splitlines() if s.startswith(trace)),
                         proof=[s for s in p.stdout.splitlines() if s in (PROOF,TILED)])
    return dict(command=["--raw-q4"],kernel=kernel,adapters=len(names),indices=ids,negative=CONTROL,runs=runs)


def expected_run(key,count,calls):
    wide = key not in ("narrow","avx2")
    raw = key not in ("raw-off","stock")
    active = key in ("four","silent","mixed","hinted")
    symbols,markers = ["llmcpu_touch"],[]
    if wide and raw and key!="pairs-off":
        symbols.append(PACK)
    if active:
        symbols.append(SPLIT)
        if key!="silent":
            markers.append("llmcpu Q4_K four split AVX-512 VNNI")
    if key in ("mixed","hinted"):
        symbols.append(PAIR if key=="mixed" else HINT)
        markers.append("llmcpu Q4_K two "+CASES[key]["LLMCPU_Q4_TWO"]+" AVX-512 VNNI")
    if not wide:
        symbols.append(AVX2 if key=="avx2" else VNNI)
        markers.append("llmcpu Q4_K raw rows "+("AVX2" if key=="avx2" else "AVX-VNNI"))
    return dict(flags=CASES[key],dispatch=[int(wide),int(key!="avx2")],calls=calls[active],count=count,
                symbols=symbols,markers=markers,proof=[PROOF,TILED] if raw else [PROOF])


def validate(record,pins=None,build=None):
    need(set(record)=={"source","products","bridge","coff","zig"} and
         isinstance(record["zig"],str) and record["zig"],"Record inventory or Zig version")
    src,products = record["source"],record["products"]
    need(set(src)==set(FILES) and PINNED.items()<=src.items() and
         set(products)=={"server","checker","test_object"},"Wrong source or product inventory")
    if pins:
        known = {p:h for h,p in (line.split("  ",1) for line in pins.read_text().splitlines())}
        need(src.items()<=known.items() and known[SERVER]==products["server"],"Different launch files")
    if build:
        meta = json.loads(build.read_bytes())
        need(products==dict(server=meta["server"],checker=meta["checker"],
                            test_object=meta["units"]["tests/kquants.cpp"]["object"]),"Build mismatch")
        entry = meta["identity"]["quad"]["functions"][SPLIT]
        need(entry==dict(size=2847,table_reads=17,tables_sha256=TABLES,
                         sha256="017ad273d6597c24652a5cd8aab949e5f02f5a3e7126f41e67a1c9a1b574a5f8"),
             "Different screened Linux kernel or lookup tables")

    b = record["bridge"]
    ids = b["indices"]
    need(set(b)=={"adapters","indices","kernel","negative","runs","command"} and b["negative"]==CONTROL
         and b["command"]==["--raw-q4"] and type(b["adapters"]) is int and set(ids)==set(SYMBOLS)
         and len(set(ids.values()))==len(ids) and all(type(i) is int and 0<=i<b["adapters"] for i in ids.values())
         and [ids[k] for k in sorted(ids)]==sorted(ids.values()),"Bridge identity or control")
    need(set(b["runs"])==set(CASES),"Missing or unexpected launch")
    calls = [expected_calls(False),expected_calls(True)]
    for key,row in b["runs"].items():
        expected = expected_run(key,row["count"],calls)
        need(type(row["count"]) is int and len(expected["symbols"])<=row["count"]<=b["adapters"] and
             json.dumps(row,sort_keys=True)==json.dumps(expected,sort_keys=True),(key,row,expected))

    coff = record["coff"]
    need(set(coff)=={"command","normalized","frame","kernel","sections"} and coff["command"]==COMMAND
         and set(coff["sections"])=={".text",".rdata",".pdata",".xdata"},"Unexpected COFF inventory")
    need(coff["kernel"]==EXPECTED==b["kernel"],"Different linked code, branches or tables")
    f = coff["frame"]
    need(set(f)=={"start","end","xdata","unwind"} and
         all(type(f[k]) is int and f[k]>=0 for k in ("start","end","xdata")) and
         f["start"]%32==0 and f["end"]-f["start"]==SIZE and f["xdata"]%4==0 and
         f["unwind"]==UNWIND.hex(),"Wrong bounds or unwind record")
    hashes = [*src.values(),*products.values(),coff["normalized"],*coff["sections"].values()]
    need(all(re.fullmatch("[0-9a-f]{64}",h) for h in hashes),"Invalid SHA-256")
    return record


def capture(source,zig):
    tree = source/"build/linux"
    obj, = (tree/"CMakeFiles/check-kquants.dir").rglob("kquants.cpp.o")
    def snapshot():
        return ({name:digest((source/name).read_bytes()) for name in FILES},
                dict(server=digest((source/SERVER).read_bytes()),checker=digest((tree/"bin/check-kquants").read_bytes()),
                     test_object=digest(obj.read_bytes())))
    inputs,products = snapshot()
    need(PINNED.items()<=inputs.items(),"Different adapter or assembly")
    zig = Path(which(zig) or zig).absolute()
    with TemporaryDirectory() as folder:
        work = Path(folder)
        b = bridge(source,work)
        objwin = work/COMMAND[-1]
        sp.run([zig,*COMMAND[:-1],objwin],cwd=source,check=True)
        coff = instructions(objwin,True)
        need(snapshot()==(inputs,products),"Changed ABI inputs")
        return dict(source=inputs,products=products,bridge=b,coff=coff,zig=run(zig,"version").strip())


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
        print("PASS Win64 four-input Q4_K stack arguments, adapter coverage and COFF unwind record")
    else:
        report = capture(args.source.resolve(strict=True),args.zig)
        validate(report,args.pins,args.build)
        print(json.dumps(report,sort_keys=True,indent=2))
