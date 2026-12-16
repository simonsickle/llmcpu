"""Inspect Windows x64 unwind records and exercise mapped AVX2 and VNNI Q4_K strips."""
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


SERVER = "build/linux/bin/llama-server"
FILES = ("scripts/check_win64_abi.py","tests/win64_abi.S","tests/win64_abi.c",
         "tests/kquants.cpp","tests/q4raw.inc",*("src/desktop/"+s for s in
         ("kquants.S","kquants_vl.S","q4raw_256.inc","cpu.hpp","dispatch.cpp","rows.h")))
CONTROL = "Win64 ABI mismatch in abi_probe, xmm6 not preserved"
PROOF = "Raw Q4_K dots, panels and 36 full GGML graphs match stock."
PREP = "llmcpu_q4m_prepare"
AVX2 = tuple("llmcpu_q4m_avx2_"+str(i) for i in (2,3,4))
VNNI = tuple("llmcpu_q4m_vnni_"+str(i) for i in (2,3,4))
VL = tuple(s+"_vl" for s in VNNI)
SYMBOLS = (PREP,*AVX2,*VNNI)
FLAG = "LLMCPU_Q4_RAW_BATCH"
CASES = {
    "off":{"LLMCPU_AVX512":"0","LLMCPU_VNNI":"0"},
    "zero":{"LLMCPU_AVX512":"256",FLAG:"0"},
    "invalid":{"LLMCPU_AVX512":"256",FLAG:"01"},
    "avx2":{"LLMCPU_AVX512":"0","LLMCPU_VNNI":"0",FLAG:"1"},
    "vnni":{"LLMCPU_AVX512":"256",FLAG:"1"},
    "wide":{"LLMCPU_AVX512":"512",FLAG:"1"},
}
# Row count at RSP+40 and the full 64-bit byte stride at RSP+48.
SAVES = bytes.fromhex("c5f8293424c5f8297c2410c57829442420c578294c2430c57829542440c578295c2450"
                      "c57829642460c578296c2470c57829b42480000000c57829bc2490000000")
PROLOGUE = bytes.fromhex("448b5424284c8b5c24304881eca8000000")+SAVES
EPILOGUE = SAVES.replace(b"\x29",b"\x28")+bytes.fromhex("c5f8774881c4a8000000c3")
LEAF_RETURN = bytes.fromhex("c5f877c3")
UNWIND = bytes.fromhex("0152160052f8090049e8080040d807003ac8060034b805002ea8040028980300"
                       "228802001c7801001668000011011500")


def need(ok,message):
    if not ok:
        raise ValueError(message)


def digest(raw):
    return sha256(raw).hexdigest()


def run(*args):
    return sp.check_output(args,text=True)


# Observe the pre-existing padded Q4_K case inside --raw-q4. Check every
# argument before forwarding it to the actual SysV-to-Win64 adapter.
MONITOR = r"""
#include "rows.h"
#include "cpu.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstdint>
extern "C" {
extern const unsigned char coverage[];
unsigned llmcpu_touch(unsigned,const void *,size_t);
decltype(llmcpu_pairs) __real_llmcpu_pairs;
void __real_llmcpu_q4m_prepare(int,void *,const void *,void *,int);
typedef void product(int,const llmcpu_row *,const void *,const void *,int,size_t);
static thread_local const llmcpu_row *base;
static thread_local const void *matrix,*panel;
static thread_local int prepared,done,signature,total;
static void require(bool ok) { if (!ok) std::abort(); }
void __wrap_llmcpu_pairs(ggml_type type,int64_t width,const char *w,size_t stride,
                         int64_t rows,const llmcpu_row *v,int n) {
    const bool watch=type==GGML_TYPE_Q4_K && width==1024 && rows==35 && stride==720 && n>=2 && n<=8;
    if (watch) {
        base=v; matrix=w; prepared=done=signature=0; total=n;
    }
    __real_llmcpu_pairs(type,width,w,stride,rows,v,n);
    if (watch) {
        require(prepared==0 && (done==0 || done==n));
        std::printf("Panel %d %d %d\n",n,done,signature);
        base=nullptr;
    }
}
void __wrap_llmcpu_q4m_prepare(int k,void *out,const void *x,void *sums,int n) {
    if (base) {
        if (!prepared) panel=out;
        auto p=static_cast<const unsigned char *>(panel);
        require(k==4 && n>=2 && n<=4 && done+n<=total && prepared<n);
        require(x==base[done+prepared].input && out==p+256*prepared && sums==p+256*n+16*prepared);
        ++prepared;
    }
    __real_llmcpu_q4m_prepare(k,out,x,sums,n);
}
static void call(product *fn,int n,int k,const llmcpu_row *v,const void *w,const void *p,int m,size_t stride) {
    if (base) {
        require(k==4 && v==base+done && w==matrix && p==panel && m==35 && stride==720 && prepared==n);
        prepared=0; done+=n; signature=10*signature+n;
    }
    fn(k,v,w,p,m,stride);
}
#define WRAP(name,n) \
product __real_##name; \
void __wrap_##name(int k,const llmcpu_row *v,const void *w,const void *p,int m,size_t stride) { \
    call(__real_##name,n,k,v,w,p,m,stride); \
}
__attribute__((constructor)) static void start() {
    unsigned char x=117;
    require(llmcpu_touch(1,&x,1)==x);
}
"""
FOOT = r"""
__attribute__((destructor)) static void show() {
    auto features=llmcpu::detect();
    std::printf("Hardware %d %d %d\n",features.vex(),features.evex(),llmcpu_use_vl);
"""


def observe(source,build,work,ids):
    body = MONITOR+"".join(f"WRAP({s},{s[-1]})\n" for s in (*AVX2,*VNNI))+FOOT
    for name,i in ids.items():
        body += f'    if (coverage[{i}]) std::puts("Entered {name}");\n'
    (work/"observer.cpp").write_text(body+"}\n}\n")
    # The generic VNNI entry can branch directly to the Win64 VL body.
    # Count that edge without shuffling its six arguments a second time.
    edge = ".intel_syntax noprefix\n.text\n"
    for name in VL:
        edge += (f".globl __wrap_win_{name}\n__wrap_win_{name}:\n"
                 f"    lock or BYTE PTR [rip+coverage+{ids[name]}],1\n"
                 f"    jmp __real_win_{name}\n")
    (work/"edges.S").write_text(edge+'.section .note.GNU-stack,"",@progbits\n')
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
    names = ("llmcpu_pairs",*SYMBOLS,*("win_"+s for s in VL))
    exe = work/"narrow-win64"
    sp.run([argv[0],"-o",exe,*tests,*objects,work/"edges.S",*("-Wl,--wrap="+s for s in names),
            "-Wl,--start-group",*libs,"-Wl,--end-group","-ldl","-pthread","-lm"],cwd=build,check=True)
    return exe


def bridge(source,work):
    sys.path.insert(0,str(source/"scripts"))
    import check_win64_abi as abi
    need(abi.ROOT==source,"Different adapter helper")
    build = source/"build/linux"
    abi.link(abi.build_config(build),build,work)
    names = (work/"names").read_text().splitlines()
    ids = {name:names.index(name+" win_"+name) for name in ("llmcpu_touch",*SYMBOLS,*VL)}
    exe = observe(source,build,work,ids)
    env = {k:v for k,v in os.environ.items() if not k.startswith(("LLMCPU_","GGML_","LLAMA_"))}
    env.update(LLMCPU_STOCK="0",LLMCPU_TRACE="1")
    bad = sp.run([exe],env=env|{"LLMCPU_ABI_CLOBBER":"1"},capture_output=True,text=True)
    need(bad.returncode==90 and bad.stderr.splitlines().count(CONTROL)==1,"Missed XMM6 clobber")
    runs = {}
    for key,flags in CASES.items():
        p = sp.run([exe,"--raw-q4"],env=env|flags,capture_output=True,text=True)
        need(p.returncode==0,(key,p.returncode,p.stdout,p.stderr))
        (hits,total), = re.findall(r"^Entered (\d+) of (\d+) Win64 assembly wrappers$",p.stderr,re.M)
        need(int(total)==len(names),"Different adapter total")
        hardware, = re.findall(r"^Hardware ([01]) ([01]) ([01])$",p.stdout,re.M)
        panels = [list(map(int,row)) for row in re.findall(r"^Panel (\d+) (\d+) (\d+)$",p.stdout,re.M)]
        runs[key] = dict(flags=flags,hardware=list(map(int,hardware)),panels=panels,count=int(hits),
                         symbols=[s[8:] for s in p.stdout.splitlines() if s.startswith("Entered ")],
                         markers=[s for s in p.stderr.splitlines() if s.startswith("llmcpu Q4_K raw rows")],
                         proof=[s for s in p.stdout.splitlines() if s==PROOF])
    return dict(command=["--raw-q4"],adapters=len(names),indices=ids,negative=CONTROL,runs=runs)


KERNEL = "efad3f189296de4cac1f2a35c48c162dd1b6d09fc55326f30d4737339b9cfce1"
TABLES = {0:digest(b""),2:"afdd94f8d900b89bfad7a7fde09563e1a7d305db88c263a05dc1ee4abd364cbb",
          3:"9390f99432a9d7b1bd350230ad52ecf912acaba2b2acf0b2925ad07142f30d49",
          4:"8e46e9aebd13f484e409362480615d89af9d7f808efc6c0035f0bd263f196de4"}
OBJECTS = {"kquants":SYMBOLS,"kquants_vl":VL}


def command(stem):
    return ["cc","-target","x86_64-windows-msvc","-c","src/desktop/"+stem+".S","-o",stem+".obj"]


def relocated(path,section):
    entries = run("objdump","-r","-j",section,path)
    return {int(p,16):(kind,target) for p,kind,target in
            re.findall(r"^(\w+)\s+(IMAGE_REL_AMD64_\w+)\s+(\S+)",entries,re.M)}


def inspect(path,stem):
    raw = path.read_bytes()
    need(raw.startswith(b"\x64\x86"),"Expected AMD64 COFF")
    data = {}
    for name,size,off in re.findall(r"^\s*\d+\s+(\.\w+)\s+(\w+)\s+\w+\s+\w+\s+(\w+) ",
                                    run("objdump","-h",path),re.M):
        data[name] = raw[int(off,16):int(off,16)+int(size,16)]
    symbols = run("nm","-g","--defined-only",path)
    text = data[".text"]
    pr,tr = relocated(path,".pdata"),relocated(path,".text")
    pdata = list(struct.iter_unpack("<III",data[".pdata"]))
    result = {}
    for name in OBJECTS[stem]:
        start, = [int(p,16) for p in re.findall(r"^(\w+) T "+name+r"$",symbols,re.M)]
        # The VNNI selector is a leaf until the local frame is established.
        # It can branch to the sibling object before loading either stack slot.
        entry = start
        if name in VNNI:
            prefix = text[start:start+13]
            need(prefix[:2]==b"\x80\x3d" and prefix[6:9]==b"\0\x0f\x85"
                 and tr[start+2][1]=="llmcpu_use_vl" and tr[start+2][0] in
                 ("IMAGE_REL_AMD64_REL32","IMAGE_REL_AMD64_REL32_1") and
                 tr[start+9]==("IMAGE_REL_AMD64_REL32",name+"_vl"),"Missing VNNI selector "+name)
            entry += 13
        (index,begin,end,uw), = [(12*j,a,b,u) for j,(a,b,u) in enumerate(pdata) if a in (start,entry)]
        need(all(pr[index+k]==("IMAGE_REL_AMD64_ADDR32NB",t) for k,t in
                 ((0,".text"),(4,".text"),(8,".xdata"))),"Unwind relocations")
        code = text[entry:end]
        leaf = name==PREP
        pro = PROLOGUE[:5] if leaf else PROLOGUE
        epi = LEAF_RETURN if leaf else EPILOGUE
        need(len(code)==end-entry and code.startswith(pro) and code.endswith(epi),"Wrong stack arguments or saves "+name)
        frame = data[".xdata"][uw:uw+(4 if leaf else len(UNWIND))]
        listing = run("objdump","-dw","-Mintel","--start-address="+hex(entry),"--stop-address="+hex(end),path)
        need(not re.search(r"\b(?:push|pop|call|zmm\d+)\b",listing) and
             len(re.findall(r"\bret\b",listing))==1,"Unexpected stack or width "+name)
        if leaf:
            need(not re.search(r"\b[xy]mm(?:[6-9]|1[0-5])\b",listing),"Unprotected leaf registers")
        used,tables,dots = set(),bytearray(),[]
        for line in listing.splitlines():
            if not re.match(r"^\s*[a-f0-9]+:\t",line):
                continue
            addr,blob,op = line.split("\t")
            insn = bytes.fromhex(blob)
            if "vpdpwssd" in op:
                dots.append(insn[0])
            if "[rip" in op:
                pos = int(addr[:-1],16)+len(insn)-4
                width = 32 if "YMMWORD PTR" in op else 16 if "XMMWORD PTR" in op else 0
                offset = int.from_bytes(insn[-4:],"little")
                need(tr[pos]==("IMAGE_REL_AMD64_REL32",".rdata") and width and offset+width<=len(data[".rdata"]),
                     "Bad lookup "+name)
                used.add(pos)
                tables.extend(data[".rdata"][offset:offset+width])
        need(used=={p for p in tr if entry<=p<end},"Unexpected relocation "+name)
        result[name] = dict(start=start,entry=entry,begin=begin,end=end,xdata=uw,unwind=frame.hex(),
                            prologue=pro.hex(),epilogue=epi.hex(),code=digest(text[start:end]),tables=digest(tables),
                            dots=dots,multiply=listing.count("vpmaddubsw"),stores=listing.count("vmovss"),
                            target=name+"_vl" if name in VNNI else None)
    return dict(command=command(stem),normalized=digest(raw[:4]+bytes(4)+raw[8:]),
                sections={k:digest(data[k]) for k in (".text",".pdata",".xdata",".rdata")},entries=result)


def check_frames(coff):
    need(set(coff)==set(OBJECTS),"Missing COFF object")
    codes = set()
    for stem,names in OBJECTS.items():
        obj = coff[stem]
        need(obj["command"]==command(stem) and set(obj["entries"])==set(names) and
             set(obj["sections"])=={".text",".rdata",".pdata",".xdata"},"Object inventory")
        ranges = []
        for name in names:
            item = obj["entries"][name]
            codes.add(item["code"])
            ranges.append((item["start"],item["end"]))
            start,entry,begin = item["start"],item["entry"],item["begin"]
            leaf = name==PREP
            n = 0 if leaf else int(name.removesuffix("_vl")[-1])
            count = {2:12,3:21,4:28}[n] if name in VNNI+VL else 0
            need(start>=0 and start%32==0 and item["xdata"]%4==0 and start<=begin<=entry<item["end"]
                 and entry-start==(13 if name in VNNI else 0) and begin in (start,entry)
                 and item["target"]==(name+"_vl" if name in VNNI else None),"Entry bounds "+name)
            if leaf:
                need(item["unwind"] in ("01050000","01000000") and item["prologue"]==PROLOGUE[:5].hex()
                     and item["epilogue"]==LEAF_RETURN.hex(),"Preparation frame")
            else:
                expected = bytearray(UNWIND)
                for i in (1,*range(4,len(expected),4)):
                    expected[i] += entry-begin
                need(item["unwind"]==expected.hex() and item["prologue"]==PROLOGUE.hex() and
                     item["epilogue"]==EPILOGUE.hex(),"Different frame "+name)
            need(item["multiply"]==8*n and item["stores"]==n and item["tables"]==TABLES[n]
                 and item["dots"]==[0x62 if name in VL else 0xc4]*count,"Different arithmetic "+name)
        ranges.sort()
        need(all(a[1]<=b[0] for a,b in zip(ranges,ranges[1:])),"Overlapping frames")
    need(len(codes)==10,"Distinct assembly bodies expected")


def validate(record,pins=None,build=None):
    src,products = record["source"],record["products"]
    need(set(record)=={"source","products","bridge","coff","zig"} and record["zig"] and
         set(src)==set(FILES) and src["src/desktop/q4raw_256.inc"]==KERNEL and
         set(products)=={"server","checker","test_object"},"Source or build inventory")
    if pins:
        known = {k:h for h,k in (s.split("  ",1) for s in pins.read_text().splitlines())}
        need(src.items()<=known.items() and products["server"]==known[SERVER],"Launch mismatch")
    if build:
        meta = json.loads(build.read_bytes())
        need(products==dict(server=meta["server"],checker=meta["checker"],
                           test_object=meta["units"]["tests/kquants.cpp"]["object"]),"Build mismatch")
        for name in SYMBOLS+VL:
            need(meta["identity"]["functions"][name]["tables_sha256"]==
                 TABLES[0 if name==PREP else int(name.removesuffix("_vl")[-1])],"Different Linux lookup")
    bridge = record["bridge"]
    ids = bridge["indices"]
    need(bridge["command"]==["--raw-q4"] and bridge["negative"]==CONTROL
         and set(ids)=={"llmcpu_touch",*SYMBOLS,*VL} and len(set(ids.values()))==len(ids)
         and all(0<=i<bridge["adapters"] for i in ids.values()),"Adapter inventory")
    runs = bridge["runs"]
    need(set(runs)==set(CASES),"Missing launch")
    vex = runs["vnni"]["hardware"][0]
    need(vex in (0,1),"VEX state")
    for key,flags in CASES.items():
        row = runs[key]
        vl = int(not vex and flags["LLMCPU_AVX512"]!="0")
        active = key in ("avx2","vnni")
        symbols = ["llmcpu_touch"]
        markers = []
        if active:
            symbols.extend((PREP,*(AVX2 if key=="avx2" else VNNI)))
            if vl:
                symbols.extend(VL)
            markers.append("llmcpu Q4_K raw rows "+("AVX2" if key=="avx2" else "AVX-VNNI"))
        panels = [[n,n if active else 0,s if active else 0] for n,s in enumerate((2,3,4,32,33,43,44),2)]
        need(len(symbols)<=row["count"]<=bridge["adapters"] and
             row==dict(flags=flags,hardware=[vex,1,vl],panels=panels,count=row["count"],symbols=symbols,
                       markers=markers,proof=[PROOF]),(key,row))
    check_frames(record["coff"])
    hashes = [*src.values(),*products.values()]
    for obj in record["coff"].values():
        hashes.extend((obj["normalized"],*obj["sections"].values(),*(e["code"] for e in obj["entries"].values())))
    need(all(re.fullmatch("[0-9a-f]{64}",h) for h in hashes),"Invalid SHA-256")


def capture(source,zig):
    tree = source/"build/linux"
    obj, = (tree/"CMakeFiles/check-kquants.dir").rglob("kquants.cpp.o")
    def snapshot():
        return ({k:digest((source/k).read_bytes()) for k in FILES},
                dict(server=digest((source/SERVER).read_bytes()),checker=digest((tree/"bin/check-kquants").read_bytes()),
                     test_object=digest(obj.read_bytes())))
    inputs,products = snapshot()
    zig = Path(which(zig) or zig).absolute()
    with TemporaryDirectory() as d:
        work = Path(d)
        b = bridge(source,work)
        coff = {}
        for stem in OBJECTS:
            cmd = command(stem)
            sp.run([zig,*cmd[:-1],work/cmd[-1]],cwd=source,check=True)
            coff[stem] = inspect(work/cmd[-1],stem)
        need(snapshot()==(inputs,products),"Changed source or binaries")
        return dict(source=inputs,products=products,bridge=b,coff=coff,zig=run(zig,"version").strip())


if __name__=="__main__":
    ap = ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--source",type=Path)
    mode.add_argument("--check",type=Path)
    ap.add_argument("--pins",type=Path)
    ap.add_argument("--build",type=Path)
    ap.add_argument("--zig",default="zig")
    args = ap.parse_args()
    result = json.loads(args.check.read_bytes()) if args.check else capture(args.source.resolve(strict=True),args.zig)
    validate(result,args.pins,args.build)
    print("PASS Win64 Q4_K groups and COFF records" if args.check else json.dumps(result,indent=2,sort_keys=True))
