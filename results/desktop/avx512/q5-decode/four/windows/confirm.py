"""Run Q5_K strips as Win64 callees on Linux and inspect both Windows COFF frames."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from shutil import which
import subprocess as sp
from tempfile import TemporaryDirectory
from types import ModuleType
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
READER = Path("results/desktop/avx512/q4-decode/four-inputs/serve/windows/confirm.py")
ROOT = next(p for p in HERE.parents if (p/READER).is_file())


def load(path,expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest()!=expected:
        raise ValueError("Changed helper "+str(path))
    module = ModuleType(path.stem)
    module.__file__ = str(path)
    exec(compile(raw,str(path),"exec"),module.__dict__)
    return module


reader = load(ROOT/READER,"c94e49d5ba0d7f825c0706f80f36729509f6b7bbbf5e08a5391c054c978de418")
digest,need = reader.digest,reader.need
PINNED = {
    **reader.PINNED,
    "src/desktop/q4raw_512.inc":"0335bd649d622e4d918607ecafd0eccf80c1806a6e51c6d3d68893f1e847e2f5",
    "src/desktop/kquants.S":"85ca2154668d1f4fda83cf31d2b6c794b4aed43ce52c8811df23ac2b9f6b684c",
    "src/desktop/q5four_512.inc":"806af99c686ce933b1c31be58c8519084fb5049a404855cd6510a0352bd436a8",
}
STRIPS = ("llmcpu_q5raw4_512_split","llmcpu_q5raw4_512_fma")
SYMBOLS = ("llmcpu_q4raw_prep_512","llmcpu_q5raw_prepared_512_split","llmcpu_q5raw_prepared_512_fma",*STRIPS)

# The sixth argument adds a five-byte stride load from RSP+48 after
# the 32-bit row count at RSP+40. All unwind offsets move by five.
PROLOGUE = bytes.fromhex("448b5424284c8b5c24304881eca8000000")+reader.SAVES
UNWIND = bytes.fromhex("0152160052f8090049e8080040d807003ac8060034b805002ea8040028980300"
                       "228802001c7801001668000011011500")


def inspect(path,coff):
    result = {}
    for name,expected in zip(STRIPS,EXPECTED,strict=True):
        with patch.multiple(reader,SPLIT=name,SIZE=expected["size"],EXPECTED=expected,
                            PROLOGUE=PROLOGUE,UNWIND=UNWIND):
            result[name] = reader.instructions(path,coff)
    if not coff:
        return result
    a,b = result.values()
    need(a["normalized"]==b["normalized"] and a["sections"]==b["sections"],"COFF changed")
    return dict(command=reader.COMMAND,normalized=a["normalized"],sections=a["sections"],
                frames={k:r["frame"] for k,r in result.items()},kernels={k:r["kernel"] for k,r in result.items()})


# Check the original Win64 stack, then jump without moving its return address.
def entry_check(name):
    return f"""
.text
.globl __wrap_win_{name}
__wrap_win_{name}:
    lea rax,[rsp+8]
    test al,15
    jnz .Lbad_{name}
    cmp ecx,[rip+expected_k]
    jne .Lbad_{name}
    cmp rdx,[rip+expected_scores]
    jne .Lbad_{name}
    cmp r8,[rip+expected_weights]
    jne .Lbad_{name}
    cmp r9,[rip+expected_panel]
    jne .Lbad_{name}
    mov eax,[rsp+40]
    cmp eax,[rip+expected_m]
    jne .Lbad_{name}
    mov rax,[rsp+48]
    cmp rax,[rip+expected_stride]
    jne .Lbad_{name}
    jmp __real_win_{name}
.Lbad_{name}:
    ud2
"""


def bridge(source,work):
    adapter = "scripts/check_win64_abi.py"
    abi = load(source/adapter,PINNED[adapter])
    raw = reader.run("cc","-E","-P","-x","assembler-with-cpp","-D_WIN32=1",source/reader.SOURCE)
    asm,obj = work/"windows.s",work/"windows.o"
    asm.write_text(abi.for_elf(raw))
    sp.run(["cc","-c",asm,"-o",obj],check=True)
    # The marker in each adapter is set only on actual entry. The six
    # arguments are passed by the same SysV-to-Win64 bridge used for Q4_K.
    names = work/"names"
    names.write_text("".join(f"{s} win_{s}\n" for s in SYMBOLS))
    sp.run(["objcopy","--redefine-syms",names,obj],check=True)
    gateway = (source/"tests/win64_abi.S").read_text()
    gateway += f"\n.bss\n.globl coverage\ncoverage: .zero {len(SYMBOLS)}\n"
    gateway += "".join(abi.adapter(s,i) for i,s in enumerate(SYMBOLS))
    gateway += "".join(entry_check(s) for s in STRIPS)
    entry = work/"entry.s"
    entry.write_text(gateway)
    exe = work/"check"
    sp.run(["cc","-O2","-std=c11",f"-DENTRY_COUNT={len(SYMBOLS)}",source/"tests/win64_abi.c",
            HERE/"probe.c",obj,entry,*("-Wl,--wrap=win_"+s for s in STRIPS),"-o",exe],check=True)
    clean = {k:v for k,v in os.environ.items() if not k.startswith("LLMCPU_")}
    bad = sp.run([exe],env=clean|{"LLMCPU_ABI_CLOBBER":"1"},capture_output=True,text=True,timeout=60)
    need(bad.returncode==90 and bad.stderr.splitlines()==[reader.CONTROL],"Missed XMM6 clobber")
    run = sp.run([exe],env=clean,capture_output=True,check=True,timeout=60)
    changed,total = run.stderr.decode().splitlines()
    count = int(re.fullmatch(r"Split and fused differ at (\d+) scores",changed)[1])
    need(total=="Entered 5 of 5 Win64 assembly wrappers" and len(run.stdout)==4*2*4*8*(8+12+68),
         "Incomplete probe")
    return dict(adapters=len(SYMBOLS),symbols=list(SYMBOLS),negative=reader.CONTROL,
                scores=len(run.stdout)//4,different=count,sha256=digest(run.stdout),
                kernels=inspect(exe,False))


def capture(source,zig):
    files = {**PINNED,reader.SOURCE:None}
    def inputs():
        return {s:digest((source/s).read_bytes()) for s in files}
    def products():
        paths = {"server":source/reader.SERVER,"checker":source/"build/linux/bin/check-kquants"}
        if not any(x.exists() for x in paths.values()):
            return {}
        hashes = {}
        for name,path in paths.items():
            image = path.read_bytes()
            need(image.startswith(b"\x7fELF") and all(s.encode() in image for s in STRIPS),
                 "Missing Q5_K strip in "+name)
            hashes[name] = digest(image)
        return hashes
    before,binaries = inputs(),products()
    need(PINNED.items()<=before.items(),"Different assembly or bridge")
    zig = Path(which(zig) or zig).absolute()
    with TemporaryDirectory() as scratch:
        work = Path(scratch)
        b = bridge(source,work)
        obj = work/reader.COMMAND[-1]
        sp.run([zig,*reader.COMMAND[:-1],obj],cwd=source,check=True)
        coff = inspect(obj,True)
        need((inputs(),products())==(before,binaries),"Changed inputs or products")
        return dict(source=before,products=binaries,bridge=b,coff=coff,zig=reader.run(zig,"version").strip(),
                    probe=digest((HERE/"probe.c").read_bytes()))


TABLES = "06a218ca2a89ab82bf8c6d70d957109eeba98fc2dc6b5678130a73f09ac3c459"
CODE = ("baa5bbf5ef63bcbf0b42b75bfacce1fc3ec1018fe0990a33e4d1d8fc723f2052",
        "3562d82c217c788ad88742a82889aa497a608e5a5c0c624f46c437a82ae96c38")
# One FMA replaces a separate multiply and add in the minimum update.
EXPECTED = [dict(size=1612-6*i,sha256=h,table_reads=12,tables_sha256=TABLES,
                 branches=[[1416-6*i,"jne",256],[1530-6*i,"jne",223]],
                 instructions=dict(vpdpbusd=16,vpermt2w=8,vpdpwssd=4,vfmadd231ps=2+i,
                                   vprolvd=4,vmovss=1,vextractps=3))
            for i,h in enumerate(CODE)]


def validate(record,pins=None,build=None):
    need(set(record)=={"source","products","bridge","coff","zig","probe"} and
         isinstance(record["zig"],str) and record["zig"] and
         record["probe"]==digest((HERE/"probe.c").read_bytes()),"ABI record or test fixture")
    src = record["source"]
    products = record["products"]
    need(set(src)=={*PINNED,reader.SOURCE} and PINNED.items()<=src.items() and
         set(products) in (set(),{"server","checker"}),"Sources or product inventory")
    if pins:
        lines = pins.read_text().splitlines()
        known = {p:h for h,p in (line.split("  ",1) for line in lines)}
        need(len(lines)==len(known) and src.items()<=known.items() and products and
             products["server"]==known.get(reader.SERVER),"Different launch")
    if build:
        meta = json.loads(build.read_bytes())
        need(products=={k:meta[k] for k in ("server","checker")},"Different build")

    kernels = dict(zip(STRIPS,EXPECTED,strict=True))
    expected = dict(adapters=5,symbols=list(SYMBOLS),negative=reader.CONTROL,
                    scores=5632,different=523,kernels=kernels,
                    sha256="7d42b5143cde88f633991a48cdde7f392c6970c7c6cadd76b165bfd3865bf401")
    need(json.dumps(record["bridge"],sort_keys=True)==json.dumps(expected,sort_keys=True),
         "Different registers, x1 or strip results")
    coff = record["coff"]
    need(set(coff)=={"command","normalized","sections","frames","kernels"} and
         coff["command"]==reader.COMMAND and set(coff["frames"])==set(STRIPS) and
         set(coff["sections"])=={".text",".rdata",".pdata",".xdata"} and
         coff["kernels"]==kernels,"Different Windows code, tables or inventory")
    prior = None
    for name in STRIPS:
        frame = coff["frames"][name]
        need(set(frame)=={"start","end","xdata","unwind"} and
             all(type(frame[k]) is int and frame[k]>=0 for k in ("start","end","xdata")) and
             frame["start"]%32==0 and frame["xdata"]%4==0 and frame["unwind"]==UNWIND.hex() and
             frame["end"]-frame["start"]==kernels[name]["size"],"COFF entry and unwind "+name)
        if prior:
            need(frame["start"]==((prior["end"]+31)&~31) and frame["xdata"]==prior["xdata"]+len(UNWIND),
                 "Unexpected COFF spacing")
        prior = frame
    hashes = [*src.values(),*products.values(),coff["normalized"],*coff["sections"].values()]
    need(all(re.fullmatch(r"[0-9a-f]{64}",s) for s in hashes),"Invalid SHA-256")


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--source",type=Path)
    action.add_argument("--check",type=Path)
    parser.add_argument("--zig",default="zig")
    parser.add_argument("--pins",type=Path)
    parser.add_argument("--build",type=Path)
    args = parser.parse_args()
    if args.check:
        validate(json.loads(args.check.read_bytes()),args.pins,args.build)
        print("PASS Win64 split and fused Q5_K strips, register preservation and COFF unwind records")
    else:
        report = capture(args.source.resolve(strict=True),args.zig)
        validate(report,args.pins,args.build)
        print(json.dumps(report,sort_keys=True,indent=2))
