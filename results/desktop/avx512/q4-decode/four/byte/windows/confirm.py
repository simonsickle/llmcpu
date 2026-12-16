"""Call both mapped Q4_K strips as Win64 callees and verify their COFF objects."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess as sp
from types import ModuleType
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
PRIOR = Path("results/desktop/avx512/q5-decode/four/windows/confirm.py")
path = next(d/PRIOR for d in HERE.parents if (d/PRIOR).is_file())
raw = path.read_bytes()
if sha256(raw).hexdigest()!="a625cd4b7deeee689d470ef73c787ecb9871b92112aa9caaec83be69025a2d93":
    raise ValueError("Different six-argument ABI helper")
base = ModuleType("q5")
base.__file__ = str(path)
exec(compile(raw,str(path),"exec"),base.__dict__)
reader,need,digest = base.reader,base.need,base.digest

# The Q4_K and Q5_K strip signatures, stack frame and saved registers
# coincide. Their instruction bodies and resolved constants differ.
pinned = base.PINNED.copy()
del pinned["src/desktop/q5four_512.inc"]
pinned["src/desktop/q4four_dp_512.inc"] = "6f22bb6f5fa1d32121b978812fb4fd91f65fa166118c20c0911a55104db438a0"
STRIPS = ("llmcpu_q4raw4_512","llmcpu_q4raw4_dp_512")
SYMBOLS = ("llmcpu_q4raw_prep_512","llmcpu_q4raw_prepared_512",*STRIPS)
EXPECTED = [
    dict(size=1332,sha256="b4bd02c5e94dc2178662e2929d45f1fc49e7e5b74720d4fa6ccb1bac584ad768",
         table_reads=12,tables_sha256="0c7317d00061e805dfb3d6aa55b923c01a7bbf3986829c8f812371a67781025c",
         branches=[[1122,"jne",288],[1250,"jne",232]],
         instructions=dict(vpdpbusd=0,vpermt2w=0,vpdpwssd=8,vfmadd231ps=3,vpmaddubsw=16,vmovss=1,vextractps=3)),
    dict(size=1352,sha256="52c52a9f1195bf969bc41af66138abac9b48484cca332fb4695a14d1aca2ab71",
         table_reads=11,tables_sha256="75390313b98dadab0314363e1d1d9134d992975faec725bdd2a49ff07754e505",
         branches=[[1142,"jne",288],[1270,"jne",232]],
         instructions=dict(vpdpbusd=16,vpermt2w=8,vpdpwssd=4,vfmadd231ps=3,vpmaddubsw=0,vmovss=1,vextractps=3)),
]
SCORES = 2*2*4*8*(8+12+24+68)
OUTPUT = "6017dc909ef473f739a02d1d17e30658b6b8f1f8030d219668da2fb3ebc57c90"


def bridge(source,work):
    abi = base.load(source/"scripts/check_win64_abi.py",pinned["scripts/check_win64_abi.py"])
    win = reader.run("cc","-E","-P","-x","assembler-with-cpp","-D_WIN32=1",source/reader.SOURCE)
    asm,obj,entry,names,exe = (work/k for k in ("windows.s","windows.o","entry.s","names","probe"))
    asm.write_text(abi.for_elf(win))
    sp.run(["cc","-c",asm,"-o",obj],check=True)
    names.write_text("".join(f"{s} win_{s}\n" for s in SYMBOLS))
    sp.run(["objcopy","--redefine-syms",names,obj],check=True)
    entry.write_text((source/"tests/win64_abi.S").read_text()
                     +f"\n.bss\n.globl coverage\ncoverage: .zero {len(SYMBOLS)}\n"
                     +"".join(abi.adapter(s,i) for i,s in enumerate(SYMBOLS))
                     +"".join(base.entry_check(s) for s in STRIPS))
    sp.run(["cc","-O2","-std=c11",f"-DENTRY_COUNT={len(SYMBOLS)}",source/"tests/win64_abi.c",
            HERE/"probe.c",obj,entry,*("-Wl,--wrap=win_"+s for s in STRIPS),"-o",exe],check=True)
    env = {k:v for k,v in os.environ.items() if not k.startswith("LLMCPU_")}
    bad = sp.run([exe],env=env|{"LLMCPU_ABI_CLOBBER":"1"},capture_output=True,text=True,timeout=60)
    need(bad.returncode==90 and bad.stderr.splitlines()==[reader.CONTROL],"Missed deliberate XMM6 clobber")
    run = sp.run([exe],env=env,capture_output=True,check=True,timeout=60)
    need(run.stderr.splitlines()==[b"Entered 4 of 4 Win64 assembly wrappers"] and len(run.stdout)==4*SCORES,
         "Incomplete Win64 probe")
    return dict(adapters=len(SYMBOLS),symbols=list(SYMBOLS),negative=reader.CONTROL,scores=SCORES,
                sha256=digest(run.stdout),kernels=base.inspect(exe,False))


def capture(source,zig):
    with patch.multiple(base,HERE=HERE,STRIPS=STRIPS,SYMBOLS=SYMBOLS,PINNED=pinned,
                        EXPECTED=EXPECTED,bridge=bridge):
        return base.capture(source,zig)


def validate(record,pins=None,build=None):
    need(set(record)=={"source","products","bridge","coff","zig","probe"} and
         isinstance(record["zig"],str) and record["zig"] and
         record["probe"]==digest((HERE/"probe.c").read_bytes()),"Probe or record inventory")
    source,products = record["source"],record["products"]
    need(set(source)=={*pinned,reader.SOURCE} and pinned.items()<=source.items() and
         set(products) in (set(),{"server","checker"}),"Sources or product inventory")
    if pins:
        rows = pins.read_text().splitlines()
        known = {k:h for h,k in (s.split("  ",1) for s in rows)}
        need(len(known)==len(rows) and source.items()<=known.items() and products and
             products["server"]==known.get(reader.SERVER),"Different launch inputs")
    if build:
        data = json.loads(build.read_bytes())
        need(products=={k:data[k] for k in ("server","checker")},"Different Linux binaries")
    kernels = dict(zip(STRIPS,EXPECTED,strict=True))
    expected = dict(adapters=len(SYMBOLS),symbols=list(SYMBOLS),negative=reader.CONTROL,
                    scores=SCORES,sha256=OUTPUT,kernels=kernels)
    need(json.dumps(record["bridge"],sort_keys=True)==json.dumps(expected,sort_keys=True),
         "Different Win64 bridge, scores or code")
    obj = record["coff"]
    need(set(obj)=={"command","normalized","sections","frames","kernels"} and
         obj["command"]==reader.COMMAND and set(obj["frames"])==set(STRIPS) and
         set(obj["sections"])=={".text",".rdata",".pdata",".xdata"} and obj["kernels"]==kernels,
         "Unexpected Windows object, instructions or tables")
    end = unwind_end = 0
    for name in STRIPS:
        f = obj["frames"][name]
        need(set(f)=={"start","end","xdata","unwind"} and
             all(type(f[k]) is int for k in ("start","end","xdata")) and
             f["start"]%32==0 and f["xdata"]%4==0 and f["unwind"]==base.UNWIND.hex() and
             f["start"]>=end and f["xdata"]>=unwind_end and f["end"]-f["start"]==kernels[name]["size"],
             "Wrong Win64 unwind record "+name)
        end,unwind_end = f["end"],f["xdata"]+len(base.UNWIND)
    hashes = [*source.values(),*products.values(),obj["normalized"],*obj["sections"].values()]
    need(all(re.fullmatch("[0-9a-f]{64}",h) for h in hashes),"Invalid SHA-256")


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--source",type=Path)
    mode.add_argument("--check",type=Path)
    cli.add_argument("--zig",default="zig")
    cli.add_argument("--pins",type=Path)
    cli.add_argument("--build",type=Path)
    args = cli.parse_args()
    result = json.loads(args.check.read_bytes()) if args.check else capture(args.source.resolve(strict=True),args.zig)
    validate(result,args.pins,args.build)
    if args.check:
        print("PASS Win64 four-row Q4_K byte dots, stack arguments and COFF unwind records")
    else:
        print(json.dumps(result,sort_keys=True,indent=2))
