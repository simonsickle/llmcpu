"""Check paired two-input AVX-512 Q4_K runs and replay the model trial decision."""
from argparse import ArgumentParser
from fractions import Fraction
from hashlib import sha256
from io import BytesIO
import json
from math import prod
from pathlib import Path
import re
from statistics import geometric_mean, median
import subprocess as sp
from tarfile import open as tar_open

HERE = Path(__file__).resolve().parent
BASE = "5ac4d89ba567576132498cd715f28df8bd71fbcc672a9775ea2f351d939189d1"
SOURCES = "45b09926422cd5ccd85ec11df9fdd3403a2dd764073713d5c874f9cb03da74f6"
WIDTHS = (1024,1536,2560,3072,8960,9728)
ORDER = ("AB","BA","BA","AB","BA","AB","AB","BA")
ARMS = {"A":"x1","B":"dual"}
INPUTS = ("build.sh","run.sh","dual.inc","check.cpp","bench.cpp","sources.sha256","capture.py")
TOOLS = (*INPUTS,"test_capture.py","README.md")
RAW = ("guard.log","check.log","timings.tsv")
PRODUCTS = ("variants.S","variants.o","check","bench")
GUARD = b"PASS Q4_K dual AVX-512 VNNI guarded inputs and both score arrays\n"


def need(ok,message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def ledger(files):
    return "".join(digest(v)+"  "+k+"\n" for k,v in files.items()).encode()


def encoded(value):
    return (json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()


def geometry(i):
    k = WIDTHS[i%6]
    size = 128*(k//256)*144
    n = ((64<<20)+size-1)//size
    return (k,128,n,1) if i<6 else (k,128,1,n)


def lines(raw,n):
    rows = raw.decode("ascii").split("\n")
    need(len(rows)==n+1 and rows[-1]=="","Incomplete records")
    return rows[:-1]


def scores(raw):
    records = lines(raw,13)
    need(records.pop()=="PASS","Incomplete score checks")
    out = []
    for i,line in enumerate(records):
        row = line.split("\t")
        need(row[:-1]==list(map(str,geometry(i))) and re.fullmatch("[0-9a-f]{16}",row[-1]),
             "Wrong score shape or digest")
        out.append(row[-1])
    return out


def stats(raw,checks):
    records = iter(lines(raw,192))
    need(len(checks)==12,"Missing reference hashes")
    rows = []
    for i,code in enumerate(checks):
        k,strip,strips,passes = geometry(i)
        size = strip*(k//256)*144
        ticks = {"A":[],"B":[]}
        ratios = []
        for r,order in enumerate(ORDER):
            for j,arm in enumerate(order):
                fields = next(records).split("\t")
                prefix = list(map(str,(*geometry(i),r,j,ARMS[arm])))
                need(fields[:-2]==prefix and re.fullmatch("[1-9][0-9]{0,18}",fields[-2])
                     and int(fields[-2])<2**63 and fields[-1]==code,"Invalid interval "+"/".join(prefix))
                ticks[arm].append(int(fields[-2]))
            ratios.append(Fraction(ticks["A"][-1],ticks["B"][-1]))
        def split(order):
            return median(v for v,o in zip(ratios,ORDER,strict=True) if order==o)
        work = size*strips*passes
        rows.append(dict(a=work/median(ticks["A"]),b=work/median(ticks["B"]),
                         paired=median(ratios),wins=sum(v>1 for v in ratios),ab=split("AB"),ba=split("BA")))
    return rows


def aggregate(rows):
    need(len(rows)==12,"Incomplete shapes")
    # Compare products of exact rational medians. Rounding for display
    # cannot promote a run lying exactly on a strict boundary.
    series = [[r[k] for r in rows[:6]] for k in ("paired","ab","ba")]
    wins = sum(r["wins"] for r in rows[:6])
    floor = min(r["paired"] for r in rows)
    passed = (wins>=32 and floor>=Fraction(97,100) and
              all(prod(values)>Fraction(limit,100)**6 for values,limit in zip(series,(106,102,102),strict=True)))
    return (*map(geometric_mean,series),wins,float(floor),passed)


def report(rows,r):
    m,ab,ba,wins,floor,passed = aggregate(rows)
    out = ["# Two-input Q4_K projection on AVX-512 VNNI","",
           "[Method](README.md) · [Clocks](timings.tsv) · [Build](receipt.json) · [Scores](check.log)","",
           f"One Linux worker on {r['processor']}, logical CPU {r['cpu']}. "
           "A calls the original kernel for every output row. B writes both output arrays directly. "
           "These synthetic projections measure kernel time. Ratios above one favor B.","",
           "| Stream mean | Stream wins | A first | B first | Lowest median across all cases | Qualifies for a model trial |",
           "| ---: | ---: | ---: | ---: | ---: | --- |",
           f"| {m:.4f}× | {wins}/48 | {ab:.4f}× | {ba:.4f}× | {floor:.4f}× | {'Yes' if passed else 'No'} |","",
           "## Individual cases","",
           "Each strip contains 128 rows. Rates divide logical weight bytes by the median duration. "
           "The paired column uses eight A/B ratios. Each launch order has four pairs.","",
           "| Case | Width | Strips | Passes | A GB/s | B GB/s | Paired | B wins | A first | B first |",
           "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for i,row in enumerate(rows):
        k,_,strips,passes = geometry(i)
        out.append(f"| {'Stream' if i<6 else 'Repeat'} | {k:,} | {strips} | {passes} | "
                   f"{row['a']:.2f} | {row['b']:.2f} | {float(row['paired']):.4f}× | {row['wins']}/8 | "
                   f"{float(row['ab']):.4f}× | {float(row['ba']):.4f}× |")
    return ("\n".join(out)+"\n").encode()


def history(manifest):
    need(digest(manifest)==SOURCES,"Source inventory")
    keys = [line.split("  ")[1] for line in manifest.decode().splitlines()]
    raw = sp.check_output(["git","archive",BASE,*keys])
    with tar_open(fileobj=BytesIO(raw)) as tree:
        files = {k:tree.extractfile(k).read() for k in keys}
    need(ledger(files)==manifest,"Historical source changed")
    main = files["src/desktop/kquants_vl.S"]
    anchor = b'#include "q4rows_512.inc"\n'
    need(main.count(anchor)==1,"Assembly insertion point")
    return main.replace(anchor,anchor+b'#include "dual.inc"\n')+b'.comm ggml_table_f32_f16,262144,64\n'


def inspect(path):
    codes = {}
    for name in ("llmcpu_q4rows_pack2","llmcpu_q4rows_2","llmcpu_q4dual_512"):
        text = sp.check_output(["objdump","-dw","-Mintel","--disassemble="+name,path],text=True)
        need(" <"+name+">:" in text,"Missing "+name)
        body = bytearray()
        for line in text.splitlines():
            if not re.match(r"\s*[0-9a-f]+:\t",line):
                continue
            _,raw,op = line.split("\t")
            insn = bytes.fromhex(raw)
            # A link changes the final disp32 of these RIP-relative table loads.
            body.extend(insn[:-4]+bytes(4) if "[rip" in op else insn)
        need(body.endswith(b"\xc3"),"Incomplete "+name)
        codes[name] = digest(body)
        if name!="llmcpu_q4rows_pack2":
            n = 1 if name=="llmcpu_q4rows_2" else 4
            need(text.count("vpdpbusd ")==8*n and text.count("vpdpwssd ")==2*n,"VNNI products")
    # Check all nonconstant vector memory operands of the four-row kernel.
    # Each header and the two 64-byte code loads exactly span a 144-byte row.
    rows = ("r8","r8+r10","rax","rax+r10")
    expected = [("XMMWORD",reg,0) for reg in rows]
    expected += [(size,"r9+rcx",offset) for size,offset in
                 (("XMMWORD",640),("XMMWORD",512),("DWORD",576),("XMMWORD",528),("DWORD",592))]
    expected += [("ZMMWORD","r9+rcx",offset) for offset in range(0,512,64)]
    expected += [("ZMMWORD",reg,off) for reg in rows for off in (16,80)]
    expected += [("XMMWORD","rdx",0),("XMMWORD","r11",0)]
    found = []
    for op in text.splitlines():
        if "\tv" in op and "[" in op and "[rip" not in op:
            operand = re.search(r"(\w+) (?:PTR|BCST) \[([^]]+)\]",op)
            need(operand,"Unknown vector address")
            addr,_,offset = operand[2].replace("*1","").partition("+0x")
            found.append((operand[1],addr,int(offset or "0",16)))
    need(found==expected,"Weight, activation or destination address")
    for item in ("r10,rcx,0x90","rcx,rcx,0x2c0","r8,0x90","rax,0x90","rcx,0x2c0",
                 "rdx,0x10","r11,0x10","eax,0x4"):
        need(text.count(" "+item+"\n")==1,"Unexpected stride "+item)
    return codes


def verify_sites(native):
    reference = inspect(native/"variants.o")
    for k in ("check","bench"):
        need(inspect(native/k)==reference,"Different linked instructions in "+k)


def capture(native,tools):
    verify_sites(native)
    files = {k:(native/k).read_bytes() for k in (*PRODUCTS,*RAW,"tools","cpu","inputs.sha256")}
    for name,keys in (("native",(*PRODUCTS,*RAW[:2],"tools","inputs.sha256")),("timing",("timings.tsv","cpu"))):
        need((native/(name+".sha256")).read_bytes()==ledger({k:files[k] for k in keys}),"Changed "+name)
    need(files["inputs.sha256"]==ledger({k:tools[k] for k in INPUTS}),"Changed harness")
    need(all(files[k].startswith(b"\x7fELF") for k in PRODUCTS[1:]),"Expected ELF objects")
    need(re.fullmatch(rb"(0|[1-9][0-9]*)\n",files["cpu"]),"Unexpected CPU")
    model = next(line.split(":",1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                 if line.startswith("model name"))
    return encoded(dict(base=BASE,processor=model,cpu=int(files["cpu"]),compilers=files["tools"].decode().splitlines(),
                        products={k:digest(files[k]) for k in PRODUCTS},
                        logs={k:digest(files[k]) for k in RAW},inputs=digest(ledger(tools))))


def validate(data,check_history):
    need(digest(data["sources.sha256"])==SOURCES,"Source inventory")
    r = json.loads(data["receipt.json"])
    need(encoded(r)==data["receipt.json"] and set(r)=={"base","processor","cpu","compilers","products","logs","inputs"}
         and r["base"]==BASE and r["processor"] and type(r["cpu"]) is int and r["cpu"]>=0
         and len(r["compilers"])==3 and all(r["compilers"]) and set(r["products"])==set(PRODUCTS)
         and len(set(r["products"].values()))==len(PRODUCTS)
         and all(re.fullmatch("[0-9a-f]{64}",h) for h in r["products"].values())
         and r["logs"]=={k:digest(data[k]) for k in RAW}
         and r["inputs"]==digest(ledger({k:data[k] for k in TOOLS})),"Unexpected receipt")
    need(data["guard.log"]==GUARD,"Guard checks")
    if check_history:
        need(digest(history(data["sources.sha256"]))==r["products"]["variants.S"],"Assembly changed")
    return report(stats(data["timings.tsv"],scores(data["check.log"])),r)


def main():
    cli = ArgumentParser(description=__doc__)
    for arg in ("objects","native","write"):
        cli.add_argument("--"+arg,type=Path)
    cli.add_argument("--history",action="store_true")
    args = cli.parse_args()
    if args.objects:
        need(not (args.write or args.native or args.history),"Object inspection only")
        verify_sites(args.objects)
        print("PASS Q4_K AVX-512 VNNI objects")
        return
    need(not args.write or args.native,"Supply --native for a new archive")
    data = {k:(HERE/k).read_bytes() for k in TOOLS}
    data.update({k:((args.native or HERE)/k).read_bytes() for k in RAW})
    data["receipt.json"] = (capture(args.native,{k:data[k] for k in TOOLS}) if args.native else
                            (HERE/"receipt.json").read_bytes())
    data["summary.md"] = validate(data,args.history)
    data["SHA256SUMS"] = ledger(dict(sorted(data.items())))
    dest = args.write or HERE
    if args.write:
        dest.mkdir(parents=True)
        for k,v in data.items():
            with (dest/k).open("xb") as f:
                f.write(v)
    need(all((dest/k).read_bytes()==v for k,v in data.items()),"Different archive bytes")
    print(data["summary.md"].decode().split("## Individual")[0].strip())
    print("PASS",len(data),"files")


if __name__=="__main__":
    main()
