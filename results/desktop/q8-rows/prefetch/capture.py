"""Check the five-way AVX-512 Q8_0 prefetch sweep and replay its model trial decision."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import geometric_mean, median
import subprocess as sp
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
BASE = "4d03b4ab4114f390ef38d9e6547fef741565fc7c6467e041dfa5835790ada62a"
ARMS = ("x8","t0_8","t0_16","t1_8","t1_16")
STREAM = ((1024,128),(2048,128),(3072,128),(1024,3072),(3072,1024),(1024,151936))
SHAPES = STREAM+STREAM[:3]
RAW = ("guard.log","faulting.log","check.log","timings.tsv")
TOOLS = ("generate.py","check.cpp","bench.cpp","build.sh","run.sh","sources.sha256","capture.py","test_capture.py","README.md")
PRODUCTS = ("variants.S","variants.o","faulting.o","check","faulting","bench")
GUARD = b"PASS Q8_0 bounded prefetch guards, exact FP32 scores and signed fallback\n"


def need(ok,message):
    if not ok:
        raise ValueError(message)


def digest(raw):
    return sha256(raw).hexdigest()


def ledger(files):
    return "".join(digest(v)+"  "+k+"\n" for k,v in files.items()).encode()


def encoded(obj):
    return (json.dumps(obj,sort_keys=True,indent=2)+"\n").encode()


def order(i):
    seq = [ARMS[(k+i)%5] for k in (0,1,4,2,3)]
    return seq if i<5 else seq[::-1]


def geometry(i):
    width,rows = SHAPES[i]
    size = rows*(width//32)*34
    n = ((64<<20)+size-1)//size
    return (width,rows,n,1) if i<len(STREAM) else (width,rows,1,n)


def scores(raw):
    lines = raw.decode("ascii").splitlines()
    need(len(lines)==10 and lines[-1]=="PASS" and raw.endswith(b"\n"),"Incomplete score check")
    out = []
    for i,line in enumerate(lines[:-1]):
        fields = line.split("\t")
        need(fields[:-1]==list(map(str,geometry(i))) and re.fullmatch("[0-9a-f]{16}",fields[-1]),
             "Reference shape or hash")
        out.append(fields[-1])
    return out


def stats(raw,checks=None):
    lines = raw.decode("ascii").splitlines()
    need(len(lines)==450 and raw.endswith(b"\n"),"Expected 450 intervals")
    records = iter(lines)
    cells = {a:[] for a in ARMS[1:]}
    for i in range(len(SHAPES)):
        width,rows,strips,passes = geometry(i)
        work = width//32*34*rows*strips*passes
        ticks = {a:[] for a in ARMS}
        signatures = set()
        for r in range(10):
            for slot,arm in enumerate(order(r)):
                fields = next(records).split("\t")
                expected = list(map(str,(*geometry(i),r,slot,arm)))
                need(fields[:-2]==expected and re.fullmatch("[1-9][0-9]{0,18}",fields[-2]) and
                     int(fields[-2])<2**63 and re.fullmatch("[0-9a-f]{16}",fields[-1]),
                     "Order, geometry, clock or digest at "+"/".join(expected))
                ticks[arm].append(int(fields[-2]))
                signatures.add(fields[-1])
        need(len(signatures)==1 and (checks is None or signatures=={checks[i]}),"Output mismatch")
        for arm in ARMS[1:]:
            a,b = ticks["x8"],ticks[arm]
            ratios = [x/y for x,y in zip(a,b,strict=True)]
            early = [order(r).index("x8")<order(r).index(arm) for r in range(10)]
            need(sum(early)==5,"Order imbalance")
            def split(first):
                return median(v for v,e in zip(ratios,early,strict=True) if e==first)
            cells[arm].append(dict(a=work/median(a),b=work/median(b),paired=median(ratios),
                                   wins=sum(v>1 for v in ratios),base_first=split(True),hint_first=split(False)))
    return cells


def aggregate(rows):
    need(len(rows)==len(SHAPES),"Incomplete comparison")
    stream = rows[:len(STREAM)]
    m,a,b = [geometric_mean(r[k] for r in stream) for k in ("paired","base_first","hint_first")]
    wins = sum(r["wins"] for r in stream)
    low = min(r["paired"] for r in stream)
    repeat = min(r["paired"] for r in rows[len(STREAM):])
    return m,wins,a,b,low,repeat,m>1.04 and wins>=40 and low>=.985 and repeat>=.95 and min(a,b)>1.02


def report(raw,checks):
    cells = stats(raw,checks)
    lines = ["# Prefetching Q8_0 weights during generation","",
             "[Method](README.md) · [Clocks](timings.tsv) · [Build](receipt.json) · [Output checks](check.log)","",
             "Each variant combines prefetch with two-block loop unrolling. The original x8 loop is unchanged. "
             "Above one favors the hint. The qualifying rule uses unrounded ratios.","",
             "## Six streaming shapes","",
             "| Hint | Mean paired | Wins | x8 first | Hint first | Lowest stream | Lowest repeat | Qualifies |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    for arm,items in cells.items():
        m,n,a,b,low,repeat,ok = aggregate(items)
        lines.append(f"| {arm} | {m:.4f}× | {n}/60 | {a:.4f}× | {b:.4f}× | {low:.4f}× | {repeat:.4f}× | "
                     f"{'Yes' if ok else 'No'} |")
    lines += ["","## Individual shapes","",
              "Rates count logical weight bytes divided by the median duration. Paired ratios divide "
              "x8 time by hint time in each round. Each order column covers five pairs.","",
              "| Case | Width | Rows | Hint | x8 GB/s | Hint GB/s | Paired | Wins | x8 first | Hint first |",
              "| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for i,(k,rows) in enumerate(SHAPES):
        for arm,items in cells.items():
            d = items[i]
            lines.append(f"| {'Stream' if i<len(STREAM) else 'Repeat'} | {k:,} | {rows:,} | {arm} | "
                         f"{d['a']:.2f} | {d['b']:.2f} | {d['paired']:.4f}× | {d['wins']}/10 | "
                         f"{d['base_first']:.4f}× | {d['hint_first']:.4f}× |")
    return ("\n".join(lines)+"\n").encode()


def verify_sites(native):
    """Read the exact hint addresses and corresponding faulting probes."""
    for product in PRODUCTS[1:]:
        fault = product.startswith("faulting")
        for arm in ARMS:
            symbol = "llmcpu_rows8_1"+("_"+arm if arm!="x8" else "")
            raw = sp.check_output(["objdump","-d","-Mintel","--disassemble="+symbol,native/product],text=True)
            need(f" <{symbol}>:" in raw,"Missing symbol "+symbol)
            found = [(op,address.replace("*1","")) for op,address in re.findall(
                     r"\b(prefetch\w*|cmp)\s+BYTE PTR \[([^]]+)\]",raw)]
            expected = []
            if arm!="x8":
                kind,distance = arm.split("_")
                op = "cmp" if fault else "prefetch"+kind
                offset = 34*int(distance)+(63 if fault else 0)
                expected = [(op,f"{base}{other}+{offset:#x}") for base in ("r8","rax","rax","rax")
                            for other in ("","+r10")]
            need(found==expected and len(re.findall(r"\bprefetch\w*\s",raw))==(0 if fault else len(expected)),
                 f"Unexpected hint sites in {product} {symbol}: {found}")


def capture(native,tools):
    verify_sites(native)
    files = {k:(native/k).read_bytes() for k in (*PRODUCTS,*RAW,"tools","cpu","inputs.sha256")}
    for name,keys in (("native",(*PRODUCTS,*RAW[:3],"tools","inputs.sha256")),("timing",("timings.tsv","cpu"))):
        need((native/(name+".sha256")).read_bytes()==ledger({k:files[k] for k in keys}),"Changed "+name)
    keys = ("build.sh","run.sh","generate.py","check.cpp","bench.cpp","sources.sha256","capture.py")
    need(files["inputs.sha256"]==ledger({k:tools[k] for k in keys}),"Changed harness")
    need(all(files[k].startswith(b"\x7fELF") for k in PRODUCTS[1:]),"Expected Linux objects")
    model = next(line.split(":",1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                 if line.startswith("model name"))
    return encoded(dict(base=BASE,processor=model,cpu=int(files["cpu"]),compilers=files["tools"].decode().splitlines(),
                        products={k:digest(files[k]) for k in PRODUCTS},
                        logs={k:digest(files[k]) for k in RAW},inputs=digest(ledger(tools))))


def validate(data,history):
    need(digest(data["sources.sha256"])=="434c4c212d463b6cf4f4fa07a786ea18ab7eb7c07137d88c51635a35269dd2e3",
         "Unexpected kernel inputs")
    r = json.loads(data["receipt.json"])
    need(encoded(r)==data["receipt.json"] and r["base"]==BASE and r["processor"] and
         type(r["cpu"]) is int and r["cpu"]>=0 and len(r["compilers"])==3 and all(r["compilers"]) and
         set(r["products"])==set(PRODUCTS) and len(set(r["products"].values()))==len(PRODUCTS) and
         all(re.fullmatch("[0-9a-f]{64}",h) for h in r["products"].values()) and
         r["logs"]=={k:digest(data[k]) for k in RAW} and
         r["inputs"]==digest(ledger({k:data[k] for k in TOOLS})),"Unexpected receipt")
    need(data["guard.log"]==data["faulting.log"]==GUARD,"Guard output changed")
    if history:
        import generate
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"src/desktop").mkdir(parents=True)
            for line in data["sources.sha256"].decode().splitlines():
                h,key = line.split("  ")
                raw = sp.check_output(["git","show",BASE+":"+key])
                need(digest(raw)==h,"Historical source changed "+key)
                (root/key).write_bytes(raw)
            need(digest(generate.render(root))==r["products"]["variants.S"],"Assembly changed")
    body = report(data["timings.tsv"],scores(data["check.log"]))
    return body.replace(b"\n\n[Method]",f"\n\nOne Linux worker on {r['processor']}, logical CPU {r['cpu']}.\n\n[Method]".encode(),1)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--objects",type=Path)
    cli.add_argument("--native",type=Path)
    cli.add_argument("--write",type=Path)
    cli.add_argument("--history",action="store_true")
    args = cli.parse_args()
    if args.objects:
        need(not (args.write or args.native or args.history),"Object inspection only")
        verify_sites(args.objects)
        print("PASS Q8_0 hint addresses and guarded reads")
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
