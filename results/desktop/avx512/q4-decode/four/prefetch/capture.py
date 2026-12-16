"""Audit the seven-way Q4_K prefetch trial and regenerate its results."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import geometric_mean, median
import subprocess as sp
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
BASE = "6921092a04e1c3d392a57fe09cf0db65779b24f1f571140df99420745b8a416b"
ARMS = ("baseline","t0_2","t0_4","t0_6","t1_2","t1_4","t1_6")
SHAPES = ((1536,128),(2560,128),(8960,128),(9728,128),(2560,3072),(9728,852),(2560,128))
GATE = ("A hint qualifies for a model trial if its geometric mean of the six stream medians is at least "
        "1.03×, it wins at least 56 of 84 stream pairs, both launch-order geometric means exceed 1×, "
        "and no median across the seven cases falls below 0.97×.")
RAW = ("guard.log","check.log","timings.tsv")
TOOLS = ("generate.py","check.cpp","bench.cpp","build.sh","run.sh","sources.sha256","capture.py","test_capture.py","README.md")
PRODUCTS = ("variants.S","variants.o","check","bench")


def need(condition,message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def order(i):
    seq = [ARMS[(k+i)%7] for k in (0,1,6,2,5,3,4)]
    return seq if i<7 else seq[::-1]


def stats(raw):
    """Validate every position before computing medians and order splits."""
    lines = raw.decode("ascii").splitlines()
    need(len(lines)==686 and raw.endswith(b"\n"),"Expected seven complete cases")
    records = iter(lines)
    cells = {a:[] for a in ARMS[1:]}
    for index,(k,strip) in enumerate(SHAPES):
        size = strip*k//256*144
        count = ((128<<20)+size-1)//size
        strips,passes = (1,count) if index==6 else (count,1)
        ticks = {a:[] for a in ARMS}
        for i in range(14):
            for slot,arm in enumerate(order(i)):
                fields = next(records).split("\t")
                expected = list(map(str,(k,strip,strips,passes,i,slot,arm)))
                need(fields[:-1]==expected and re.fullmatch("[1-9][0-9]*",fields[-1]),
                     "Shape, order or duration at "+"/".join(expected))
                ticks[arm].append(int(fields[-1]))
        for arm in ARMS[1:]:
            a,b = ticks["baseline"],ticks[arm]
            ratios = [x/y for x,y in zip(a,b,strict=True)]
            early = [order(i).index("baseline")<order(i).index(arm) for i in range(14)]
            need(sum(early)==7,"Pair order imbalance")
            def split(first):
                return median(v for v,e in zip(ratios,early,strict=True) if e==first)
            work = size*count
            cells[arm].append(dict(a=work/median(a),b=work/median(b),paired=median(ratios),
                                   wins=sum(v>1 for v in ratios),base_first=split(True),hint_first=split(False)))
    return cells


def aggregate(rows):
    gm = lambda key: geometric_mean(row[key] for row in rows[:6])
    paired,a,b = map(gm,("paired","base_first","hint_first"))
    wins = sum(row["wins"] for row in rows[:6])
    floor = min(row["paired"] for row in rows)
    return paired,wins,a,b,floor,paired>=1.03 and wins>=56 and min(a,b)>1 and floor>=.97


def report(raw):
    cells = stats(raw)
    lines = ["# Four-row Q4_K software prefetch","",
             "[Method](README.md) · [Clocks](timings.tsv) · [Provenance](receipt.json) · [Guards](guard.log)","",
             GATE,"","## Stream results across six shapes","",
             "| Hint | Mean paired | Wins | Baseline first | Hint first | Lowest of seven | Qualifies |",
             "| --- | ---: | ---: | ---: | ---: | ---: | --- |"]
    for arm,rows in cells.items():
        paired,wins,a,b,floor,passed = aggregate(rows)
        lines.append(f"| {arm} | {paired:.4f}× | {wins}/84 | {a:.4f}× | {b:.4f}× | {floor:.4f}× | "
                     f"{'Yes' if passed else 'No'} |")
    lines += ["","## Individual shapes","",
              "Rates are logical weight GB/s from median durations. The ratios divide baseline time by hint time "
              "within each round. Values above one favor the hint. Each order column covers seven rounds. "
              "The reuse case repeatedly reads one strip.","",
              "| Case | Width | Rows | Hint | Baseline GB/s | Hint GB/s | Paired | Wins | Baseline first | Hint first |",
              "| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for i,(k,strip) in enumerate(SHAPES):
        for arm,rows in cells.items():
            d = rows[i]
            lines.append(f"| {'Reuse' if i==6 else 'Stream'} | {k:,} | {strip:,} | {arm} | {d['a']:.2f} | "
                         f"{d['b']:.2f} | {d['paired']:.4f}× | {d['wins']}/14 | {d['base_first']:.4f}× | "
                         f"{d['hint_first']:.4f}× |")
    return ("\n".join(lines)+"\n").encode()


def encoded(value):
    return (json.dumps(value,sort_keys=True,indent=2)+"\n").encode()


def ledger(files):
    return "".join(digest(v)+"  "+k+"\n" for k,v in files.items()).encode()


def capture(native,tools):
    files = {k:(native/k).read_bytes() for k in (*PRODUCTS,*RAW)}
    for name,keys in (("native",(*PRODUCTS,*RAW[:2])),("timing",RAW[2:])):
        need((native/(name+".sha256")).read_bytes()==ledger({k:files[k] for k in keys}),"Changed "+name)
    keys = ("build.sh","run.sh","generate.py","check.cpp","bench.cpp","sources.sha256","capture.py")
    need((native/"inputs.sha256").read_bytes()==ledger({k:tools[k] for k in keys}),"Changed harness")
    need(all(files[k].startswith(b"\x7fELF") for k in PRODUCTS[1:]),"Expected Linux objects")
    model = next(line.split(":",1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                 if line.startswith("model name"))
    return encoded(dict(base=BASE,processor=model,cpu=int((native/"cpu").read_text()),
                        compilers=(native/"tools").read_text().splitlines(),
                        products={k:digest(files[k]) for k in PRODUCTS},
                        logs={k:digest(files[k]) for k in RAW},inputs=digest(ledger(tools))))


def validate(data,history):
    need(digest(data["sources.sha256"])=="4a71dac7edbe2ff53cac9eca674e27f76ca2f803bca92c8105aab63aabe3ef87",
         "Unexpected kernel inputs")
    r = json.loads(data["receipt.json"])
    need(encoded(r)==data["receipt.json"] and r["base"]==BASE and r["processor"] and
         type(r["cpu"]) is int and r["cpu"]>=0 and len(r["compilers"])==3 and all(r["compilers"]) and
         set(r["products"])==set(PRODUCTS) and all(re.fullmatch("[0-9a-f]{64}",h) for h in r["products"].values())
         and r["logs"]=={k:digest(data[k]) for k in RAW}
         and r["inputs"]==digest(ledger({k:data[k] for k in TOOLS})),"Unexpected receipt")
    guard = b"PASS 288 guarded views, 49536 FP32 scores per kernel, baseline and six variants match x1\n"
    need(data["check.log"]==b"PASS\n" and data["guard.log"]==guard,"Guard output changed")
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
    body = report(data["timings.tsv"])
    return body.replace(b"\n\n[Method]",f"\n\nOne Linux worker on {r['processor']}, logical CPU {r['cpu']}.\n\n[Method]".encode(),1)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--native",type=Path)
    cli.add_argument("--write",type=Path)
    cli.add_argument("--history",action="store_true")
    a = cli.parse_args()
    need(not a.write or a.native,"Supply --native for a new archive")
    data = {k:(HERE/k).read_bytes() for k in TOOLS}
    data.update({k:((a.native or HERE)/k).read_bytes() for k in RAW})
    data["receipt.json"] = (capture(a.native,{k:data[k] for k in TOOLS}) if a.native else
                            (HERE/"receipt.json").read_bytes())
    data["summary.md"] = validate(data,a.history)
    data["SHA256SUMS"] = ledger(dict(sorted(data.items())))
    dest = a.write or HERE
    if a.write:
        dest.mkdir(parents=True)
        for k,v in data.items():
            with (dest/k).open("xb") as f:
                f.write(v)
    need(all((dest/k).read_bytes()==v for k,v in data.items()),"Different archive bytes")
    print(data["summary.md"].decode().split("## Individual")[0].strip())
    print("PASS",len(data),"files")


if __name__=="__main__":
    main()
