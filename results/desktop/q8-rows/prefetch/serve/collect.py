"""Verify the Q8_0 screen and replay score checks and eight rounds of four settings."""
import gzip
from itertools import combinations
from pathlib import Path
from statistics import median
import subprocess as sp
import sys
from types import ModuleType
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
if not (HERE/"stream.py").is_file():
    sys.path[:0] = [str(HERE.parent/k) for k in ("proof","native")]
import build
import native
import stream as r
from build import BASE, PARENT, digest, need

SOURCE = "d1d03ad851a248b506b1d5275c3d0259703f14b9cf96a3f3c0d8ff22b9e6f257"
CASES = {f"{mode}-{k}":(mode,k) for k in ("check","avx2","time") for mode in ("mapped","repack")}
ARMS = ("plain","unroll","t0_8","t1_16")
LABELS = dict(zip("ABCD",ARMS,strict=True))
ORDER = ["ABDC","BCAD","CDBA","DACB","DACB","CDBA","BCAD","ABDC"]
PAIRS = tuple(combinations(ARMS,2))
METRICS = dict(body="First to last token",wall="Complete request",first="Time to first token",
               prompt="Server prompt",decode="Server decode")


def load(path,expected):
    body = path.read_bytes()
    need(digest(body)==expected,"Changed helper "+path.name)
    mod = ModuleType(path.stem)
    mod.__file__ = str(path)
    exec(compile(body,str(path),"exec"),mod.__dict__)
    return mod


# Reuse the append-only capture writer and the independent two-way patch replay.
with patch.dict(sys.modules,{"gemv":r}):
    four = load(build.ROOT/"results/desktop/avx512/q4-decode/four/collect.py",
                "da9a33b79c80801eae8a8349107ac40185376c4e6059ef126fb4dc52c6c0822d")
archive = four.archive
archive.HERE = HERE if (HERE/"patch.py").is_file() else HERE.parent/"kernel"
archive.CASES = CASES
archive.TOOLS = ("README.md","build.py","collect.py","test_collect.py","stream.py","test_stream.py",
                 "patch.py","identity.py","native.py","check.cpp")


def screening():
    folder = build.ROOT/build.SCREEN
    probe = load(folder/"capture.py","b2a816fad5be176a3721c1d6038b34ca96f3e2750d0b1179973c6182a7b63b72")
    files = {k:(folder/k).read_bytes() for k in (*probe.TOOLS,*probe.RAW,"receipt.json","summary.md")}
    sums = (folder/"SHA256SUMS").read_bytes()
    need(digest(sums)=="4e5b526e3b7525fa74207caed1b3b533f52181a86ed9df1cd3f124fa1be8ea05" and
         sums==probe.ledger(dict(sorted(files.items()))) and probe.validate(files,False)==files["summary.md"],
         "Screening archive changed")
    rows = probe.stats(files["timings.tsv"],probe.scores(files["check.log"]))
    need(tuple(k for k,v in rows.items() if probe.aggregate(v)[-1])==ARMS[2:],"Wrong qualifying hints")
    return digest(files["receipt.json"])


SCREEN = screening()


def manifest(meta,_link,source=None,history=False):
    need(meta["base.txt"]==(BASE+"\n").encode() and digest(meta["parent.sha256"])==PARENT and
         digest(meta["source.sha256"])==SOURCE,"Unexpected parent or source")
    pins = meta["launch.sha256"]
    r.identity(pins)
    files = r.table(pins)
    parent,code,before,after = (r.table(meta[k+".sha256"]) for k in ("parent","source","before","after"))
    need(before==build.BEFORE and after.keys()==before.keys() and parent|after==code and
         all(parent[k]==before[k]!=after[k] for k in before),"Expected four edits")
    need(files==code|{r.BINARY:files[r.BINARY],r.DRIVER:digest(Path(r.__file__).read_bytes())},
         "Different server or driver manifest")
    delta = gzip.decompress(meta["release.patch.gz"])
    targets = [s for s in delta.decode().splitlines() if s.startswith("diff --git ")]
    need(targets==[f"diff --git a/{k} b/{k}" for k in sorted(after)],"Unexpected patch targets")
    need(meta["native.log"]==native.expected(),"Missing native checks")
    build.check_build(meta["build.json"],files,SOURCE,digest(delta))
    if source:
        r.snapshot(source.resolve(),pins)
        need(build.receipt(source,SOURCE,digest(delta))==meta["build.json"],"Changed native build")
    if history:
        four.verify_history(BASE,parent,before,after,delta)
        sp.check_output([sys.executable,"-BS",build.SCREEN/"capture.py","--history"],cwd=build.ROOT)
    return dict(base=BASE,parent=PARENT,source=SOURCE,screen=SCREEN,server=files[r.BINARY],
                driver=files[r.DRIVER],manifest=digest(pins),patch=digest(delta),
                native=digest(meta["native.log"]),build=digest(meta["build.json"]))


def name(key,ext):
    return f"hint206-{key}.{ext}"


def work(doc):
    """Compare every answer to the first pass and all four vocabulary traces."""
    setup = ("warm","cache","brief")
    counts = {"warm":25,"cache":32,"brief":278}
    timed = doc["phase"]=="time"
    rows = doc["rows"]
    need(len(rows)==(76 if timed else 12),"Request count")
    answers = {}
    for i,row in enumerate(rows):
        task = row["name"]
        if i<12:
            need((row["pair"],row["place"],row["arm"],task)==(0,i//3,ARMS[i//3],setup[i%3]),
                 "Setup order")
        answer = [row[k] for k in ("ids","tokens","text","stop")]
        need(task in counts and len(row["ids"])==counts[task] and row["cache_n"]==0 and
             answers.setdefault(task,answer)==answer,"Input, answer or cache work changed")
    launches = doc["launches"]
    trace = launches["plain"]["trace"]
    isa = "AVX2-FMA" if doc["phase"]=="avx2" else "AVX-512 VNNI"
    markers,gemv = {},{}
    for arm in ARMS:
        e = launches[arm]
        need(e["trace"]==trace,"Full-vocabulary or delivered-token differences")
        hints = [x for x in e["kernels"] if x.startswith("llmcpu Q8_0 prefetch ")]
        markers[arm] = len(hints)
        gemv[arm] = int("llmcpu Q8_0 GEMV "+isa in e["kernels"])
        need(not hints or hints==[f"llmcpu Q8_0 prefetch {arm} AVX-512 VNNI"],"Unexpected kernel")
    repack = sum(e["repacked"] for e in launches.values())
    active = doc["phase"]!="avx2" and any(gemv.values())
    need(markers=={k:int(active and k!="plain") for k in ARMS},"Unexpected dispatch")
    if timed:
        need(not trace,"Unexpected timing trace")
    else:
        s = doc["summary"]
        outputs = sum(len(v[1]) for v in answers.values())
        scores = [x for x in trace if x.startswith("llmcpu slots scores ")]
        need(len(scores)==outputs and all(x.split()[-2]=="151936" for x in scores),"Score count")
        need((s["requests"],s["prompts"],s["outputs"],s["fp32"])==(3,335,outputs,151936*outputs),
             "Diagnostic totals")
        need(s["markers"]==markers and s["gemv"]==gemv,"Dispatch summary")
    return dict(answers=digest(r.encode(answers)),repacked=repack,markers=markers,gemv=gemv)


def elapsed(row):
    t = row["clock"]
    need(len(t)==(50 if row["name"]=="cache" else 66) and t==sorted(t) and
         t[0]<t[1]<t[-2]<t[-1],"Invalid delivery clocks")
    return dict(first=t[1]-t[0],body=t[-2]-t[1],wall=t[-1]-t[0],
                prompt=row["prompt_ms"]/1000,decode=row["predicted_ms"]/1000)


def paired(times,left,right):
    a,b = times[left],times[right]
    need(len(a)==len(b)==8 and min(a+b)>0,"Missing or nonpositive interval")
    ratios = [x/y for x,y in zip(a,b,strict=True)]
    def split(want):
        selected = [v for v,order in zip(ratios,ORDER,strict=True)
                    if (order.index(left)<order.index(right))==want]
        need(len(selected)==4,"Unbalanced comparison")
        return median(selected)
    return dict(ratios=ratios,paired=median(ratios),wins=sum(x>y for x,y in zip(a,b)),
                overall=sum(a)/sum(b),left_first=split(True),right_first=split(False))


def verify_times(doc):
    """Group requests by round in wire order. Sum intervals before pairing."""
    rows = doc["rows"][12:]
    need(len(rows)==64,"Missing requests")
    runs = []
    for i,order in enumerate(ORDER):
        sizes = ("cache","brief") if i%2==0 else ("brief","cache")
        group = {}
        for j,letter in enumerate(order):
            span = {}
            for k,task in enumerate(sizes):
                row = rows[8*i+2*j+k]
                need((row["pair"],row["place"],row["arm"],row["name"])==(i+1,j,LABELS[letter],task),
                     "Unbalanced request order")
                span[task] = elapsed(row)
            span["total"] = {m:span["cache"][m]+span["brief"][m] for m in METRICS}
            group[letter] = span
        runs.append(group)
    summary = doc["summary"]
    need(set(summary)==set(four.TASKS),"Workload names")
    for key,stats in summary.items():
        need(set(stats)==set(METRICS),"Interval names")
        for metric,item in stats.items():
            times = {k:[v[k][key][metric] for v in runs] for k in LABELS}
            medians = {LABELS[a]:median(v) for a,v in times.items()}
            comparisons = {LABELS[a]+"/"+LABELS[b]:paired(times,a,b) for a,b in combinations(LABELS,2)}
            need(item==dict(medians=medians,comparisons=comparisons),"Changed ratios "+key+" "+metric)


def replay(raw,pins):
    keys = [k for k in CASES if name(k,"json") in raw]
    need(keys and set(raw)=={name(k,e) for k in keys for e in ("json","log")},"Missing or unknown report")
    records = {}
    for key in keys:
        mode,phase = CASES[key]
        refs = []
        if phase=="time":
            for kind in ("check","avx2"):
                proof = mode+"-"+kind
                need(proof in records,"Missing "+proof)
                refs.append(raw[name(proof,"json")])
        doc = r.validate(raw[name(key,"json")],pins,*refs)
        need(doc["phase"]==phase and doc["config"]["key"]==mode and doc["config"]["model"]=="qwen3-0.6b",
             "Wrong phase, model or weight mode")
        need(r.console(doc)==raw[name(key,"log")],"Different console transcript")
        evidence = work(doc)
        if phase=="time":
            need(evidence==records[mode+"-check"]["evidence"],"Timing and score-check evidence differ")
            verify_times(doc)
        records[key] = dict(originals={name(key,e):digest(raw[name(key,e)]) for e in ("json","log")},
                            summary=doc["summary"],evidence=evidence)
    return records


def comparisons(stats):
    lines = ["| Interval | Left | Right | Paired | Right wins | Left first | Right first | Overall |",
             "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for metric,label in METRICS.items():
        for a,b in PAIRS:
            m = stats[metric]["comparisons"][a+"/"+b]
            lines.append(f"| {label} | {a} | {b} | {m['paired']:.4f}× | {m['wins']}/8 | "
                         f"{m['left_first']:.4f}× | {m['right_first']:.4f}× | {m['overall']:.4f}× |")
    return lines


def report(records):
    lines = ["# Q8_0 prefetch on Qwen3 0.6B with three CPU workers","",
             "[Method](README.md) · [All ratios](captures.json) · [Native checks](native.log) · [Build](build.json)","",
             "All four settings matched on prompt and output IDs, answer text and vocabulary score digests "
             "within each check. Counts include the arithmetic warm-up and describe one setting. The last "
             "three columns count servers reporting a repacked buffer, the Q8_0 matrix-vector kernel or "
             "one of the three experimental loops.","",
             "| Weight option | Check | Log | Prompt IDs | Generated IDs | FP32 scores | Repacked | Q8_0 | Experimental |",
             "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for key,record in records.items():
        mode,phase = CASES[key]
        if phase=="time":
            continue
        s,e = record["summary"],record["evidence"]
        label = "Automatic" if phase=="check" else "AVX2"
        lines.append(f"| {mode} | [{label}](raw/{name(key,'json')}.gz) | [Log](raw/{name(key,'log')}.gz) | "
                     f"{s['prompts']:,} | {s['outputs']} | {s['fp32']:,} | {e['repacked']}/4 | "
                     f"{sum(e['gemv'].values())}/4 | {sum(e['markers'].values())}/4 |")
    for key,record in records.items():
        mode,phase = CASES[key]
        if phase!="time":
            continue
        stats,e = record["summary"],record["evidence"]
        route = ("All three experimental settings reported their requested loops."
                 if any(e["markers"].values()) else
                 "No experimental loop ran. These timings compare fallback executions.")
        lines += ["",f"## Weight option {mode}","",
                  f"[Raw timings](raw/{name(key,'json')}.gz) · [Log](raw/{name(key,'log')}.gz)","",
                  f"{route} Each timed answer reproduced the automatic score check. "
                  "Times are medians in milliseconds. Rates count tokens after the first, divided by the median "
                  "first-to-last duration. Each total adds both durations within a round before taking the median.","",
                  "| Workload | Setting | First to last | Complete | First token | Server prompt | Server decode | Tokens/s |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for task,tokens in (("total",110),("cache",47),("brief",63)):
            for arm in ARMS:
                times = [stats[task][k]["medians"][arm] for k in METRICS]
                cells = " | ".join(f"{t*1000:,.2f}" for t in times)
                lines.append(f"| {four.TASKS[task]} | {arm} | {cells} | {tokens/times[0]:.2f} |")
        lines += ["","### Both requests combined","",
                  "Paired is the median of eight left/right duration ratios. Above one favors the right setting. "
                  "Order columns show the median of four ratios per order. Overall divides the sums. "
                  "Ties count as zero wins.",""]
        lines += comparisons(stats["total"])
        for task in ("cache","brief"):
            lines += ["","<details>",f"<summary>{four.TASKS[task]} comparisons</summary>",""]
            lines += comparisons(stats[task])+["","</details>"]
    return ("\n".join(lines)+"\n").encode()


archive.name,archive.manifest,archive.replay,archive.report = name,manifest,replay,report


def main(argv=None,folder=HERE):
    four.main(argv,folder)


if __name__=="__main__":
    main()
