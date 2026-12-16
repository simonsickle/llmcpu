"""Verify combined Q4_K and Q6_K records, patch orders and four-way timings."""
import gzip
from io import BytesIO
from itertools import combinations
import json
from math import isclose
from pathlib import Path
from statistics import median
import subprocess as sp
import sys
import tarfile
from tempfile import TemporaryDirectory

import build
from build import digest, four, need, FOUR

HERE = Path(__file__).resolve().parent
if not (HERE/"gemv.py").is_file():
    sys.path[:0] = [str(HERE.parent/s) for s in ("proof","gemv")]
import gemv
import native

BASE = "4f3555ff9988346ee11cfda370c329fd2a7d3be08331f01be521f7b8f86da980"
Q6 = {"src/desktop/"+k for k in ("CMakeLists.txt","dispatch.cpp","kquants_vl.S","rows.h")}
Q6.add("tests/kquants.cpp")
EDITED = four.EDITED | Q6
CASES = four.CASES
archive = four.archive
archive.INPUTS = archive.INPUTS | {"q4":"q4.log"}


def verify_history(parent, after, delta):
    # All operations are in temporary directories. Verify the first stage
    # against its own archive, then require identical bytes in both orders.
    raw = sp.check_output(["git","archive","--format=tar",BASE,"--",
                           "src","scripts","tests","examples","Makefile","llmcpu.ps1"],cwd=four.ROOT)
    with tarfile.open(fileobj=BytesIO(raw)) as tree:
        old = {p.name:tree.extractfile(p).read() for p in tree if p.isfile()}
    need({k:digest(v) for k,v in old.items()}==parent, "Different base sources")
    def files(folder):
        return {str(p.relative_to(folder)):digest(p.read_bytes()) for p in folder.rglob("*") if p.is_file()}
    def apply(folder,body):
        sp.run(["git","apply","--no-index","--whitespace=error-all","-"],cwd=folder,input=body,check=True)
    six = Path(native.__file__).with_name("patch.py")
    steps = [(),(FOUR/"patch.py",six),(six,FOUR/"patch.py")]
    with TemporaryDirectory() as tmp:
        for i,order in enumerate(steps):
            root = Path(tmp)/str(i)
            for k in EDITED:
                p = root/k
                p.parent.mkdir(parents=True,exist_ok=True)
                p.write_bytes(old[k])
            if not order:
                apply(root,delta)
            for j,script in enumerate(order):
                patch = Path(tmp)/f"{i}-{j}.patch"
                sp.run([sys.executable,"-BS",script,root,patch],check=True)
                apply(root,patch.read_bytes())
                if i==1 and j==0:
                    first = gemv.table((FOUR/"after.sha256").read_bytes())
                    need(files(root)==({k:parent[k] for k in EDITED}|first), "Different Q4_K intermediate")
            need(files(root)==after, "Combined source differs for order "+str(i))


def manifest(meta, _link, source=None, history=False):
    need(meta["base.txt"]==(BASE+"\n").encode()==(FOUR/"base.txt").read_bytes(), "Different base commit")
    pins = meta["launch.sha256"]
    gemv.identity(pins)
    launch = gemv.table(pins)
    server = launch.pop(gemv.BINARY)
    need(launch.pop(gemv.DRIVER)==digest(Path(gemv.__file__).read_bytes()), "Different driver")
    before = gemv.table(meta["before.sha256"])
    need(before.keys()==EDITED and len(EDITED)==9, "Expected nine original files")
    after = {k:launch[k] for k in EDITED}
    need(all(before[k]!=after[k] for k in EDITED) and gemv.ledger(after)==meta["after.sha256"], "Wrong edits")
    q4 = gemv.table((FOUR/"after.sha256").read_bytes())
    need(q4.keys()==four.EDITED and all(q4[k]==after[k] for k in four.EDITED-Q6), "Wrong Q4_K sources")
    parent = launch | before
    need(len(parent)==352 and gemv.ledger(parent)==meta["parent.sha256"]==(FOUR/"parent.sha256").read_bytes(),
         "Different parent")
    need(gemv.ledger(launch)==meta["source.sha256"], "Wrong source export")
    code = digest(meta["source.sha256"])
    delta = gzip.decompress(meta["release.patch.gz"])
    headers = [s for s in delta.decode().splitlines() if s.startswith("diff --git ")]
    need(headers==[f"diff --git a/{k} b/{k}" for k in sorted(after)], "Unexpected patch targets")
    need(meta["native.log"]==native.expected() and meta["q4.log"]==four.native.expected(), "Native controls")
    build.check(meta["build.json"],server,code,digest(delta))
    if source:
        gemv.snapshot(source.resolve(),pins)
        need(build.receipt(source,code,digest(delta))==meta["build.json"], "Build changed")
    if history:
        verify_history(parent,after,delta)
    return dict(base=BASE,server=server,source=code,manifest=digest(pins),patch=digest(delta),
                native=digest(meta["native.log"]),q4=digest(meta["q4.log"]),build=digest(meta["build.json"]))


def name(key, ext):
    return f"gemv134-{key}.{ext}"


METRICS = {"body":"First to last token","wall":"Complete request","first":"Time to first token",
           "decode":"Server decode","prefill":"Server prompt"}
TASKS = four.TASKS
ARMS = ("plain","q4","q6","both")
PAIRS = tuple(combinations(ARMS,2))
ORDERS = ("ABDC","BCAD","CDBA","DACB","DACB","CDBA","BCAD","ABDC")
LABEL = dict(zip(ARMS,"ABCD"))


def verify_times(doc):
    # Independent of the model driver's group-by-arm calculation, group
    # consecutive launches by round and compare every pair within each.
    launches = doc["launches"]
    need(len(launches)==4*len(ORDERS), "Expected eight complete rounds")
    rounds = []
    for i,order in enumerate(ORDERS):
        by_arm = {}
        for pos,label in enumerate(order):
            entry = launches[4*i+pos]
            arm = entry["arm"]
            need(LABEL.get(arm)==label and entry["pair"]==i+1, "Launch order")
            values = {}
            for row in entry["rows"]:
                task = row["name"]
                if task=="warm":
                    continue
                need(task in ("cache","brief") and task not in values, "Timing task")
                c = row["clock"]
                need(len(c)==(50 if task=="cache" else 66), "Clock length")
                values[task] = dict(first=c[1]-c[0],body=c[-2]-c[1],wall=c[-1]-c[0],
                                    decode=row["predicted_ms"]/1000,prefill=row["prompt_ms"]/1000)
                need(all(t>0 for t in values[task].values()), "Nonpositive elapsed time")
            need(set(values)=={"cache","brief"}, "Missing timing task")
            values["total"] = {k:values["cache"][k]+values["brief"][k] for k in METRICS}
            by_arm[arm] = values
        rounds.append(by_arm)
    for key in TASKS:
        for metric in METRICS:
            stats = doc["summary"][key][metric]
            times = {arm:[r[arm][key][metric] for r in rounds] for arm in ARMS}
            need(stats["medians"]=={arm:median(v) for arm,v in times.items()}, "Arm medians")
            for left,right in PAIRS:
                a,b = times[left],times[right]
                ratios = [x/y for x,y in zip(a,b)]
                lr = [order.index(LABEL[left])<order.index(LABEL[right]) for order in ORDERS]
                first,second = ([v for v,k in zip(ratios,lr) if k==want] for want in (True,False))
                need(len(first)==len(second)==4, "Unbalanced pair")
                expected = dict(paired=median(ratios),left_first=median(first),right_first=median(second),
                                overall=sum(a)/sum(b))
                label = left+"/"+right
                actual = stats["comparisons"][label]
                need(len(actual["ratios"])==8 and
                     all(isclose(v,w,rel_tol=1e-12) for v,w in zip(ratios,actual["ratios"])) and
                     actual["wins"]==sum(y<x for x,y in zip(a,b)) and
                     all(isclose(v,actual[k],rel_tol=1e-12) for k,v in expected.items()),
                     "Paired timing statistics "+key+" "+metric+" "+label)


def replay(raw, pins):
    keys = [k for k in CASES if name(k,"json") in raw]
    need(keys and set(raw)=={name(k,e) for k in keys for e in ("json","log")}, "Missing or unknown report")
    records = {}
    for key in keys:
        tag,phase = CASES[key]
        refs = []
        if phase=="time":
            for mode in ("check","avx2"):
                proof = tag+"-"+mode
                need(proof in records, "Missing "+proof)
                refs.append(raw[name(proof,"json")])
        doc = gemv.validate(raw[name(key,"json")],pins,*refs)
        need(doc["phase"]==phase and doc["config"]["model"]==gemv.MODELS[tag], "Wrong model or phase")
        need(gemv.console(doc)==raw[name(key,"log")], "Console mismatch "+key)
        if phase=="time":
            verify_times(doc)
        records[key] = dict(originals={name(key,e):digest(raw[name(key,e)]) for e in ("json","log")},
                            summary=doc["summary"])
    return records


def ratio_line(label,s):
    return (f"| {label} | {s['paired']:.4f}× | {s['wins']}/8 | {s['left_first']:.4f}× | "
            f"{s['right_first']:.4f}× | {s['overall']:.4f}× |")


def comparisons(summary,contrasts):
    lines = ["| Interval, left / right | Paired | Right wins | Left first | Right first | Overall |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for left,right in contrasts:
        for metric,title in METRICS.items():
            label = f"{title}, {LABEL[left]} / {LABEL[right]}"
            lines.append(ratio_line(label,summary[metric]["comparisons"][left+"/"+right]))
    return lines


def report(records):
    lines = ["# Combining Q4_K and Q6_K singleton kernels", "",
             "[Method](README.md) · [Build](build.json) · [All ratios](captures.json) · "
             "[Q4_K checks](q4.log) · [Q6_K checks](native.log)", "",
             "The same binary runs four settings. A uses the original rows, B groups Q4_K rows, "
             "C groups Q6_K rows and D enables both. The score checks include the arithmetic warm-up. "
             "Counts describe one setting. All four must match the earlier single-row score trace on that CPU path.", "",
             "| Model | CPU path | Console | Requests | Prompt IDs | Output IDs | EOS | FP32 per setting |",
             "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for key,row in records.items():
        tag,phase = CASES[key]
        if phase=="time":
            continue
        s = row["summary"]
        label = "Automatic" if phase=="check" else "AVX2"
        lines.append(f"| {gemv.MODELS[tag]} | [{label}](raw/{name(key,'json')}.gz) | "
                     f"[Log](raw/{name(key,'log')}.gz) | {s['requests']} | {s['prompts']:,} | "
                     f"{s['outputs']:,} | {s['eos']} | {s['fp32']:,} |")
    for key,row in records.items():
        tag,phase = CASES[key]
        if phase!="time":
            continue
        s = row["summary"]
        lines += ["",f"## {gemv.MODELS[tag]} on three workers","",
                  f"[Original timings](raw/{name(key,'json')}.gz) · [Console](raw/{name(key,'log')}.gz)", "",
                  "These are median times in milliseconds. The combined rows sum times within each launch "
                  "before taking medians. Tokens/s covers the intervals after each first token, "
                  "using 47 tokens for the CPU cache question and 63 for the library newsletter.", "",
                  "| Request | Setting | First to last | Complete | First token | Server decode | Server prompt | Tokens/s |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for task,ids in (("total",110),("cache",47),("brief",63)):
            for arm in ARMS:
                times = [s[task][metric]["medians"][arm] for metric in METRICS]
                cells = " | ".join(f"{v*1000:,.2f}" for v in times)
                lines.append(f"| {TASKS[task]} | {LABEL[arm]} | {cells} | {ids/times[0]:.2f} |")
        lines += ["", "### Both requests combined","",
                  "Paired divides the left time by the right time in each round and takes the median. "
                  "Above one favors the right setting. The order columns show the four-round medians "
                  "for each relative order. Overall divides sums across all eight rounds. Ties count as zero wins.",""]
        lines += comparisons(s["total"],PAIRS)
        for task in ("cache","brief"):
            lines += ["","<details>",f"<summary>{TASKS[task]} comparisons</summary>",""]
            lines += comparisons(s[task],PAIRS)
            lines += ["","</details>"]
    return ("\n".join(lines)+"\n").encode()


archive.name,archive.manifest,archive.replay,archive.report = name,manifest,replay,report


def main(argv=None, folder=HERE):
    argv = sys.argv[1:] if argv is None else argv
    archive.main(["--link" if k=="--base" else k for k in argv],folder)


if __name__=="__main__":
    main()
