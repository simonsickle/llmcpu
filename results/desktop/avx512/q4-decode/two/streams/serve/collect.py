"""Replay the Q4_K screen, two-slot target checks and matched comparisons."""
from contextlib import chdir
import gzip
import re
from itertools import combinations
from math import prod
from pathlib import Path
from statistics import median
import sys
from types import ModuleType
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
if not (HERE/"pairs.py").is_file():
    sys.path[:0] = [str(HERE.parent/k) for k in ("proof","native")]
import build
import native
import pairs as r
from build import digest,need

BASE = "8a31e4cb612b7b87166ee7ab3408e2c45b014d38f815d220742e0fad3d1b338a"
PARENT = "88e44f2a6b820c3f0c30c40545b9dd9c862816d98a110af8da93a81efca1368b"
SOURCE = "95a2e0cad10684fb27c94af29f967e58173782bc6922d1ec59d53f2744fe76ed"
PATCH = "6f1257b2ce8f6429b452c1d1e87f661354afd4fa51bdcb98f5468d3c1a22293c"
CASES = ("check","avx2","time")
ARMS = ("plain","split","t0_2")
PAIRS = tuple(combinations(ARMS,2))
ROOT = build.ROOT
PILOT = ROOT/"results/desktop/avx512/q4-decode/two/streams"


def load(path,expected):
    body = path.read_bytes()
    need(digest(body)==expected,"Changed verifier "+path.name)
    mod = ModuleType(path.stem)
    mod.__file__ = str(path)
    exec(compile(body,str(path),"exec"),mod.__dict__)
    return mod


# Share the append-only archive writer and two-way patch reconstruction.
with patch.dict(sys.modules,{"gemv":r}):
    four = load(ROOT/"results/desktop/avx512/q4-decode/four/collect.py",
                "da9a33b79c80801eae8a8349107ac40185376c4e6059ef126fb4dc52c6c0822d")
archive = four.archive
archive.HERE = HERE if (HERE/"patch.py").is_file() else HERE.parent/"kernel"
archive.CASES = CASES
archive.TOOLS = ("README.md","build.py","collect.py","test_collect.py","pairs.py","test_pairs.py",
                 "patch.py","identity.py","native.py","check.cpp")


def screening(history=False):
    probe = build.identity.screen
    files = {k:(PILOT/k).read_bytes() for k in (*probe.TOOLS,*probe.RAW,"receipt.json","summary.md")}
    sums = (PILOT/"SHA256SUMS").read_bytes()
    need(digest(sums)=="268519f255c52beefe86e730d5ea83833d16d192985acae4ec4e51ef909f6896" and
         sums==probe.ledger(dict(sorted(files.items()))),"Screening files")
    with chdir(ROOT):
        need(probe.validate(files,history)==files["summary.md"],"Screening report changed")
    rows = probe.stats(files["timings.tsv"],probe.scores(files["check.log"]))
    passed = [k for k,v in rows.items() if probe.aggregate(v)[-1]]
    need(passed==["split","t0_2","t1_4","t1_6"],"Qualifying kernels")
    # Compare products of six exact paired medians before taking any roots.
    best = max(passed,key=lambda k:prod(row["paired"] for row in rows[k][:6]))
    need(best=="t0_2","Different leading streaming result")
    return dict(receipt=digest(files["receipt.json"]),timings=digest(files["timings.tsv"]),
                qualified=passed,selected=["split",best])


def manifest(meta,_link,source=None,history=False):
    need(meta["base.txt"]==(BASE+"\n").encode() and digest(meta["parent.sha256"])==PARENT and
         digest(meta["source.sha256"])==SOURCE,"Unexpected parent or source")
    pins = meta["launch.sha256"]
    r.identity(pins)
    files = r.table(pins)
    parent,code,before,after = (r.table(meta[k+".sha256"]) for k in ("parent","source","before","after"))
    need(len(parent)==360 and len(before)==6 and before==build.BEFORE and after.keys()==before.keys() and
         parent|after==code and all(parent[k]==before[k]!=after[k] for k in before),"Expected six edits")
    need(files==code|{r.BINARY:files[r.BINARY],r.DRIVER:digest(Path(r.__file__).read_bytes())},
         "Changed deployment")
    delta = gzip.decompress(meta["release.patch.gz"])
    need(digest(delta)==PATCH,"Different source patch")
    need(meta["native.log"]==native.expected(),"Missing native checks")
    build.check_build(meta["build.json"],files,SOURCE,digest(delta))
    if source:
        r.snapshot(source.resolve(),pins)
        need(build.receipt(source.resolve(),SOURCE,digest(delta))==meta["build.json"],"Changed native build")
    if history:
        four.verify_history(BASE,parent,before,after,delta)
    return dict(base=BASE,parent=PARENT,source=SOURCE,screen=screening(history),server=files[r.BINARY],
                driver=files[r.DRIVER],manifest=digest(pins),patch=digest(delta),
                native=digest(meta["native.log"]),build=digest(meta["build.json"]))


def name(key,ext):
    return f"dual213-{key}.{ext}"


def replay(raw,pins):
    keys = [k for k in CASES if name(k,"json") in raw]
    need(keys and set(raw)=={name(k,e) for k in keys for e in ("json","log")},"Missing or unknown report")
    records = {}
    for key in keys:
        refs = []
        if key=="time":
            need(all(k in records for k in CASES[:2]),"Both diagnostics required")
            refs = [raw[name(k,"json")] for k in CASES[:2]]
        doc = r.validate(raw[name(key,"json")],pins,*refs)
        need(doc["phase"]==key and r.console(doc)==raw[name(key,"log")],"Different phase or transcript")
        evidence = independent(doc)
        if key=="time":
            need(evidence["answers"]==records["check"]["evidence"]["answers"],"Changed timed outputs")
            verify_times(doc)
        records[key] = dict(originals={name(key,e):digest(raw[name(key,e)]) for e in ("json","log")},
                            summary=doc["summary"],evidence=evidence)
    return records


TASKS = {"cache":49,"brief":174}
ORDER = ("ABC","ACB","BCA","BAC","CAB","CBA")
METRICS = dict(wall_ms="Both complete",first_ms="Both first tokens",body_ms="Later first to later last",
               cache_ms="Cache question",brief_ms="Newsletter")


def scores(row,trace):
    """Recover each logical output from the position and slot in the trace."""
    pending = {}
    for reply in row["replies"]:
        for i,token in enumerate(reply["tokens"]):
            key = reply["slot"],len(reply["ids"])-1+i
            need(key not in pending,"Ambiguous target position")
            pending[key] = (reply["name"],i,token)
    by_task = {k:[] for k in TASKS}
    views = []
    for line in trace:
        if line.startswith("llmcpu slots view "):
            views.append([])
        need(views,"Missing target graph")
        views[-1].append(line)
    need(len(views)==row["calls"],"Graph counts")
    dual = 0
    for group in views:
        mode,n,slot,start,pp,count,prompt = map(int,group[0].split()[3:])
        need(mode==(0 if row["arm"]=="solo" else 2) and pp in (0,1) and count in (1,2) and
             prompt==n*pp and (start==0 and count==1 if pp else n==count),"Graph shape")
        need(len(group)==3*count,"Score or token coverage")
        if count==2:
            need(slot==0 and mode==2 and group[1]=="llmcpu slots order 2 3","Independent slots")
            dual += 1
        for i in range(count):
            hit = re.fullmatch(r"llmcpu slots scores ([01]) (\d+) ([01]) 151936 ([0-9a-f]{64})",group[count+i])
            need(hit and int(hit[1])==slot+i and int(hit[3])==pp,"Score owner or vocabulary")
            key = slot+i,int(hit[2])
            need(key in pending and (i or key[1]==(n-1 if pp else start)),"Score position")
            task,j,tok = pending.pop(key)
            need(j==len(by_task[task]) and pp==int(j==0) and group[2*count+i]==f"llmcpu delivered {tok}",
                 "Wrong token or step")
            by_task[task].append(hit[4])
    need(not pending and dual==row["n2"],"Undelivered token or wrong number of paired steps")
    return by_task


def independent(doc):
    """Check the workload and graph counts independently of the launch driver."""
    timed = doc["phase"]=="time"
    arms = ARMS if timed else ("solo",*ARMS)
    runs = doc["launches"]
    rows = doc["rows"]
    need(len(rows)==(21 if timed else 4) and set(runs)==set(arms),"Expected launch and request counts")
    counts = {a:[] for a in arms}
    answers = {}
    gold = None
    for i,row in enumerate(rows):
        pair,place = divmod(i,3) if timed else (0,i)
        arm = ARMS["ABC".index(ORDER[pair-1][place])] if pair else arms[place]
        need((row["pair"],row["place"],row["arm"])==(pair,place,arm),"Unexpected order")
        # A paired step contributes two tokens but only one decode call.
        # Reconstruct the delta from cumulative counters before counting it.
        metrics = row["metrics"]
        n = len(counts[arm])
        calls = metrics["n_decode_total"]-(128*n-sum(counts[arm]))
        need(metrics["tokens_predicted_total"]==128*(n+1) and metrics["prompt_tokens_total"]==223*(n+1)
             and metrics["prompt_tokens_cached_total"]==metrics["spec_decode_num_draft_tokens_total"]==0
             and calls==row["calls"] and calls+row["n2"]==128 and
             (row["n2"]==0 if arm=="solo" else 60<=row["n2"]<=63),"Unexpected decode calls")
        counts[arm].append(128-calls)
        names = ("brief","cache") if pair and not pair%2 else ("cache","brief")
        for j,(name,item) in enumerate(zip(names,row["replies"],strict=True)):
            need((item["name"],item["slot"])==(name,0 if arm=="solo" else j) and
                 len(item["ids"])==item["prompt_n"]==TASKS[name] and item["cache_n"]==0 and
                 len(item["tokens"])==item["predicted_n"]==64 and item["stop"]=="limit","Changed work")
            result = [item[k] for k in ("ids","tokens","text","stop")]
            need(answers.setdefault(name,result)==result,"Different input IDs, output IDs or text")
        trace = runs[arm]["trace"]
        if timed:
            need(not trace,"Per-token diagnostics during timing")
        else:
            actual = scores(row,trace)
            if gold is None:
                gold = actual
            need(gold==actual,"Different FP32 target scores")
    markers = {}
    for arm in arms:
        events = [s for s in runs[arm]["kernels"] if s.startswith("llmcpu Q4_K two ")]
        enabled = doc["phase"]!="avx2" and arm in ARMS[1:]
        need(events==([f"llmcpu Q4_K two {arm} AVX-512 VNNI"] if enabled else []),"Wrong two-input kernel")
        markers[arm] = len(events)
    s = doc["summary"]
    n = 7 if timed else 1
    need(tuple(s[k] for k in ("requests","prompts","outputs","fp32"))==
         (2*n,223*n,128*n,0 if timed else 128*151936),"Incorrect totals")
    need(s["markers"]==markers and s["counts"]==counts,"Different dispatch or graph counts")
    return dict(answers=digest(r.encode(answers)),scores=digest(r.encode(gold)) if gold else None)


def elapsed(row):
    times = {reply["name"]:reply["clocks"] for reply in row["replies"]}
    release = row["origin_ns"]
    for t in times.values():
        arr = t["arrival_ns"]
        need(len(arr)==64 and arr==sorted(arr) and release<t["start_ns"]<arr[0]<arr[-1]<t["end_ns"],
             "Unordered or incomplete stream clocks")
    first = max(t["arrival_ns"][0] for t in times.values())
    last = max(t["arrival_ns"][-1] for t in times.values())
    end = max(t["end_ns"] for t in times.values())
    need(max(t["start_ns"] for t in times.values())<min(t["arrival_ns"][0] for t in times.values())
         and first<min(t["arrival_ns"][-1] for t in times.values()),"Requests did not overlap")
    values = dict(wall_ms=end-release,first_ms=first-release,body_ms=last-first)
    values.update({name+"_ms":t["end_ns"]-t["start_ns"] for name,t in times.items()})
    return {k:v/1e6 for k,v in values.items()}


def paired(rounds,a,b):
    xs,ys = ([e[k] for e in rounds] for k in (a,b))
    ratios = [x/y for x,y in zip(xs,ys,strict=True)]
    def split(before):
        part = [v for v,e in zip(ratios,rounds,strict=True) if (list(e).index(a)<list(e).index(b))==before]
        need(len(part)==3,"Order imbalance")
        return median(part)
    return dict(ratios=ratios,paired=median(ratios),wins=sum(x>y for x,y in zip(xs,ys)),
                overall=sum(xs)/sum(ys),left_first=split(True),right_first=split(False))


def verify_times(doc):
    rows = doc["rows"][3:]
    groups = []
    for i,seq in enumerate(ORDER):
        group = rows[3*i:3*i+3]
        need([x["arm"] for x in group]==[ARMS["ABC".index(k)] for k in seq],"Unbalanced rounds")
        groups.append({x["arm"]:elapsed(x) for x in group})
    stats = doc["summary"]["metrics"]
    need(set(stats)==set(METRICS),"Wrong interval set")
    for field in METRICS:
        rounds = [{arm:d[field] for arm,d in e.items()} for e in groups]
        medians = {arm:median(d[arm] for d in rounds) for arm in ARMS}
        comparisons = {a+"/"+b:paired(rounds,a,b) for a,b in PAIRS}
        need(stats[field]==dict(medians=medians,comparisons=comparisons),"Mismatched pair statistics "+field)


def report(records):
    lines = ["# Two simultaneous Qwen2.5 1.5B requests on three CPU workers","",
             "[Method](README.md) · [All comparisons](captures.json) · [Native checks](native.log) · "
             "[Build](build.json) · [Single-worker screen](../summary.md)","",
             "For each recorded CPU path, all three two-slot settings matched the serial reference on "
             "prompt and output IDs, text and every delivered token’s FP32 vocabulary score digest. "
             "Each setting processes 223 input tokens and returns 128 tokens across the two answers.","",
             "A two-input call computes one new token for each slot. Up to 63 such calls are possible "
             "after the first tokens. The marker confirms the first use of the selected loop. "
             "It does not count how many matrix products used it.","",
             "| CPU path | Log | Setting | Target calls | Two-input calls | FP32 scores checked | Variant marker |",
             "| --- | --- | --- | ---: | ---: | ---: | ---: |"]
    for key in CASES[:2]:
        if key in records:
            s = records[key]["summary"]
            label = "AVX-512 VNNI" if key=="check" else "AVX2"
            for arm in ("solo",*ARMS):
                count, = s["counts"][arm]
                lines.append(f"| [{label}](raw/{name(key,'json')}.gz) | [Log](raw/{name(key,'log')}.gz) | "
                             f"{arm} | {128-count} | {count} | {s['fp32']:,} | {s['markers'][arm]} |")
    if "time" not in records:
        return ("\n".join(lines)+"\n").encode()
    stats = records["time"]["summary"]
    metrics = stats["metrics"]
    lines += ["","## Six matched rounds with AVX-512 VNNI","",
              "[Raw timings](raw/dual213-time.json.gz) · [Log](raw/dual213-time.log.gz)","",
              "Each timed pair reproduced the AVX-512 answers. Combined throughput divides 128 tokens "
              "by the median time from simultaneous release until both streams closed. This includes the "
              "two prompts and excludes startup and warm-up. Times are medians in milliseconds. "
              "The final column shows the number of two-input calls in each measured round.","",
              "| Setting | Combined tokens/s | Both complete | Both first tokens | Later first to later last | Two-input calls |",
              "| --- | ---: | ---: | ---: | ---: | --- |"]
    for arm in ARMS:
        wall,first,body = (metrics[k]["medians"][arm] for k in ("wall_ms","first_ms","body_ms"))
        counts = ", ".join(map(str,stats["counts"][arm][1:]))
        lines.append(f"| {arm} | {128000/wall:.2f} | {wall:,.2f} | {first:,.2f} | {body:,.2f} | {counts} |")
    lines += ["","Each paired ratio is the median of six left/right duration ratios. Above one favors the right "
              "setting. Each order column covers three rounds. Overall divides the sums. Individual request "
              "times run from that request’s submission through stream closure.","",
              "| Interval | Left | Right | Left ms | Right ms | Paired | Right wins | Left first | Right first | Overall |",
              "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for field,label in METRICS.items():
        values = metrics[field]
        for left,right in PAIRS:
            d = values["comparisons"][left+"/"+right]
            times = values["medians"]
            lines.append(f"| {label} | {left} | {right} | {times[left]:,.2f} | {times[right]:,.2f} | "
                         f"{d['paired']:.4f}× | {d['wins']}/6 | {d['left_first']:.4f}× | "
                         f"{d['right_first']:.4f}× | {d['overall']:.4f}× |")
    lines += ["","### Duration ratios by round","",
              "Both complete uses stream closure. Later first to later last runs from the later first token "
              "to the later final token, which can come from a different stream.","",
              "| Interval | Left / right | 1 | 2 | 3 | 4 | 5 | 6 |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for field in ("wall_ms","body_ms"):
        for a,b in PAIRS:
            ratios = metrics[field]["comparisons"][a+"/"+b]["ratios"]
            lines.append(f"| {METRICS[field]} | {a} / {b} | "+" | ".join(f"{v:.4f}×" for v in ratios)+" |")
    return ("\n".join(lines)+"\n").encode()


archive.name,archive.manifest,archive.replay,archive.report = name,manifest,replay,report


def main(argv=None,folder=HERE):
    four.main(argv,folder)


if __name__=="__main__":
    main()
