"""Recheck both qualifying prefetch hints and replay the three-setting Qwen comparisons."""
import gzip
import json
from pathlib import Path
from statistics import median
import sys
from types import ModuleType

import build
from build import digest,need,four,FOUR

HERE = Path(__file__).resolve().parent
if not (HERE/"ahead.py").is_file():
    sys.path[:0] = [str(HERE.parent/s) for s in ("proof","native")]
import native
import ahead

BASE = "493d97d14251a1e754993887d09f283a6d07b862bcfc543a772b48e86093ad32"
PARENT = "16d81dd5df397793a7ea1cbc6516f8a025967dd07429e70f575cfbd8deeb3e08"
EDITED = {"src/desktop/"+f for f in ("dispatch.cpp","q4rows_512.inc","q4rows_512.hpp")}|{"tests/q4raw.inc"}
CASES = four.CASES
ARMS = ("x4","t0_2","t1_6")
# Odd and even rounds each use a Latin square. Each setting therefore
# occupies each position once per request order.
ORDER = [tuple(ARMS[int(j)] for j in seq) for seq in ("012","021","120","102","201","210")]
METRICS = four.METRICS|{"gap":"Longest token gap"}
archive = four.archive
archive.HERE = HERE if (HERE/"patch.py").is_file() else HERE.parent/"kernel"
archive.TOOLS = ("README.md","build.py","collect.py","test_collect.py","ahead.py","test_ahead.py",
                 "patch.py","native.py","check.cpp")


def screening():
    """Rebuild the choice of hints from the published single-worker trial."""
    source = FOUR/"prefetch/capture.py"
    code = source.read_bytes()
    need(digest(code)=="2914e9f4a0488aeca68313c1ffb63eeee90cb35585c130782fca20d0bf3566bf","Screen changed")
    probe = ModuleType("prefetch_screen")
    probe.__file__ = str(source)
    exec(compile(code,str(source),"exec"),probe.__dict__)
    data = {k:(source.parent/k).read_bytes() for k in (*probe.TOOLS,*probe.RAW,"receipt.json")}
    need(data["receipt.json"]==build.REFERENCE
         and probe.validate(data,False)==(source.parent/"summary.md").read_bytes(),"Changed screening trial")
    rows = probe.stats(data["timings.tsv"])
    need(tuple(name for name,values in rows.items() if probe.aggregate(values)[-1])==ARMS[1:],"Different qualifiers")
    return digest(data["receipt.json"])


SCREEN = screening()
previous = (FOUR/"captures.json").read_bytes()
need(digest(previous)=="a35a0f06796261425a4bf4ae4115711ee444b02cddcde1994dabacded63e8095","Prior results changed")
checks = json.loads(previous)["captures"]


def manifest(meta,_link,source=None,history=False):
    need(meta["base.txt"]==(BASE+"\n").encode() and digest(meta["parent.sha256"])==PARENT,"Wrong parent sources")
    pins = meta["launch.sha256"]
    ahead.identity(pins)
    files = ahead.table(pins)
    parent,code,before,after = (ahead.table(meta[k+".sha256"]) for k in ("parent","source","before","after"))
    need(len(parent)==358 and set(before)==set(after)==EDITED and parent|after==code and
         all(parent[k]==before[k]!=after[k] for k in EDITED),"Unexpected kernel edits")
    server = files[ahead.BINARY]
    need(files==code|{ahead.BINARY:server,ahead.DRIVER:digest(Path(ahead.__file__).read_bytes())},
         "Different source or launch hash")
    delta = gzip.decompress(meta["release.patch.gz"])
    targets = [s for s in delta.decode().splitlines() if s.startswith("diff --git ")]
    need(targets==[f"diff --git a/{k} b/{k}" for k in sorted(EDITED)],"Unexpected patch targets")
    need(meta["native.log"]==native.expected(),"Missing native checks")
    h = digest(meta["source.sha256"])
    four.check_build(meta["build.json"],server,h,digest(delta))
    build.changed(meta["build.json"])
    if source:
        ahead.snapshot(source.resolve(),pins)
        need(build.receipt(source,h,digest(delta))==meta["build.json"],"Changed build")
    if history:
        four.verify_history(BASE,parent,before,after,delta)
    return dict(base=BASE,parent=PARENT,screen=SCREEN,server=server,source=h,manifest=digest(pins),patch=digest(delta),
                native=digest(meta["native.log"]),build=digest(meta["build.json"]))


def name(key,ext):
    return f"ahead198-{key}.{ext}"


def verify_scores(key,doc):
    expected = checks[key]["summary"]
    wide = int(key.endswith("-check"))
    s = doc["summary"]
    for field in ("requests","prompts","outputs","fp32","eos"):
        need(s[field]==expected[field],"Different count for "+field)
    need(s["markers"]==dict(x4=0,t0_2=wide,t1_6=wide),"Wrong hint activation")
    need(s["x4_markers"]==dict.fromkeys(ARMS,wide),"Wrong four-row activation")
    for run in doc["launches"]:
        lines = [t for t in run["trace"] if t.startswith("llmcpu slots scores ")]
        need(len(lines)==s["outputs"] and all(t.split()[-2]=="151936" for t in lines),"Wrong score count")
        arm = run["arm"]
        marks = [t for t in run["kernels"] if "Q4_K prefetch " in t]
        need(marks==([f"llmcpu Q4_K prefetch {arm} AVX-512 VNNI"] if wide and arm!="x4" else []),
             "Unexpected prefetch marker")


def elapsed(launch):
    values = {}
    for row in launch["rows"]:
        task = row["name"]
        if task=="warm":
            continue
        need(task in ("cache","brief") and task not in values,"Timing workload")
        clock = row["clock"]
        need(len(clock)==(50 if task=="cache" else 66),"Wrong clock length")
        gaps = [b-a for a,b in zip(clock[1:-2],clock[2:-1],strict=True)]
        need(min(gaps)>0 and clock[0]<clock[1] and clock[-1]>clock[-2],"Out-of-order clock")
        values[task] = dict(first=clock[1]-clock[0],body=clock[-2]-clock[1],wall=clock[-1]-clock[0],
                            decode=row["predicted_ms"]/1000,gap=max(gaps))
    need(set(values)=={"cache","brief"},"Missing timing workload")
    values["total"] = {k:(max if k=="gap" else sum)(row[k] for row in values.values()) for k in METRICS}
    return values


def paired(data,a,b):
    ref,hint = ([row[k] for row in data] for k in (a,b))
    need(min(ref+hint)>0,"Invalid clock")
    ratios = [x/y for x,y in zip(ref,hint,strict=True)]
    first = [order.index(a)<order.index(b) for order in ORDER]
    def split(side):
        return median(x for x,left in zip(ratios,first,strict=True) if left==side)
    return dict(x4=median(ref),variant=median(hint),ratios=ratios,paired=median(ratios),
                wins=sum(y<x for x,y in zip(ref,hint)),x4_first=split(True),variant_first=split(False),
                overall=sum(ref)/sum(hint))


def verify_times(doc):
    """Group clocks by rotation before computing any sums, medians or order splits."""
    launches = doc["launches"]
    need(len(launches)==18,"Expected six rounds of three launches")
    rounds = []
    for n,order in enumerate(ORDER):
        group = launches[3*n:3*n+3]
        need([e["arm"] for e in group]==list(order) and all(e["pair"]==n+1 for e in group),"Launch order")
        rounds.append({e["arm"]:elapsed(e) for e in group})
    summary = doc["summary"]
    need(set(summary)==set(four.TASKS),"Timing workloads")
    cross = {}
    for task,stats in summary.items():
        need(set(stats)==set(METRICS),"Intervals")
        cross[task] = {}
        for key,results in stats.items():
            data = [{arm:sample[task][key] for arm,sample in group.items()} for group in rounds]
            need(results=={arm:paired(data,"x4",arm) for arm in ARMS[1:]},"Changed "+task+" "+key+" ratios")
            pair = paired(data,*ARMS[1:])
            cross[task][key] = {k.replace("x4","t0_2").replace("variant","t1_6"):v for k,v in pair.items()}
    return cross


def replay(raw,pins):
    keys = [k for k in CASES if name(k,"json") in raw]
    need(keys and set(raw)=={name(k,e) for k in keys for e in ("json","log")},"Missing or unknown report")
    records = {}
    for key in keys:
        tag,phase = CASES[key]
        refs = []
        if phase=="time":
            for mode in ("check","avx2"):
                proof = tag+"-"+mode
                need(proof in records,"Missing "+proof)
                refs.append(raw[name(proof,"json")])
        doc = ahead.validate(raw[name(key,"json")],pins,*refs)
        need(doc["phase"]==phase and doc["config"]["model"]==ahead.MODELS[tag],"Model or phase mismatch")
        need(ahead.console(doc)==raw[name(key,"log")],"Transcript mismatch "+key)
        records[key] = dict(originals={name(key,e):digest(raw[name(key,e)]) for e in ("json","log")},
                            summary=doc["summary"])
        if phase=="time":
            records[key]["head_to_head"] = verify_times(doc)
        else:
            verify_scores(key,doc)
    return records


def report(records):
    lines = ["# Q4_K prefetch on two mapped Qwen models","",
             "[Method](README.md) · [All pairs](captures.json) · [Native checks](native.log) · [Build](build.json)","",
             "The baseline and both hints matched their [previous full-vocabulary results](../../summary.md) "
             "on each CPU path, including the warm-up. Counts cover one setting. "
             "The marker columns count launches using four rows, T0 at two blocks or T1 at six blocks.","",
             "| Model | Check | Log | Prompt IDs | Output IDs | FP32 scores | Four rows | T0 at 2 | T1 at 6 |",
             "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for key,row in records.items():
        tag,phase = CASES[key]
        if phase=="time":
            continue
        s = row["summary"]
        label = "AVX-512" if phase=="check" else "AVX2"
        lines.append(f"| {ahead.MODELS[tag]} | [{label}](raw/{name(key,'json')}.gz) | "
                     f"[Log](raw/{name(key,'log')}.gz) | {s['prompts']:,} | {s['outputs']:,} | {s['fp32']:,} | "
                     f"{sum(s['x4_markers'].values())}/3 | {s['markers']['t0_2']}/3 | {s['markers']['t1_6']}/3 |")
    for key,row in records.items():
        tag,phase = CASES[key]
        if phase!="time":
            continue
        stats = row["summary"]
        totals = stats["total"]
        lines += ["",f"## {ahead.MODELS[tag]} on three workers","",
                  f"[Raw timings](raw/{name(key,'json')}.gz) · [Log](raw/{name(key,'log')}.gz)","",
                  "Generation rates divide 110 by the median sum of the two first-to-last token intervals. "
                  "Complete request times include both first-token waits and the end of each stream. "
                  "Each setting used six fresh servers, with startup and warm-up excluded.","",
                  "| Setting | Generation, tokens/s | First waits, ms | Complete requests, ms | Longest gap, ms |",
                  "| --- | ---: | ---: | ---: | ---: |"]
        for arm in ARMS:
            variant,field = ("t0_2","x4") if arm=="x4" else (arm,"variant")
            body,first,wall,gap = (totals[k][variant][field] for k in ("body","first","wall","gap"))
            lines.append(f"| {arm} | {110/body:.2f} | {1000*first:,.2f} | {1000*wall:,.2f} | {1000*gap:,.2f} |")
        lines += ["","Each comparison divides A time by B time. A paired ratio above one favors B. "
                  "Duration columns show separate medians. The paired column gives the median of six ratios. "
                  "Order columns split those ratios by launch order. Overall divides the sums. "
                  "A tie counts as zero wins.","",
                  "| Workload | Interval | A | B | A ms | B ms | Paired | B wins | A first | B first | Overall |",
                  "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for task in ("total","cache","brief"):
            for metric,label in METRICS.items():
                cells = [("x4",arm,stats[task][metric][arm],"x4","variant") for arm in ARMS[1:]]
                if task=="total":
                    cells.append(("t0_2","t1_6",row["head_to_head"][task][metric],"t0_2","t1_6"))
                for a,b,t,x,y in cells:
                    lines.append(f"| {four.TASKS[task]} | {label} | {a} | {b} | {t[x]*1000:,.2f} | {t[y]*1000:,.2f} | "
                                 f"{t['paired']:.4f}× | {t['wins']}/6 | {t[x+'_first']:.4f}× | "
                                 f"{t[y+'_first']:.4f}× | {t['overall']:.4f}× |")
    return ("\n".join(lines)+"\n").encode()


archive.name,archive.manifest,archive.replay,archive.report = name,manifest,replay,report


def main(argv=None,folder=HERE):
    four.main(argv,folder)


if __name__=="__main__":
    main()
