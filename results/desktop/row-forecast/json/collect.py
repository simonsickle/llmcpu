"""Replay the JSON row experiment, including score agreement and both launch orders."""
import gzip
from io import BytesIO
import json
from itertools import permutations
from pathlib import Path
import re
from statistics import median
import subprocess as sp
import sys
import tarfile
from types import ModuleType
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
if not (HERE/"records.py").is_file():
    sys.path[:0] = [str(HERE.parent/k) for k in ("proof","json")]
import build
import records as r
import native
from build import digest

BASE = "1e4f4b0b2d56db651453a28d8126416de8f02ec4f53ad16c7b63d16cc8ab74a8"
PARENT = "07f3e28858280dd1a6569904a405e8ef182f5c2cf46cf341feaec8745906c2eb"
CHANGED = {build.HEADER,build.SUFFIX,"tests/proposals.inc"}
HELPER = Path("results/desktop/batching/prefix-blocks/dense/partial/collect.py")
ROOT = next(p for p in HERE.parents if (p/HELPER).is_file())
MODELS = {"q2":"qwen2.5-1.5b","q3":"qwen3-4b"}
CASES = {tag+"-"+phase:(tag,phase) for phase in ("check","avx2","time") for tag in MODELS}
ARMS = {"direct":"Direct","old":"Original splice","auto":"JSON splice"}
LABELS = {"plain":"City","csv":"CSV","code":"Print statements","negative":"Arithmetic"}
VOCAB = 151936


def need(ok,why):
    if not ok:
        raise ValueError(why)


# Retain the repository's append-only raw capture protocol and --history
# replay, including the independent reconstruction from patch.py.
archive = ModuleType("row_archive")
archive.__file__ = str(ROOT/HELPER)
with patch.dict(sys.modules,{"partial":r}):
    helper = (ROOT/HELPER).read_bytes()
    need(digest(helper)=="6f3b3fb15239b1e72d380ee24b48049ed9c7d110421c4441fe8b044279a3ee5d",
         "Archive helper changed")
    exec(compile(helper,archive.__file__,"exec"),archive.__dict__)

archive.HERE = HERE if (HERE/"patch.py").is_file() else HERE.parent/"json"
archive.INPUTS = dict(pins="launch.sha256",parent="parent.sha256",code="source.sha256",
                      before="before.sha256",after="after.sha256",patch="release.patch.gz",
                      link="base.txt",native="native.log",build="build.json")
archive.TOOLS = ("README.md","collect.py","test_collect.py","records.py","test_records.py",
                 "build.py","patch.py","native.py")
archive.CASES = CASES


def check_build(raw,files,source,delta):
    info = json.loads(raw)
    need(set(info)==set("options tools source patch server units headers database".split())
         and raw==build.encode(info) and info["options"]==build.OPTIONS
         and info["server"]==files[r.BINARY] and info["source"]==source and info["patch"]==delta,
         "Different build or server")
    need(set(info["tools"])=={"cc","c++","cmake","ninja"} and all(info["tools"].values()),"Build tools")
    need(info["headers"]=={k:files[k] for k in build.INPUTS} and set(info["units"])=={build.SUFFIX,build.VERIFY},
         "Missing forecast dependencies")
    hashes = [info["database"]]
    for key,unit in info["units"].items():
        flags = unit["command"].split()
        need(all(s in flags for s in ("-O3","-DNDEBUG","-c","-o","-DGGML_USE_CPU"))
             and flags[flags.index("-o")+1].endswith("/"+Path(key).name+".o")
             and flags[flags.index("-c")+1]=="$ROOT/"+key
             and not any(k.startswith(("-mavx512","-march=native","-DLLMCPU_TEST_AVX2_ONLY",
                                       "-DLLMCPU_REFERENCE_ONLY")) for k in flags),
             "Unexpected compiler options")
        if key==build.SUFFIX:
            need(unit["source"]==files[key],"Different compiled planner")
        hashes.extend([unit["source"],unit["object"]])
    need(all(re.fullmatch("[a-f0-9]{64}",h) for h in hashes),"Build hashes")


def manifest(meta,_link,source=None,history=False):
    need(meta["base.txt"]==(BASE+"\n").encode() and digest(meta["parent.sha256"])==PARENT,"Different parent")
    pins = meta["launch.sha256"]
    r.identity(pins)
    files = r.table(pins)
    parent,code,before,after = (r.table(meta[k+".sha256"]) for k in ("parent","source","before","after"))
    need(len(parent)==358 and set(before)==set(after)==CHANGED and parent|after==code
         and all(parent[k]==before[k]!=after[k] for k in CHANGED),"Expected the planner, row header and proposal tests")
    need(files==code|{r.DRIVER:digest(Path(r.__file__).read_bytes()),r.BINARY:files[r.BINARY]},
         "Different source or proof driver")
    delta = gzip.decompress(meta["release.patch.gz"])
    headers = [s for s in delta.decode().splitlines() if s.startswith("diff --git ")]
    need(headers==[f"diff --git a/{k} b/{k}" for k in sorted(CHANGED)],"Unexpected patch targets")
    need(meta["native.log"]==native.expected(),"Native evidence changed")
    h = digest(meta["source.sha256"])
    check_build(meta["build.json"],files,h,digest(delta))
    if source:
        r.snapshot(source.resolve(),pins)
        need(build.receipt(source,h,digest(delta))==meta["build.json"],"Changed build")
    if history:
        data = sp.check_output(["git","archive",BASE,"src","scripts","tests","examples","Makefile","llmcpu.ps1"],
                               cwd=ROOT)
        with tarfile.open(fileobj=BytesIO(data)) as tree:
            original = {p.name:digest(tree.extractfile(p).read()) for p in tree if p.isfile()}
        need(parent==original,"Different historical source")
        archive.replay_patch(BASE,before,after,delta)
    return dict(base=BASE,parent=PARENT,source=h,driver=files[r.DRIVER],server=files[r.BINARY],
                launch=digest(pins),patch=digest(delta),build=digest(meta["build.json"]),
                native=digest(meta["native.log"]))


def consume(events,n):
    """Recover committed rows, excluding graph suffixes after a disagreement."""
    graphs = []
    markers = probes = forecasts = count = 0
    for event in events:
        if event.startswith("llmcpu slots view "):
            graphs.append((int(event.split()[8]),[],[]))
        elif event.startswith("llmcpu slots scores "):
            fields = event.split()
            need(graphs and fields[-2]=="151936" and re.fullmatch("[0-9a-f]{64}",fields[-1]),"Vocabulary trace")
            graphs[-1][1].append(fields[-1])
        elif event.startswith("llmcpu delivered "):
            need(graphs,"ID before graph")
            graphs[-1][2].append(int(event.split()[2]))
            count += 1
            if count==n:
                break
        markers += event=="llmcpu JSON rows"
        probes += event.startswith("llmcpu row probe ")
        forecasts += event.startswith("llmcpu row forecast ")
    committed,ids,widths = [],[],[]
    accepted = 0
    for width,scores,tokens in graphs:
        need(len(scores)==width>=len(tokens) and bool(tokens)==bool(width),"Incomplete target graph")
        committed.extend(scores[:len(tokens)])
        ids.extend(tokens)
        if width>1:
            widths.append(width)
            accepted += len(tokens)-1
    need(len(committed)==len(ids)==n>0,"Incomplete output")
    stats = dict(markers=markers,probes=probes,forecasts=forecasts,widths=widths,accepted=accepted,
                 offered=sum(k-1 for k in widths))
    return ids,committed,stats


def diagnostics(doc):
    group, = doc["rounds"]
    summary = doc["summary"]
    need(group["order"]==list(ARMS) and set(summary)==set(LABELS),"Diagnostic cases")
    reference = {}
    for arm in ARMS:
        run = group["runs"][arm]
        events = iter(run["events"])
        need([x["case"] for x in run["rows"]]==[*LABELS,"plain"],"Warm-up or reset")
        for row in run["rows"]:
            case,t = row["case"],row["timings"]
            s = summary[case]
            n = t["predicted_n"]
            ids,scores,stats = consume(events,n)
            identity = dict(prompt=row["prompt"],output=ids,text=row["text"],stop=row["finish"])
            output,direct = reference.setdefault(case,(identity,scores))
            target = r.TASKS[case][2]
            answer = row["text"]
            correct = answer in (target,target+"\n") if case in ("csv","code") else answer.strip()==target
            need(s["strict"] is (row["finish"]=="stop" and correct),"Incorrect strict grade")
            need(identity==output and s["answer"]==n and s["prompt"]==len(row["prompt"]) and
                 s["fp32_per_arm"]==n*VOCAB and s["trajectory"]==digest(r.encode([output,direct])),
                 "Changed answer or score reference")
            stats["matches"] = sum(x==y for x,y in zip(scores,direct,strict=True))
            need(s["arms"][arm]==stats and stats["markers"]==int(arm=="auto" and case in ("csv","code"))
                 and stats["accepted"]==t.get("draft_n_accepted",0) and stats["offered"]==t.get("draft_n",0),
                 "Incorrect marker, score or proposal counts")
        need(next(events,None) is None,"Trailing verification records")


def intervals(doc):
    rounds = doc["rounds"]
    need(len(rounds)==6 and set(doc["summary"])=={"csv","code"},"Incomplete rotation")
    for case,stats in doc["summary"].items():
        times = {a:[] for a in ARMS}
        for i,(order,group) in enumerate(zip(permutations(ARMS),rounds,strict=True)):
            need(list(order)==group["order"] and group["cases"]==(["code","csv"] if i%2 else ["csv","code"]),
                 "Launch or request order")
            for arm in order:
                row, = [x for x in group["runs"][arm]["rows"] if x["case"]==case]
                times[arm].append((row["wall_s"],row["visible_s"],row["chunk_gap_max_ms"] or 0))
        for arm,rows in times.items():
            wall,visible,gaps = zip(*rows,strict=True)
            expected = dict(samples=list(wall),median_s=median(wall),visible_s=median(visible),gap_ms=median(gaps))
            need(expected==stats["arms"][arm],"Different timing samples")
        for ref in ("direct","old"):
            a,b = (stats["arms"][arm]["samples"] for arm in (ref,"auto"))
            ratios = [x/y for x,y in zip(a,b,strict=True)]
            first = [seq.index(ref)<seq.index("auto") for seq in permutations(ARMS)]
            split = lambda left: median(x for x,early in zip(ratios,first,strict=True) if early==left)
            expected = dict(ratios=ratios,paired=median(ratios),combined=sum(a)/sum(b),wins=sum(v>1 for v in ratios),
                            a_first=split(True),b_first=split(False))
            need(expected==stats["pairs"][ref+"/auto"],"Different paired statistics")


def name(key,ext):
    return f"json196-{key}.{ext}"


def replay(raw,pins):
    keys = [k for k in CASES if name(k,"json") in raw]
    need(keys and set(raw)=={name(k,e) for k in keys for e in ("json","log")},"Missing or unknown raw file")
    records = {}
    for key in keys:
        tag,phase = CASES[key]
        refs = []
        if phase=="time":
            for earlier in ("check","avx2"):
                prior = tag+"-"+earlier
                need(prior in records,"Missing "+prior)
                refs.append(raw[name(prior,"json")])
        doc = r.validate(raw[name(key,"json")],pins,*refs)
        need(doc["phase"]==phase and doc["config"]["key"]==tag and doc["config"]["model"]==MODELS[tag]
             and r.console(doc)==raw[name(key,"log")],"Changed model, phase or transcript")
        if phase=="time":
            intervals(doc)
        else:
            diagnostics(doc)
        records[key] = dict(originals={name(key,e):digest(raw[name(key,e)]) for e in ("json","log")},
                            summary=doc["summary"])
    return records


def report(records):
    lines = ["# Verified proposals from JSON rows","",
             "[Method](README.md) · [Native checks](native.log) · [Build](build.json) · [Statistics](captures.json)","",
             "Within each check, both splice settings emitted the same token IDs, text and finish reasons as direct "
             "decoding. Strict checks grade the answer separately. The repeated city question counts once here.","",
             "Each position has 151,936 FP32 vocabulary scores. A position matches when the entire vector has "
             "the same digest as direct decoding. Counts cover committed positions. Other rows in a rejected "
             "proposal remain in the diagnostic trace.","",
             "| Model | Check | Log | Task | Output IDs | FP32 values per setting | Original matches | JSON matches | Strict |",
             "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |"]
    proposals = []
    for k,bundle in records.items():
        tag,phase = CASES[k]
        if phase=="time":
            continue
        cpu = "AVX-512" if phase=="check" else "AVX2"
        model = MODELS[tag]
        for case,title in LABELS.items():
            s = bundle["summary"][case]
            arms,n = s["arms"],s["answer"]
            lines.append(f"| {model} | [{cpu}](raw/{name(k,'json')}.gz) | [Log](raw/{name(k,'log')}.gz) | {title} | "
                         f"{n} | {s['fp32_per_arm']:,} | {arms['old']['matches']}/{n} | {arms['auto']['matches']}/{n} | "
                         f"{'Pass' if s['strict'] else 'Fail'} |")
            if case in ("csv","code"):
                a,b = arms["old"],arms["auto"]
                proposals.append(f"| {model} | {cpu} | {title} | {a['accepted']}/{a['offered']} | "
                                 f"{b['accepted']}/{b['offered']} | {b['probes']} | {b['forecasts']} | "
                                 f"{max(b['widths'],default=1)} |")
    lines += ["","## Proposal use","",
              "Counts show accepted versus offered tokens across all proposal sources. The last three columns "
              "count row probes, forecasts and maximum verification batch size for JSON splice. "
              "Each verification batch includes an extra target position.","",
              "| Model | Check | Task | Original splice | JSON splice | Probes | Forecasts | Largest batch |",
              "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |", *proposals]
    for tag,model in MODELS.items():
        k = tag+"-time"
        if k not in records:
            continue
        lines += ["",f"## {model} on a running server","",
                  f"[Requests](raw/{name(k,'json')}.gz) · [Log](raw/{name(k,'log')}.gz)","",
                  "Medians across six trials include prompt processing. The answer clock stops at the first visible "
                  "text. The last column shows the median of each request’s longest gap between output chunks.","",
                  "| Task | Setting | First text, s | Complete request, s | Longest gap, ms |",
                  "| --- | --- | ---: | ---: | ---: |"]
        pairs = []
        for task in ("csv","code"):
            s = records[k]["summary"][task]
            for arm,label in ARMS.items():
                t = s["arms"][arm]
                lines.append(f"| {LABELS[task]} | {label} | {t['visible_s']:.3f} | {t['median_s']:.3f} | {t['gap_ms']:.1f} |")
            for arm in ("direct","old"):
                q = s["pairs"][arm+"/auto"]
                pairs.append(f"| {LABELS[task]} | {ARMS[arm]} | {q['paired']:.3f}× | {q['wins']}/6 | "
                             f"{q['a_first']:.3f}× | {q['b_first']:.3f}× | {q['combined']:.3f}× |")
        lines += ["","Ratios divide the baseline request time by JSON splice time. Values above one favor JSON splice. "
                  "Order columns split the paired medians by launch order. Overall divides the sums of all six requests.","",
                  "| Task | Baseline | Paired ratio | JSON wins | Baseline first | JSON first | Overall |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: |",*pairs]
    return ("\n".join(lines)+"\n").encode()


archive.manifest,archive.name,archive.replay,archive.report = manifest,name,replay,report

if __name__=="__main__":
    archive.main(folder=HERE)
