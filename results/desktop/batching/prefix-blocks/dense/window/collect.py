"""Verify interleaved Qwen prefix windows, per-answer scores and command clocks."""
import gzip
from functools import cache
from io import BytesIO
from itertools import pairwise
from pathlib import Path
import re
from statistics import median
import subprocess as sp
import sys
import tarfile
from types import ModuleType
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
if not (HERE/"window.py").is_file():
    sys.path.insert(0,str(HERE.parent/"proof"))
import window
from window import BINARY, MODELS, digest, ledger, need, table

WRITER = Path("results/desktop/batching/prefix-blocks/dense/partial/collect.py")
ROOT = next(p for p in HERE.parents if (p/WRITER).is_file())
PRIOR = Path("results/desktop/batching/eight/gaps/command/launch.sha256")
BASE = "9ca2167477b4e61f3b56848cdd25ba94f9fdced66a6d502ceb3aea528db32086"
PARENT = "4a2e1e70bf56f1a10b96e9d45bf44c8ca3300c78947933b46ac2f6e765212037"
FILES = ("scripts/batch_prompts.py","tests/test_prefix_blocks.py")
SIZES = {"eight":8,"tail":4}
ARMS = {"plain":"A","window":"B"}
CASES = {f"{model}-{phase}":(model,phase) for model in ("q2","q3") for phase in ("check","avx2","time")}

# Reuse the append-only collector, including exact decompression checks,
# replay of both possible patch sources and fresh archive readback.
archive = ModuleType("window_archive")
archive.__file__ = str(ROOT/WRITER)
with patch.dict(sys.modules,{"partial":window}):
    src = Path(archive.__file__).read_bytes()
    need(digest(src)=="6f3b3fb15239b1e72d380ee24b48049ed9c7d110421c4441fe8b044279a3ee5d","Archive helper changed")
    exec(compile(src,archive.__file__,"exec"),archive.__dict__)
archive.HERE = HERE if (HERE/"patch.py").is_file() else HERE.parent/"client"
archive.CASES = CASES
archive.TOOLS = ("README.md","window.py","test_window.py","collect.py","test_collect.py","patch.py")
archive.INPUTS = dict(pins="launch.sha256",parent="parent.sha256",code="source.sha256",
                      before="before.sha256",after="after.sha256",patch="release.patch.gz",link="base.txt")


def history_check(commit,prior,parent,before,after,delta):
    need(sp.check_output(["git","show",commit+":"+str(PRIOR)],cwd=ROOT)==prior,"Earlier build record changed")
    keys = ("Makefile","llmcpu.ps1","src","scripts","tests","examples")
    raw = sp.check_output(["git","archive","--format=tar",commit,"--",*keys],cwd=ROOT)
    with tarfile.open(fileobj=BytesIO(raw)) as tree:
        files = {p.name:digest(tree.extractfile(p).read()) for p in tree if p.isfile()}
    need(parent==files,"Base revision differs from source manifest")
    archive.replay_patch(commit,before,after,delta)


def manifest(meta,_link,source=None,history=False):
    need(re.fullmatch(b"[0-9a-f]{64}\n",meta["base.txt"]),"Expected a SHA-256 Git revision")
    commit = meta["base.txt"].decode().strip()
    prior = (ROOT/PRIOR).read_bytes()
    original = table(prior)
    pins = meta["launch.sha256"]
    window.identity(pins)
    launch = table(pins)
    parent = table(meta["parent.sha256"])
    code = table(meta["source.sha256"])
    need(launch==code|{BINARY:original[BINARY],window.DRIVER:digest(Path(window.__file__).read_bytes())},
         "Unexpected executable, driver or application file")
    need(commit==BASE and original[BINARY]=="2eb2389487d6bcf271386e5f1351bfc3e18d7c08f8a1d557354530f76bead062" and
         len(parent)==357 and digest(meta["parent.sha256"])==PARENT and
         meta["parent.sha256"]==(ROOT/PRIOR.with_name("source.sha256")).read_bytes() and
         set(original)==parent.keys()|{BINARY,"driver/gaps.py"} and parent.items()<=original.items(),
         "Expected the exact 357-file source of the eight-slot build")
    before,after = ({k:files[k] for k in FILES} for files in (parent,code))
    need(all(before[k]!=after[k] for k in FILES) and ledger(before)==meta["before.sha256"] and
         ledger(after)==meta["after.sha256"] and code==parent|after,"Expected exactly two edited files")
    delta = gzip.decompress(meta["release.patch.gz"])
    headers = [s for s in delta.decode().splitlines() if s.startswith("diff --git ")]
    need(headers==[f"diff --git a/{k} b/{k}" for k in FILES],"Unexpected patch targets")
    if source:
        window.snapshot(source.resolve(),pins)
    if history:
        history_check(commit,prior,parent,before,after,delta)
    return dict(base=commit,previous=digest(prior),server=launch[BINARY],source=digest(meta["source.sha256"]),
                manifest=digest(pins),patch=digest(delta))


def name(key,ext):
    return f"group156-{key}.{ext}"


def credit(left,right):
    # Count the identical leading IDs after excluding each last prompt token.
    # No generated token enters the next question's prefix.
    common = 0
    for x,y in zip(left[:-1],right[:-1]):
        if x!=y:
            break
        common += 1
    return common//256*256


def ceiling(prompts,fixed):
    # Solve a maximum-weight path over remaining rows. The driver
    # independently enumerates permutations for these small queues.
    n = len(prompts)
    edge = [[credit(a,b) for b in prompts] for a in prompts]

    @cache
    def best(current,remaining):
        if not remaining:
            return edge[current][-1] if fixed else 0
        return max(edge[current][i]+best(i,remaining-{i}) for i in remaining)

    return best(0,frozenset(range(1,n-int(fixed))))


def verify_checks(doc):
    """Calculate credits from the preceding prompt and compare each score row by input index."""
    limits = {}
    for case,n in SIZES.items():
        launches = [r for r in doc["launches"] if r["case"]==case]
        need([r["arm"] for r in launches]==list(ARMS),"Diagnostic settings")
        summary = doc["summary"][case]
        baseline = None
        for run in launches:
            policy = run["arm"]
            rows = run["rows"]
            position = [r["index"] for r in rows]
            need(sorted(position)==list(range(n)) and position[0]==0 and
                 (policy=="window" or position==sorted(position)) and
                 (case!="eight" or position[-1]==n-1),"Unexpected execution order")
            ordered = sorted(rows,key=lambda r:r["index"])
            prompts = [r["ids"] for r in ordered]
            answers = [r["answer"] for r in ordered]
            hits = [0] + [credit(x["ids"],y["ids"]) for x,y in pairwise(rows)]
            need(hits==[r["cached"] for r in rows] and hits==summary[policy]["cached"] and
                 position==summary[policy]["order"] and sum(hits)==summary[policy]["total"],
                 "Cache hit or order changed")
            scores = []
            for prompt,answer,row in zip(prompts,answers,ordered,strict=True):
                need(len(prompt)==answer["prompt_tokens"],"Prompt length")
                lines = [s for s in row["trace"] if s.startswith(("llmcpu slots scores ","llmcpu delivered "))]
                need(len(lines)==2*answer["generated_tokens"]>0,"Wrong number of sampled tokens or scores")
                for i in range(answer["generated_tokens"]):
                    head = f"llmcpu slots scores 0 {len(prompt)-1+i} {int(i==0)} 151936 "
                    need(lines[2*i].startswith(head) and lines[2*i+1].startswith("llmcpu delivered "),
                         "Wrong score position or token trace")
                scores.append(lines)
            comparison = (prompts,answers,scores,run["stdout"])
            if baseline is None:
                baseline = comparison
                limits[case] = ceiling(prompts,case=="eight")
            else:
                need(comparison==baseline,"A prompt, answer, score or delivered ID changed")
                need(sum(hits)==limits[case],"Missed the independently computed reuse maximum")
            generated = sum(r["generated_tokens"] for r in answers)
            need(sum(map(len,prompts))==summary["prompt"] and answers==summary["answers"] and
                 generated==summary["generated"] and summary["fp32"]==151936*generated and
                 summary["eos"]==sum(r["stop"]=="eos" for r in answers) and sum(hits)<=limits[case],
                 "Wrong summary counts")
    return limits


def verify_times(doc):
    """Compare raw line arrival and exit times pair by pair in both orders."""
    intervals = []
    previous = 0
    rows = doc["launches"]
    order = [(i,arm) for i,arms in enumerate(("AB","BA","BA","AB"),1) for arm in arms]
    need(len(rows)==len(order),"Unexpected number of commands")
    for row,(pair,arm) in zip(rows,order,strict=True):
        need(row["case"]=="eight" and row["pair"]==pair and ARMS.get(row["arm"])==arm,"Wrong timing order")
        times = row["clock_ns"]
        need(len(times)==10 and all(type(x) is int for x in times) and
             previous<times[0]<times[1] and times==sorted(times),"Invalid clocks")
        previous = times[-1]
        intervals.append(dict(pair=pair,arm=arm,lines_ns=[x-times[0] for x in times[1:-1]],
                              exit_ns=times[-1]-times[0]))
    for k,index in (("first",0),("second",1),("last",7),("whole",None)):
        def duration(r):
            return r["exit_ns"] if index is None else r["lines_ns"][index]
        a,b = ([duration(r) for r in intervals if r["arm"]==arm] for arm in "AB")
        ratios = [x/y for x,y in zip(a,b,strict=True)]
        expected = dict(plain=median(a)/1e6,window=median(b)/1e6,ratios=ratios,wins=sum(x>1 for x in ratios),
                        paired=median(ratios),combined=sum(a)/sum(b),plain_first=median((ratios[0],ratios[3])),
                        window_first=median(ratios[1:3]))
        need(expected==doc["summary"][k+"_ms"],"Paired statistics differ from clocks")
    return intervals


def replay(raw,pins):
    keys = [k for k in CASES if name(k,"json") in raw]
    need(keys and set(raw)=={name(k,e) for k in keys for e in ("json","log")},"Missing or extra capture")
    records = {}
    for key in keys:
        model,phase = CASES[key]
        refs = []
        if phase=="time":
            for mode in ("check","avx2"):
                dep = model+"-"+mode
                need(dep in records,"Missing "+dep)
                refs.append(raw[name(dep,"json")])
        doc = window.validate(raw[name(key,"json")],pins,*refs)
        cfg = doc["config"]
        need(doc["phase"]==phase and cfg["key"]==model and cfg["model"]==MODELS[model],"Wrong model or phase")
        need(window.console(doc)==raw[name(key,"log")],"Console differs for "+key)
        cases = ("eight",) if phase=="time" else SIZES
        cmd = {case:{arm:window.command(cfg,case,arm) for arm in ARMS} for case in cases}
        records[key] = dict(originals={name(key,e):digest(raw[name(key,e)]) for e in ("json","log")},
                            commands=cmd,summary=doc["summary"])
        if phase=="time":
            records[key]["intervals"] = verify_times(doc)
        else:
            records[key]["maximum"] = verify_checks(doc)
    return records


def report(records):
    lines = ["# Grouping interleaved document questions on dense Qwen models","",
             "[Method](README.md) · [Commands, orders and answers](captures.json) · "
             "[Client patch](release.patch.gz) · [Launch manifest](launch.sha256)","",
             "A uses the preceding prompt in input order. B groups requests within a window of eight. "
             "Both return the same answers in input order. A and B credits count prompt IDs reused. "
             "The maximum is calculated independently with the first and last requests fixed for eight rows, "
             "or just the first fixed for the four-row final window. Scores count one setting within each CPU path.","",
             "| Model | Path | Log | Context | Rows | Prompt IDs | A credit | B credit | Maximum | Output IDs | EOS | FP32 scores |",
             "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for key,record in records.items():
        model,phase = CASES[key]
        if phase=="time":
            continue
        path = "AVX-512" if phase=="check" else "AVX2"
        for case,n in SIZES.items():
            s = record["summary"][case]
            need(s["fp32"]==151936*s["generated"]>0,"Score count")
            ctx = 2048 if case=="eight" else 4096
            lines.append(f"| {MODELS[model]} | [{path}](raw/{name(key,'json')}.gz) | "
                         f"[Log](raw/{name(key,'log')}.gz) | {ctx:,} | {n} | {s['prompt']:,} | "
                         f"{s['plain']['total']:,} | {s['window']['total']:,} | {record['maximum'][case]:,} | "
                         f"{s['generated']:,} | {s['eos']}/{n} | {s['fp32']:,} |")
    lines += ["","The check compares output IDs, scores, answer text and stop reasons. "
              "Answer quality has no independent grade. EOS counts natural stops."]
    for key,record in records.items():
        model,phase = CASES[key]
        if phase!="time":
            continue
        lines += ["",f"## {MODELS[model]} with eight questions","",
                  f"[Timing report](raw/{name(key,'json')}.gz) · [Log](raw/{name(key,'log')}.gz)","",
                  "Times are medians from launch. A paired A/B ratio above one favors grouping. "
                  "The last three columns split pairs by launch order and compare total times.","",
                  "| Until | A seconds | B seconds | Paired A/B | B wins | A first | B first | Overall |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for field,title in (("first","First answer"),("second","Second answer"),("last","Last answer"),("whole","Exit")):
            m = record["summary"][field+"_ms"]
            lines.append(f"| {title} | {m['plain']/1000:.3f} | {m['window']/1000:.3f} | {m['paired']:.3f}× | "
                         f"{m['wins']}/4 | {m['plain_first']:.3f}× | {m['window_first']:.3f}× | {m['combined']:.3f}× |")
        r = record["summary"]["whole_ms"]["ratios"]
        lines += ["", "Process exit ratios in pair order were "+", ".join(f"{x:.3f}×" for x in r)+"."]
    return ("\n".join(lines)+"\n").encode()


archive.name,archive.manifest,archive.replay,archive.report = name,manifest,replay,report


def main(argv=None,folder=HERE):
    args = sys.argv[1:] if argv is None else argv
    archive.main(["--link" if arg=="--base" else arg for arg in args],folder)


if __name__=="__main__":
    main()
