"""Audit short chat controls, coverage, resident memory and launch-to-output clocks."""
import gzip
from io import BytesIO
from pathlib import Path
import re
from statistics import median
import subprocess as sp
import sys
import tarfile
from types import ModuleType
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
if not (HERE/"quick.py").is_file():
    sys.path.insert(0,str(HERE.parent/"proof"))
import quick as q

BASE = "9b18705f1ee30e58eb5ed3297ee04dee08216dec1db7558d8bd11d9fae2e4f30"
PARENT = "179dae17fecbacdb18eea4996d6048b7e3daa0079754017bbf9ff561c34d7dc1"
WRITER = Path("results/desktop/batching/prefix-blocks/dense/partial/collect.py")
ROOT = next(p for p in HERE.parents if (p/WRITER).is_file())
PRIOR = Path("results/desktop/kv-wide/pages/launch.sha256")
FILES = ("scripts/local.py","tests/test_desktop.py")
# Model, workers and FP16 KV extent in MiB at 4,096 positions.
TAGS = {"small":("qwen3-0.6b",3,448),"four":("qwen3-0.6b",4,448),
        "q2":("qwen2.5-1.5b",3,112),"q3":("qwen3-4b",3,576)}
PROMPTS = {"short4096":"City, 4,096","short8192":"City, 8,192","cache":"CPU cache, 4,096"}
ARMS = ("plain","pages")
CASES = {f"{tag}-{phase}":(tag,phase) for tag in TAGS for phase in ("check","avx2","time")}

# Share the append-only writer and its independent regeneration of the launcher patch.
archive = ModuleType("quick_archive")
archive.__file__ = str(ROOT/WRITER)
with patch.dict(sys.modules,{"partial":q}):
    body = (ROOT/WRITER).read_bytes()
    q.need(q.digest(body)=="6f3b3fb15239b1e72d380ee24b48049ed9c7d110421c4441fe8b044279a3ee5d","Archive helper changed")
    exec(compile(body,archive.__file__,"exec"),archive.__dict__)
archive.HERE = HERE if (HERE/"patch.py").is_file() else HERE.parent/"cli"
archive.CASES = CASES
archive.TOOLS = ("README.md","quick.py","test_quick.py","collect.py","test_collect.py","patch.py")
archive.INPUTS = dict(pins="launch.sha256",parent="parent.sha256",code="source.sha256",
                      before="before.sha256",after="after.sha256",patch="release.patch.gz",link="base.txt")
need,digest,table,ledger = q.need,q.digest,q.table,q.ledger


def manifest(meta,_link,source=None,history=False):
    need(meta["base.txt"]==(BASE+"\n").encode() and digest(meta["parent.sha256"])==PARENT,
         "Different parent revision")
    prior = (ROOT/PRIOR).read_bytes()
    need(digest(prior)=="a380e3582d0cc24a4f0b0bc04b9c469b7886ca71ba4742ff3ad0168d0fb3a41c","Different server receipt")
    old = table(prior)
    previous = {k:v for k,v in old.items() if not k.startswith(("build/","driver/"))}
    parent,code = (table(meta[k+".sha256"]) for k in ("parent","source"))
    need(len(parent)==358 and parent.keys()==previous.keys() and
         {k for k in parent if previous[k]!=parent[k]}==set(FILES),"Different native tree")
    pins = meta["launch.sha256"]
    q.identity(pins)
    need(table(pins)==code|{q.BINARY:old[q.BINARY],q.DRIVER:digest(Path(q.__file__).read_bytes())},
         "Unexpected server, driver or source")
    before,after = ({k:data[k] for k in FILES} for data in (parent,code))
    need(code==parent|after and all(before[k]!=after[k] for k in FILES) and
         ledger(before)==meta["before.sha256"] and ledger(after)==meta["after.sha256"],"Wrong launcher edits")
    delta = gzip.decompress(meta["release.patch.gz"])
    headers = [s for s in delta.decode().splitlines() if s.startswith("diff --git ")]
    need(headers==[f"diff --git a/{k} b/{k}" for k in FILES],"Unexpected patch targets")
    if source:
        q.snapshot(source.resolve(),pins)
    if history:
        need(sp.check_output(["git","show",BASE+":"+str(PRIOR)],cwd=ROOT)==prior,"Historical server")
        data = sp.check_output(["git","archive",BASE,"src","scripts","tests","examples","Makefile","llmcpu.ps1"],
                               cwd=ROOT)
        with tarfile.open(fileobj=BytesIO(data)) as tree:
            files = {p.name:digest(tree.extractfile(p).read()) for p in tree if p.isfile()}
        need(parent==files,"Historical source")
        archive.replay_patch(BASE,before,after,delta)
    return dict(base=BASE,parent=PARENT,previous=digest(prior),server=old[q.BINARY],source=digest(meta["source.sha256"]),
                manifest=digest(pins),patch=digest(delta))


def name(key,ext):
    return f"quick174-{key}.{ext}"


def checks(rows,summary,size):
    """Recount complete traces, including the decision that ends a natural reply."""
    need(len(rows)==6,"Unexpected diagnostic count")
    for case in PROMPTS:
        pair = [r for r in rows if r["case"]==case]
        need(tuple(r["arm"] for r in pair)==ARMS,"Diagnostic order")
        entry = summary[case]
        turn, = entry["turns"]
        count = turn["predicted"]
        need(turn["cached"]==0 and count>0 and entry["fp32"]==turn["fp32"]==count*151936,"Unexpected score count")
        n = size*(2 if case=="short8192" else 1)*1024**2
        need(entry["mapped_bytes"]==n and entry["clears"]>=2,"Cache dimensions")
        marks = [f"llmcpu KV pages mapped {n} bytes"]+[f"llmcpu KV pages cleared {n} bytes"]*entry["clears"]
        traces = []
        for row in pair:
            arm = row["arm"]
            peak, = row["vmhwm_kib"]
            need(type(peak) is int and peak>0 and entry["vmhwm_kib"][arm]==[peak],"Memory sample")
            lines = row["evidence"]
            need([s for s in lines if s.startswith("llmcpu KV pages ")]==(marks if arm=="pages" else []),
                 "Missing or unintended cache dispatch")
            scores = [s for s in lines if s.startswith("llmcpu slots scores ")]
            ids = [s for s in lines if s.startswith("llmcpu delivered ")]
            need(len(scores)==len(ids)==count and all(re.fullmatch(
                r"llmcpu slots scores 0 [0-9]+ [01] 151936 [0-9a-f]{64}",s) for s in scores),"Incomplete scores")
            traces.append((scores,ids))
        need(traces[0]==traces[1],"Score or token mismatch")


def timings(rows,summary):
    """Independently form pairs from the original clocks and child process counters."""
    need(len(rows)==40,"Wrong timed sample size")
    end = 0
    for row in rows:
        start,seen,stop = row["clock_ns"]
        need(end<start<seen<=stop,"Launch clocks")
        end = stop
    for case in PROMPTS:
        count = 4 if case=="cache" else 8
        seq = [r for r in rows if r["case"]==case]
        need(len(seq)==2*count,"Wrong case coverage")
        pairs = []
        for i in range(count):
            a,b = seq[2*i:2*i+2]
            order = ARMS if i%4 in (0,3) else ARMS[::-1]
            need((a["arm"],b["arm"])==order and a["pair"]==b["pair"]==i+1 and
                 a["stdout"]==b["stdout"],"Wrong order, pair number or answer")
            values = {}
            for row in (a,b):
                start,seen,stop = row["clock_ns"]
                u = row["usage"]
                load, = re.findall(r"\(([0-9]+\.[0-9]{2})s loading, (?:repack|mapped)\)",row["stderr"])
                values[row["arm"]] = dict(first_ms=seen-start,whole_ms=stop-start,setup_ms=round(float(load)*1000),
                                          cpu_ms=(u["utime"]+u["stime"])*1000,minflt=u["minflt"])
            pairs.append(values)
        for field in pairs[0]["plain"]:
            a,b = ([r[k][field] for r in pairs] for k in ARMS)
            ratios = [x/y for x,y in zip(a,b,strict=True)]
            scale = 1e6 if field in ("first_ms","whole_ms") else 1
            expected = dict(plain=median(a)/scale,pages=median(b)/scale,ratios=ratios,
                            paired=median(ratios),wins=sum(r>1 for r in ratios),combined=sum(a)/sum(b),
                            plain_first=median(r for i,r in enumerate(ratios) if i%4 in (0,3)),
                            pages_first=median(r for i,r in enumerate(ratios) if i%4 in (1,2)))
            need(expected==summary[case][field],"Different paired results for "+field)


def replay(raw,pins):
    keys = [k for k in CASES if name(k,"json") in raw]
    need(keys and set(raw)=={name(k,e) for k in keys for e in ("json","log")},"Unexpected capture contents")
    records = {}
    for key in keys:
        tag,phase = CASES[key]
        model,threads,size = TAGS[tag]
        deps = []
        if phase=="time":
            for ref in (tag+"-check",tag+"-avx2"):
                need(ref in records,"Missing "+ref)
                deps.append(raw[name(ref,"json")])
        doc = q.validate(raw[name(key,"json")],pins,*deps)
        cfg = doc["config"]
        rows,summary = doc["launches"],doc["summary"]
        need(doc["phase"]==phase and (cfg["key"],cfg["model"],cfg["threads"])==(tag,model,threads)
             and q.console(doc)==raw[name(key,"log")],"Different run or transcript")
        need(set(summary)==set(PROMPTS),"Wrong prompts")
        for row in rows:
            plain = row["arm"]=="plain"
            need(row["env"]==({"LLMCPU_KV_PAGES":"0"} if plain else {}) and
                 ("--tuned-ops" in row["argv"])==(plain or tag in ("q2","q3")),"Wrong command controls")
        if phase=="time":
            timings(rows,summary)
        else:
            checks(rows,summary,size)
        records[key] = dict(originals={name(key,e):digest(raw[name(key,e)]) for e in ("json","log")},
                            summary=summary)
    return records


def report(records):
    lines = ["# Short Qwen questions with automatic KV paging on Linux","",
             "[Method](README.md) · [Recorded statistics](captures.json) · "
             "[Launcher change](release.patch.gz) · [Build manifest](launch.sha256)","",
             "A uses `--tuned-ops` with `LLMCPU_KV_PAGES=0`. "
             "B uses ordinary chat on Qwen3 0.6B and `--tuned-ops` on both larger models. "
             "Each pair uses the same model, worker count, weight layout and operators.","",
             "## Answers and peak memory","",
             "Within each check both settings matched on output text, generated IDs and vocabulary scores. "
             "Token and score counts are for one setting. Peak memory is the server’s Linux resident "
             "high-water mark through the answer, including model pages. These are individual samples.","",
             "| Model | Workers | Path | Log | Question and context | Input IDs | Output IDs | Stop | "
             "FP32 values | KV MiB | A peak MiB | B peak MiB | A − B MiB |",
             "| --- | ---: | --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |"]
    for key,record in records.items():
        tag,phase = CASES[key]
        model,n,_ = TAGS[tag]
        if phase=="time":
            continue
        path = "AVX-512" if phase=="check" else "AVX2"
        for case,title in PROMPTS.items():
            s = record["summary"][case]
            t, = s["turns"]
            a,b = (s["vmhwm_kib"][arm][0]/1024 for arm in ARMS)
            lines.append(f"| {model} | {n} | [{path}](raw/{name(key,'json')}.gz) | [Log](raw/{name(key,'log')}.gz) "
                         f"| {title} | {t['prompt']} | {t['predicted']} | {t['finish']} | {s['fp32']:,} | "
                         f"{s['mapped_bytes']//1048576:,} | {a:,.1f} | {b:,.1f} | {a-b:,.1f} |")
    for key,record in records.items():
        tag,phase = CASES[key]
        if phase!="time":
            continue
        model,n,_ = TAGS[tag]
        lines += ["",f"## {model} on {n} workers","",
                  f"[Raw launches](raw/{name(key,'json')}.gz) · [Transcript](raw/{name(key,'log')}.gz)","",
                  "First byte and exit times start before launching Python. The minor fault count includes the "
                  "launcher and server. A and B show medians. Paired ratios above one favor B. AB and BA split "
                  "the paired medians by launch order. Overall divides summed measurements.","",
                  "| Question and context | Measure | A | B | Paired A/B | B wins | AB | BA | Overall |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for case,title in PROMPTS.items():
            for field,label in (("first_ms","First byte ms"),("whole_ms","Exit ms"),("minflt","Minor faults")):
                m = record["summary"][case][field]
                lines.append(f"| {title} | {label} | {m['plain']:,.2f} | {m['pages']:,.2f} | {m['paired']:.4f}× | "
                             f"{m['wins']}/{len(m['ratios'])} | {m['plain_first']:.4f}× | {m['pages_first']:.4f}× | "
                             f"{m['combined']:.4f}× |")
    return ("\n".join(lines)+"\n").encode()


archive.name,archive.manifest,archive.replay,archive.report = name,manifest,replay,report

if __name__=="__main__":
    archive.main(folder=HERE)
