"""Audit Qwen command startup from the special-token index build."""
import json
from pathlib import Path
from statistics import median
import subprocess as sp
import sys
from types import ModuleType
from unittest.mock import patch

import link

HERE = Path(__file__).resolve().parent
if not (HERE/"start.py").is_file():
    sys.path.insert(0,str(HERE.parent/"proof"))
import start as q

need,digest = q.need,q.digest
MODELS = {"small":"qwen3-0.6b","q2":"qwen2.5-1.5b","q3":"qwen3-4b"}
CASES = {k+"-"+p:(k,p) for k in MODELS for p in ("check","avx2","time")}
ARMS = ("plain","index")
CASE = "short4096"
INDEX = "llmcpu indexed BPE specials"
OPTION = "LLMCPU_SPECIAL_INDEX"

# Retain the append-only writer, digest checks and rejected-run guard.
path = link.ROOT/"results/desktop/batching/prefix-blocks/dense/partial/collect.py"
body = path.read_bytes()
need(digest(body)=="6f3b3fb15239b1e72d380ee24b48049ed9c7d110421c4441fe8b044279a3ee5d","Writer changed")
archive = ModuleType("chat_archive")
archive.__file__ = str(path)
with patch.dict(sys.modules,{"partial":q}):
    exec(compile(body,str(path),"exec"),archive.__dict__)
archive.CASES = CASES
archive.INPUTS = {"pins":"launch.sha256","link":"link.json"}
archive.TOOLS = ("README.md","link.py","collect.py","test_collect.py","start.py","test_start.py")


def manifest(meta,_link,source=None,history=False):
    pins = meta["launch.sha256"]
    q.identity(pins)
    parent = link.PARENT
    code = q.table((parent/"source.sha256").read_bytes())
    server = q.table(pins)[q.BINARY]
    need(len(code)==358 and q.table(pins)==code|{q.BINARY:server,q.DRIVER:digest(Path(q.__file__).read_bytes())},
         "Different source or driver")
    need(meta["link.json"]==link.record(server,source),"Different server or vocabulary object")
    if source:
        q.snapshot(source.resolve(),pins)
    previous = (parent/"captures.json").read_bytes()
    doc = json.loads(previous)
    need(set(doc["captures"])=={"check","time"} and doc["source"]==link.SOURCE and
         doc["build"]==digest((parent/"build.json").read_bytes()),"Missing parent study")
    if history:
        sp.run([sys.executable,"-BS",parent/"collect.py","--complete","--history"],check=True,cwd=link.ROOT)
    return dict(server=server,manifest=digest(pins),source=link.SOURCE,parent=digest(previous),
                link=digest(meta["link.json"]))


def name(key,ext):
    return "start200-"+key+"."+ext


def check_rows(doc):
    rows = doc["launches"]
    for row in rows:
        chosen = row["arm"]=="index"
        lines = row["markers"] if doc["phase"]=="time" else row["evidence"]
        need(row["arm"] in ARMS and row["stdout"]=="Paris\n" and row["case"]==CASE and
             row["controls"].get(OPTION)==(None if chosen else "0") and
             lines.count(INDEX)==int(chosen),"Answer or index control")
    summary = doc["summary"][CASE]
    if doc["phase"]=="time":
        clocks(rows,summary)
        return
    need([r["arm"] for r in rows]==list(ARMS),"Diagnostic order")
    turn, = summary["turns"]
    need(turn["text"]=="Paris" and turn["finish"]=="stop" and turn["predicted"]==2 and
         turn["cached"]==0 and summary["fp32"]==turn["fp32"]==303872,"Work or stop")
    for row in rows:
        lines = row["evidence"]
        ids = [int(s.split()[-1]) for s in lines if s.startswith("llmcpu delivered ")]
        scores = [s.split()[-1] for s in lines if s.startswith("llmcpu slots scores ")]
        need(ids==[59604,151645] and len(scores)==2 and digest(q.encode(scores))==turn["scores_sha256"] and
             digest(q.encode(ids))==turn["ids_sha256"],"Wrong tokens or vocabulary scores")


def clocks(rows,summary):
    need(len(rows)==16,"Wrong number of launches")
    end = 0
    values = {k:[] for k in ARMS}
    for i,row in enumerate(rows):
        n = i//2
        order = ARMS if n%4 in (0,3) else ARMS[::-1]
        start,first,stop = row["clock_ns"]
        need(row["arm"]==order[i%2] and row["pair"]==n+1 and end<start<first<=stop,"Order or clocks")
        values[row["arm"]].append((first-start,stop-start))
        end = stop
    for i,field in enumerate(("first_ms","whole_ms")):
        a,b = ([p[i] for p in values[k]] for k in ARMS)
        r = [x/y for x,y in zip(a,b,strict=True)]
        expected = dict(plain=median(a)/1e6,index=median(b)/1e6,ratios=r,paired=median(r),combined=sum(a)/sum(b),
                        wins=sum(x>1 for x in r),plain_first=median(r[0::4]+r[3::4]),
                        index_first=median(r[1::4]+r[2::4]))
        need(summary[field]==expected,"Changed paired interval "+field)


def replay(raw,pins):
    keys = [k for k in CASES if name(k,"json") in raw]
    need(keys and set(raw)=={name(k,e) for k in keys for e in ("json","log")},"Unexpected raw files")
    captures = {}
    for k in keys:
        tag,phase = CASES[k]
        refs = []
        if phase=="time":
            for mode in ("check","avx2"):
                need(tag+"-"+mode in captures,"Missing "+mode+" proof")
                refs.append(raw[name(tag+"-"+mode,"json")])
        doc = q.validate(raw[name(k,"json")],pins,*refs)
        m = doc["config"]
        need(doc["phase"]==phase and (m["key"],m["model"],m["threads"])==(tag,MODELS[tag],3) and
             set(doc["summary"])=={CASE} and q.console(doc)==raw[name(k,"log")],"Different trial or log")
        check_rows(doc)
        captures[k] = dict(originals={name(k,e):digest(raw[name(k,e)]) for e in ("json","log")},
                           summary=doc["summary"])
    return captures


def report(records):
    lines = ["# Short Qwen chat with a special-token index","",
             "[Method](README.md) · [Statistics](captures.json) · [Server](link.json) · "
             "[Vocabulary study](../summary.md)","",
             "Each check matched the original city answer, including the two generated IDs, natural stop and "
             "full vocabulary scores. Counts are per setting. Only the diagnostic runs record token IDs and scores.","",
             "| Model | CPU path | Prompt IDs | Output IDs | Answer | FP32 values | Transcript |",
             "| --- | --- | ---: | ---: | --- | ---: | --- |"]
    times = []
    for k,entry in records.items():
        tag,phase = CASES[k]
        s = entry["summary"][CASE]
        raw,log = (f"raw/{name(k,e)}.gz" for e in ("json","log"))
        if phase!="time":
            t, = s["turns"]
            isa = "AVX2" if phase=="avx2" else "AVX-512"
            lines.append(f"| {MODELS[tag]} | [{isa}]({raw}) | {t['prompt']} | {t['predicted']} | "
                         f"{t['text']} | {t['fp32']:,} | [Log]({log}) |")
            continue
        for metric,title in (("first_ms","First byte"),("whole_ms","Exit")):
            m = s[metric]
            times.append(f"| [{MODELS[tag]}]({raw}) | {title} | {m['plain']:.2f} | {m['index']:.2f} | "
                         f"{m['paired']:.3f}× | {m['wins']}/8 | {m['plain_first']:.3f}× | "
                         f"{m['index_first']:.3f}× | {m['combined']:.3f}× | [Log]({log}) |")
    if times:
        lines += ["","## Fresh commands on three Linux workers","",
                  "A disables the index and B enables it. Both clocks start before launching Python. A and B are "
                  "medians. Paired A/B is the median ratio within eight pairs. Above one favors B. AB and BA "
                  "separate the two launch orders. Overall divides the sums. Every command printed the checked answer.","",
                  "| Model | Interval | A ms | B ms | Paired A/B | B wins | AB | BA | Overall | Transcript |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |", *times]
    return ("\n".join(lines)+"\n").encode()


archive.manifest,archive.name,archive.replay,archive.report = manifest,name,replay,report

if __name__=="__main__":
    archive.main(folder=HERE)
