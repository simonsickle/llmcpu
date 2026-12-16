"""Recheck the plain-chat comparison against its two-file change and original server."""
import gzip
from io import BytesIO
from pathlib import Path
from statistics import median
import re
import subprocess as sp
import sys
import tarfile
from types import ModuleType
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
if not (HERE/"chat.py").exists():
    sys.path.insert(0, str(HERE.parent/"proof"))
import chat
from chat import digest, ledger, table

WRITER = Path("results/desktop/batching/prefix-blocks/dense/partial/collect.py")
ROOT = next(p for p in HERE.parents if (p/WRITER).is_file())
PRIOR = Path("results/desktop/batching/eight/gaps/command/launch.sha256")
BINARY = "build/linux/bin/llama-server"
FILES = ("scripts/local.py","tests/test_desktop.py")
CASES = {f"{n}-{phase}":(n,phase) for n in (3,4) for phase in ("check","avx2","time")}


def need(ok,why):
    if not ok:
        raise ValueError(why)


# Reuse the recorded writer for deterministic packing, replaying both
# versions of the patch and comparing the original reports byte for byte.
archive = ModuleType("chat_archive")
archive.__file__ = str(ROOT/WRITER)
with patch.dict(sys.modules,{"partial":chat}):
    raw = Path(archive.__file__).read_bytes()
    need(digest(raw)=="6f3b3fb15239b1e72d380ee24b48049ed9c7d110421c4441fe8b044279a3ee5d","Archive helper changed")
    exec(compile(raw, archive.__file__, "exec"), archive.__dict__)
archive.HERE = HERE if (HERE/"patch.py").is_file() else HERE.parent/"cli"
archive.CASES = CASES
archive.TOOLS = ("README.md","chat.py","test_chat.py","collect.py","test_collect.py","patch.py")
archive.INPUTS = dict(pins="launch.sha256",parent="parent.sha256",code="source.sha256",
                      before="before.sha256",after="after.sha256",patch="release.patch.gz",link="base.txt")


def history_check(commit,prior,parent,before,after,delta):
    need(sp.check_output(["git","show",commit+":"+str(PRIOR)],cwd=ROOT)==prior,"Previous build receipt changed")
    keys = ("Makefile","llmcpu.ps1","examples","src","scripts","tests")
    raw = sp.check_output(["git","archive","--format=tar",commit,"--",*keys],cwd=ROOT)
    with tarfile.open(fileobj=BytesIO(raw)) as tree:
        files = {p.name:digest(tree.extractfile(p).read()) for p in tree if p.isfile()}
    need(files==parent,"Original source differs")
    archive.replay_patch(commit,before,after,delta)


def manifest(meta,_link,source=None,history=False):
    need(re.fullmatch(b"[0-9a-f]{64}\n",meta["base.txt"]),"Expected a public base commit")
    commit = meta["base.txt"].decode().strip()
    prior = (ROOT/PRIOR).read_bytes()
    initial = table(prior)
    parent = {k:h for k,h in initial.items() if not k.startswith(("driver/","build/"))}
    need(len(parent)==357 and chat.CSV_FILES.items()<=parent.items() and
         ledger(parent)==meta["parent.sha256"],"Changed base sources")
    pins = meta["launch.sha256"]
    chat.identity(pins)
    launch = table(pins)
    need(launch[BINARY]==initial[BINARY],"Different server")
    before,after = ({k:entries[k] for k in FILES} for entries in (parent,launch))
    need(all(before[k]!=after[k] for k in FILES) and ledger(before)==meta["before.sha256"]
         and ledger(after)==meta["after.sha256"],"Changed before or after hashes")
    code = {k:h for k,h in launch.items() if not k.startswith(("driver/","build/"))}
    need(code==parent|after and ledger(code)==meta["source.sha256"],"Unexpected source change")
    delta = gzip.decompress(meta["release.patch.gz"])
    headers = [s for s in delta.decode().splitlines() if s.startswith("diff --git ")]
    need(headers==[f"diff --git a/{k} b/{k}" for k in FILES],"Unexpected patch targets")
    if source:
        chat.snapshot(source.resolve(),pins)
    if history:
        history_check(commit,prior,parent,before,after,delta)
    return dict(base=commit,previous=digest(prior),server=launch[BINARY],source=digest(meta["source.sha256"]),
                manifest=digest(pins),patch=digest(delta))


def name(key,ext):
    return f"chat133-{key}.{ext}"


def verify_times(doc):
    for case in ("short","article"):
        rows = [v for v in doc["launches"] if v["case"]==case]
        order = ("plain","auto","auto","plain","auto","plain","plain","auto")
        need(len(rows)==8 and all(row["pair"]==i//2+1 and row["arm"]==order[i]
             for i,row in enumerate(rows)),"Wrong launch sequence")
        for field,index in (("first_ms",1),("whole_ms",2)):
            def durations(arm):
                return [r["clock_ns"][index]-r["clock_ns"][0] for r in rows if r["arm"]==arm]
            a,b = durations("plain"),durations("auto")
            need(min(a+b)>0,"Nonpositive duration")
            ratios = [x/y for x,y in zip(a,b)]
            stats = doc["summary"][case][field]
            need(stats["ratios"]==ratios and stats["wins"]==sum(r>1 for r in ratios) and
                 stats["plain"]==median(a)/1e6 and stats["auto"]==median(b)/1e6 and
                 stats["paired"]==median(ratios) and stats["combined"]==sum(a)/sum(b) and
                 stats["plain_first"]==(ratios[0]+ratios[3])/2 and
                 stats["auto_first"]==(ratios[1]+ratios[2])/2,"Statistics differ from original clocks")


def replay(raw,pins):
    keys = [k for k in CASES if name(k,"json") in raw]
    need(keys and set(raw)=={name(k,e) for k in keys for e in ("json","log")},"Missing or unknown report")
    records = {}
    for key in keys:
        n,phase = CASES[key]
        refs = []
        if phase=="time":
            for mode in ("check","avx2"):
                proof = f"{n}-{mode}"
                need(proof in records,"Missing "+proof)
                refs.append(raw[name(proof,"json")])
        doc = chat.validate(raw[name(key,"json")],pins,*refs)
        need(doc["phase"]==phase and doc["config"]["threads"]==n,"Wrong worker count or phase")
        need(chat.console(doc)==raw[name(key,"log")],"Different console output "+key)
        if phase=="time":
            verify_times(doc)
        records[key] = dict(originals={name(key,e):digest(raw[name(key,e)]) for e in ("json","log")},
                            summary=doc["summary"])
    return records


def report(records):
    lines = ["# Automatic attention for Qwen3 0.6B chat on Linux","",
             "[Method](README.md) · [Statistics](captures.json) · [Launcher patch](release.patch.gz) · [Manifest](launch.sha256)","",
             "The plain control uses `--plain-ops`. Automatic selection omits that switch. "
             "The article check also compares `--tuned-ops`. The follow-up case includes both turns. "
             "Score counts cover one setting within each check.","",
             "| Workers | CPU path | Console | Case | Evaluated | Cached | Output IDs | FP32 scores |",
             "| ---: | --- | --- | --- | ---: | ---: | ---: | ---: |"]
    for key,record in records.items():
        n,phase = CASES[key]
        if phase=="time":
            continue
        path = "AVX-512" if phase=="check" else "AVX2"
        for case in ("short","article","follow"):
            result = record["summary"][case]
            turns = result["turns"]
            need(len(turns)==(2 if case=="follow" else 1) and
                 all(t["fp32"]==151936*t["predicted"]>0 for t in turns) and
                 sum(t["fp32"] for t in turns)==result["fp32"],"Incorrect turn or score count")
            prompt,cached,predicted = (sum(t[k] for t in turns) for k in ("prompt","cached","predicted"))
            lines.append(f"| {n} | [{path}](raw/{name(key,'json')}.gz) | [Log](raw/{name(key,'log')}.gz) | "
                         f"{case} | {prompt:,} | {cached:,} | {predicted:,} | "
                         f"{result['fp32']:,} |")
    for key,record in records.items():
        n,phase = CASES[key]
        if phase!="time":
            continue
        lines += ["",f"## {n} workers","",
                  f"[Raw timings](raw/{name(key,'json')}.gz) · [Log](raw/{name(key,'log')}.gz)","",
                  "A is plain and B is automatic. Times are separate medians. Ratios above one favor B. "
                  "AB and BA split paired medians by launch order. Overall divides summed times.","",
                  "| Prompt | From launch to | A ms | B ms | Paired A/B | B wins | AB | BA | Overall |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for case in ("short","article"):
            for field,label in (("first_ms","First answer byte"),("whole_ms","Process exit")):
                m = record["summary"][case][field]
                lines.append(f"| {case} | {label} | {m['plain']:,.2f} | {m['auto']:,.2f} | {m['paired']:.4f}× | "
                             f"{m['wins']}/4 | {m['plain_first']:.4f}× | {m['auto_first']:.4f}× | {m['combined']:.4f}× |")
    return ("\n".join(lines)+"\n").encode()


archive.name,archive.manifest,archive.replay,archive.report = name,manifest,replay,report


def main(argv=None,folder=HERE):
    argv = sys.argv[1:] if argv is None else argv
    archive.main(["--link" if k=="--base" else k for k in argv],folder)


if __name__=="__main__":
    main()
