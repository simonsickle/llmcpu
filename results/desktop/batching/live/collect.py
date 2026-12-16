"""Check the pipe test artifacts and reconstruct every recorded timing interval."""
import gzip
from io import BytesIO
import json
from pathlib import Path
import re
from statistics import median
import subprocess as sp
import sys
import tarfile
from types import ModuleType
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
if not (HERE/"pipes.py").is_file():
    sys.path.insert(0,str(HERE.parent/"proof"))
import pipes as t
from pipes import digest, ledger, need, table

WRITER = Path("results/desktop/batching/prefix-blocks/dense/partial/collect.py")
ROOT = next(p for p in HERE.parents if (p/WRITER).is_file())
CASES = {f"{k}-{phase}":(k,phase) for k in t.MODELS for phase in t.PHASES}
archive = ModuleType("pipe_archive")
archive.__file__ = str(ROOT/WRITER)
with patch.dict(sys.modules,{"partial":t}):
    raw = Path(archive.__file__).read_bytes()
    need(digest(raw)=="6f3b3fb15239b1e72d380ee24b48049ed9c7d110421c4441fe8b044279a3ee5d","Archive helper changed")
    exec(compile(raw,archive.__file__,"exec"),archive.__dict__)
archive.HERE = HERE if (HERE/"patch.py").is_file() else HERE.parent/"cli"
archive.CASES = CASES
archive.TOOLS = ("README.md","pipes.py","test_pipes.py","collect.py","test_collect.py",
                 "patch.py","live.inc","cases.inc")
archive.INPUTS = dict(pins="launch.sha256",parent="parent.sha256",code="source.sha256",link="base.txt",
                      before="before.sha256",after="after.sha256",patch="release.patch.gz")


def manifest(meta,_link,source=None,history=False):
    need(re.fullmatch(b"[0-9a-f]{64}\n",meta["base.txt"]),"Expected a public base commit")
    base = meta["base.txt"].decode().strip()
    pins = meta["launch.sha256"]
    info = t.identity(pins)
    original = table(meta["parent.sha256"])
    need(len(original) in (357,358) and t.CSV_FILES.items()<=original.items(),"Unexpected base sources")
    trial = table(meta["source.sha256"])
    before,after = ({k:files[k] for k in t.CHANGES} for files in (original,trial))
    need(ledger(before)==meta["before.sha256"] and ledger(after)==meta["after.sha256"],"Wrong changes")
    need(original|after==trial and original.keys()==trial.keys() and all(before[k]!=after[k] for k in t.CHANGES),
         "Unexpected patch")
    need(info["source"]==digest(meta["source.sha256"]),"Source and launch inventories disagree")
    delta = gzip.decompress(meta["release.patch.gz"])
    headers = [s for s in delta.decode().splitlines() if s.startswith("diff --git ")]
    need(headers==[f"diff --git a/{k} b/{k}" for k in sorted(after)],"Wrong patch targets")
    if source:
        t.snapshot(source.resolve(),pins)
    if history:
        data = sp.check_output(["git","archive",base,"src","scripts","tests","examples","Makefile","llmcpu.ps1"],
                               cwd=ROOT)
        with tarfile.open(fileobj=BytesIO(data)) as tree:
            files = {p.name:digest(tree.extractfile(p).read()) for p in tree if p.isfile()}
        need(files==original,"Wrong parent code")
        archive.replay_patch(base,before,after,delta)
    return dict(**info,base=base,parent=digest(meta["parent.sha256"]),patch=digest(delta))


def name(key,ext):
    return f"live139-{key}.{ext}"


def clocks(doc):
    data = doc["launches"]
    need(len(data)==18,"Six three-way comparisons")
    expected = ("148","481","814","184","841","418")
    for i,row in enumerate(expected):
        need([(r["pair"],r["arm"]) for r in data[3*i:3*i+3]]==
             [(i+1,{"1":"solo","4":"live4","8":"live8"}[a]) for a in row],"Unbalanced trial")
    for live in ("live4","live8"):
        def clock(row,field):
            end = row["rows"][-1][0]
            start = row["rows"][0][0]
            return {"first":start,"later":end-start,"last":end,"whole":row["exit_ns"]}[field]
        for field in ("first","later","last","whole"):
            a,b = ([clock(r,field) for r in data if r["arm"]==arm] for arm in ("solo",live))
            ratios = [x/y for x,y in zip(a,b,strict=True)]
            first = [order.index("1")<order.index(live[-1]) for order in expected]
            def split(which):
                return sorted(v for v,f in zip(ratios,first) if f==which)[1]
            result = dict(solo_ms=median(a)/1e6,live_ms=median(b)/1e6,ratios=ratios,
                          paired=median(ratios),wins=sum(x>y for x,y in zip(a,b)),
                          overall=sum(a)/sum(b),solo_first=split(True),live_first=split(False))
            need(result==doc["summary"]["times"][live][field],"Wrong duration ratios")


def replay(raw,pins):
    keys = [k for k in CASES if name(k,"json") in raw]
    need(keys and set(raw)=={name(k,e) for k in keys for e in ("json","log")},"Missing or unknown report")
    captures = {}
    for k in keys:
        key,phase = CASES[k]
        refs = []
        if phase=="time":
            for mode in ("check","avx2"):
                proof = f"{key}-{mode}"
                need(proof in captures,"Missing "+proof)
                refs.append(raw[name(proof,"json")])
        doc = t.validate(raw[name(k,"json")],pins,*refs)
        need(doc["config"]["key"]==key and doc["phase"]==phase,"Incorrect model or phase")
        need(t.console(doc)==raw[name(k,"log")],"Different console")
        if phase=="time":
            clocks(doc)
        captures[k] = dict(originals={name(k,e):digest(raw[name(k,e)]) for e in ("json","log")},
                           summary=doc["summary"])
    return captures


def report(caps):
    out = ["# Replies over an open input pipe","",
           "[Method](README.md) · [Timing details](captures.json) · [Launch manifest](launch.sha256)","",
           "Eleven questions arrive in bursts of 1, 3, 4, 2 and 1. The first ten answers had to arrive before "
           "the producer could finish writing the input. The last row has no newline. It completes at EOF.","",
           "Each run compares one serial slot with four and eight live slots. The commands emitted identical "
           "bytes in input order within each row below. The last column counts matches to the "
           "[earlier one-slot answers](../eight/gaps/natural/summary.md) on the selected questions.","",
           "| Model | CPU path | Prompt tokens | Generated tokens | Natural stops | Prior matches |",
           "| --- | --- | ---: | ---: | ---: | ---: |"]
    for k,c in caps.items():
        key,phase = CASES[k]
        if phase=="time":
            continue
        s = c["summary"]
        cpu = "Automatic" if phase=="check" else "AVX2"
        out.append(f"| [{t.MODELS[key]}](raw/{name(k,'json')}.gz) | [{cpu}](raw/{name(k,'log')}.gz) | "
                   f"{s['prompt']} | {s['generated']} | {s['eos']}/11 | {s['historical']}/11 |")
    for key,model in t.MODELS.items():
        k = key+"-time"
        if k not in caps:
            continue
        out += ["","## "+model,"",f"[Launches](raw/{name(k,'json')}.gz) · [Log](raw/{name(k,'log')}.gz)","",
                "Times are medians from six fresh launches per setting. Paired ratios divide one-slot time by "
                "live time within each round. Values above one favor live mode. Order columns split the rounds "
                "by which command ran first.","",
                "| Live slots | Interval | Serial ms | Live ms | Paired ratio | Wins | Serial first | Live first |",
                "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for arm in ("live4","live8"):
            for field,label in (("first","First reply"),("later","After first reply"),
                                ("last","All replies"),("whole","Whole command")):
                v = caps[k]["summary"]["times"][arm][field]
                out.append(f"| {arm[-1]} | {label} | {v['solo_ms']:,.2f} | {v['live_ms']:,.2f} | "
                           f"{v['paired']:.3f}× | {v['wins']}/6 | {v['solo_first']:.3f}× | {v['live_first']:.3f}× |")
    return ("\n".join(out)+"\n").encode()


archive.manifest,archive.name,archive.replay,archive.report = manifest,name,replay,report

if __name__=="__main__":
    archive.main(["--link" if k=="--base" else k for k in sys.argv[1:]],folder=HERE)
