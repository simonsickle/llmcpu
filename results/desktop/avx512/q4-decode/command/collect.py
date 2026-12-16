"""Verify the Qwen launcher change, exact scores and paired command times."""
import gzip
from html import escape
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
if not (HERE/"decode.py").is_file():
    sys.path.insert(0,str(HERE.parent/"proof"))
import decode
from decode import BINARY, MODELS, digest, ledger, need, table

WRITER = Path("results/desktop/batching/prefix-blocks/dense/partial/collect.py")
ROOT = next(p for p in HERE.parents if (p/WRITER).is_file())
PRIOR = Path("results/desktop/batching/eight/gaps/command/launch.sha256")
FILES = ("scripts/local.py","tests/test_desktop.py")
PROMPTS = {"cache":"CPU cache","brief":"Library news"}
ARMS = {"plain":"A","tuned":"B"}
CASES = {f"{model}-{phase}":(model,phase) for model in ("q2","q3") for phase in ("check","avx2","time")}

# Reuse the append-only collector, including exact decompression checks,
# replay of both possible patch sources and fresh archive readback.
archive = ModuleType("decode_archive")
archive.__file__ = str(ROOT/WRITER)
with patch.dict(sys.modules,{"partial":decode}):
    src = Path(archive.__file__).read_bytes()
    need(digest(src)=="6f3b3fb15239b1e72d380ee24b48049ed9c7d110421c4441fe8b044279a3ee5d","Archive helper changed")
    exec(compile(src,archive.__file__,"exec"),archive.__dict__)
archive.HERE = HERE if (HERE/"patch.py").is_file() else HERE.parent/"cli"
archive.CASES = CASES
archive.TOOLS = ("README.md","decode.py","test_decode.py","collect.py","test_collect.py","patch.py")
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
    decode.identity(pins)
    launch = table(pins)
    parent = table(meta["parent.sha256"])
    code = table(meta["source.sha256"])
    need(launch==code|{BINARY:original[BINARY],decode.DRIVER:digest(Path(decode.__file__).read_bytes())},
         "Unexpected executable, driver or application file")
    # Later edits to Python commands need no server rebuild. Accept them only
    # as part of the named parent, preserving every native source and input.
    def native(files):
        return {k:h for k,h in files.items() if k=="Makefile" or k.startswith("src/")}
    need(len(parent) in (357,358) and set(parent)==set(code) and
         native(parent)==native(original) and "src/desktop/CMakeLists.txt" in parent,
         "Native source differs from the recorded server")
    before,after = ({k:files[k] for k in FILES} for files in (parent,code))
    need(all(before[k]!=after[k] for k in FILES) and ledger(before)==meta["before.sha256"] and
         ledger(after)==meta["after.sha256"] and code==parent|after,"Expected exactly two edited files")
    delta = gzip.decompress(meta["release.patch.gz"])
    headers = [s for s in delta.decode().splitlines() if s.startswith("diff --git ")]
    need(headers==[f"diff --git a/{k} b/{k}" for k in FILES],"Unexpected patch targets")
    if source:
        decode.snapshot(source.resolve(),pins)
    if history:
        history_check(commit,prior,parent,before,after,delta)
    return dict(base=commit,previous=digest(prior),server=launch[BINARY],source=digest(meta["source.sha256"]),
                manifest=digest(pins),patch=digest(delta))


def name(key,ext):
    return f"apply153-{key}.{ext}"


def verify_times(doc):
    """Rebuild paired ratios independently and keep each command's two intervals."""
    intervals = []
    previous = 0
    rows = doc["launches"]
    order = [(i,case,arm) for i,arms in enumerate(("AB","BA","BA","AB"),1)
             for case in (list(PROMPTS) if i%2 else list(PROMPTS)[::-1]) for arm in arms]
    need(len(rows)==len(order),"Unexpected number of launches")
    for row,(pair,case,arm) in zip(rows,order,strict=True):
        need(row["case"]==case and row["pair"]==pair and ARMS.get(row["arm"])==arm,"Wrong timing order")
        start,seen,end = row["clock_ns"]
        need(all(type(t) is int for t in (start,seen,end)) and previous<start<seen<=end,"Clock order")
        previous = end
        intervals.append(dict(case=case,pair=pair,arm=arm,first_ns=seen-start,whole_ns=end-start))
    for case in PROMPTS:
        for k in ("first","whole"):
            a,b = ([r[k+"_ns"] for r in intervals if r["case"]==case and r["arm"]==arm] for arm in "AB")
            ratios = [x/y for x,y in zip(a,b,strict=True)]
            expected = dict(plain=median(a)/1e6,tuned=median(b)/1e6,ratios=ratios,wins=sum(x>1 for x in ratios),
                            paired=median(ratios),combined=sum(a)/sum(b),plain_first=(ratios[0]+ratios[3])/2,
                            tuned_first=(ratios[1]+ratios[2])/2)
            need(expected==doc["summary"][case][k+"_ms"],"Paired statistics differ from clocks")
    return intervals


def replay(raw,pins):
    keys = [k for k in CASES if name(k,"json") in raw]
    need(keys and set(raw)=={name(k,e) for k in keys for e in ("json","log")},"Missing or extra capture file")
    records = {}
    for key in keys:
        model,phase = CASES[key]
        refs = []
        if phase=="time":
            for mode in ("check","avx2"):
                dep = model+"-"+mode
                need(dep in records,"Missing "+dep)
                refs.append(raw[name(dep,"json")])
        doc = decode.validate(raw[name(key,"json")],pins,*refs)
        cfg = doc["config"]
        need(doc["phase"]==phase and cfg["key"]==model and cfg["model"]==MODELS[model],"Wrong model or phase")
        need(decode.console(doc)==raw[name(key,"log")],"Console differs for "+key)
        commands = {case:{arm:decode.command(cfg,case,arm) for arm in ARMS} for case in PROMPTS}
        records[key] = dict(originals={name(key,e):digest(raw[name(key,e)]) for e in ("json","log")},
                            commands=commands,summary=doc["summary"])
        if phase=="time":
            records[key]["intervals"] = verify_times(doc)
    return records


def report(records):
    lines = ["# One-shot CPU chat with mapped Qwen models","",
             "[Method](README.md) · [Commands and intervals](captures.json) · "
             "[Launcher patch](release.patch.gz) · [Launch manifest](launch.sha256)","",
             "A uses mapped weights. B uses the same file and adds `--tuned-ops`. "
             "On Qwen3 4B the preset also requests tuned attention. "
             "Each pair of settings must match within its CPU path. The table counts one setting. "
             "A length stop means the response reached the 192-token limit.","",
             "| Model | CPU path | Log | Prompt | Input IDs | Output IDs | Stop | FP32 scores |",
             "| --- | --- | --- | --- | ---: | ---: | --- | ---: |"]
    answers = []
    for key,record in records.items():
        model,phase = CASES[key]
        if phase=="time":
            continue
        path = "AVX-512" if phase=="check" else "AVX2"
        for case,title in PROMPTS.items():
            s = record["summary"][case]
            turn, = s["turns"]
            need(turn["fp32"]==s["fp32"]==151936*turn["predicted"]>0 and turn["cached"]==0,
                 "Unexpected score or cache count")
            lines.append(f"| {MODELS[model]} | [{path}](raw/{name(key,'json')}.gz) | "
                         f"[Log](raw/{name(key,'log')}.gz) | {title} | {turn['prompt']:,} | "
                         f"{turn['predicted']:,} | {turn['finish']} | {turn['fp32']:,} |")
            if phase=="check":
                answers.extend(["",f"### {MODELS[model]} · {title}","",f"<pre>{escape(turn['text'])}</pre>"])
    if answers:
        lines += ["","## AVX-512 replies","",
                  "These are the model outputs, including any truncated text. Their accuracy was not graded."] + answers
    for key,record in records.items():
        model,phase = CASES[key]
        if phase!="time":
            continue
        lines += ["",f"## {MODELS[model]} command times","",
                  f"[Raw timings](raw/{name(key,'json')}.gz) · [Log](raw/{name(key,'log')}.gz)","",
                  "Times are medians from launch. A paired A/B ratio above one favors B. The order columns "
                  "split median ratios by which command ran first. Overall divides the sums.","",
                  "| Prompt | Until | A ms | B ms | Paired A/B | B wins | A first | B first | Overall |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for case,title in PROMPTS.items():
            for field,label in (("first_ms","First byte"),("whole_ms","Exit")):
                m = record["summary"][case][field]
                lines.append(f"| {title} | {label} | {m['plain']:,.2f} | {m['tuned']:,.2f} | {m['paired']:.4f}× | "
                             f"{m['wins']}/4 | {m['plain_first']:.4f}× | {m['tuned_first']:.4f}× | {m['combined']:.4f}× |")
        lines += ["","Each row below is one launch. Both intervals start before Python runs.","",
                  "| Pair | Prompt | Setting | First byte ms | Exit ms |",
                  "| ---: | --- | --- | ---: | ---: |"]
        for r in record["intervals"]:
            lines.append(f"| {r['pair']} | {PROMPTS[r['case']]} | {r['arm']} | "
                         f"{r['first_ns']/1e6:,.2f} | {r['whole_ns']/1e6:,.2f} |")
    return ("\n".join(lines)+"\n").encode()


archive.name,archive.manifest,archive.replay,archive.report = name,manifest,replay,report


def main(argv=None,folder=HERE):
    args = sys.argv[1:] if argv is None else argv
    archive.main(["--link" if arg=="--base" else arg for arg in args],folder)


if __name__=="__main__":
    main()
