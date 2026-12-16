"""Replay the Qwen dense Q4_K score checks and paired singleton measurements."""
import gzip
from io import BytesIO
import json
from math import isclose
from pathlib import Path
import re
from statistics import median
import subprocess as sp
import sys
import tarfile
from types import ModuleType
from unittest.mock import patch

import build

HERE = Path(__file__).resolve().parent
if not (HERE/"gemv.py").is_file():
    sys.path[:0] = [str(HERE.parent/s) for s in ("proof","gemv")]
import gemv
import native
from gemv import digest, need

BASE = Path("results/desktop/batching/prefix-blocks/dense/partial")
ROOT = next(p for p in HERE.parents if (p/BASE/"collect.py").is_file())
EDITED = {"src/desktop/"+k for k in ("dispatch.cpp","matrix.cpp","q4rows_512.hpp","q4rows_512.inc","rows.h")}
EDITED.add("tests/q4raw.inc")
CASES = {f"{tag}-{phase}":(tag,phase) for tag in ("q2","q3") for phase in ("check","avx2","time")}

# Keep the same append-only raw archive and two-way patch check as the
# dense prefix measurements. Substitute the driver, inputs and reports.
archive = ModuleType("gemv_archive")
archive.__file__ = str(ROOT/BASE/"collect.py")
with patch.dict(sys.modules, {"partial":gemv}):
    raw = Path(archive.__file__).read_bytes()
    need(digest(raw)=="6f3b3fb15239b1e72d380ee24b48049ed9c7d110421c4441fe8b044279a3ee5d","Archive helper changed")
    exec(compile(raw,archive.__file__,"exec"),archive.__dict__)
archive.HERE = HERE if (HERE/"patch.py").is_file() else HERE.parent/"gemv"
archive.CASES = CASES
archive.TOOLS = ("README.md","collect.py","test_collect.py","gemv.py","test_gemv.py",
                 "build.py","patch.py","kernel.inc","native.py","check.cpp")
archive.INPUTS = dict(pins="launch.sha256", parent="parent.sha256", code="source.sha256",
                      before="before.sha256", after="after.sha256", patch="release.patch.gz",
                      link="base.txt", native="native.log", build="build.json")


def check_build(raw, server, source, delta):
    info = json.loads(raw)
    need(raw==build.encode(info) and info["options"]==build.OPTIONS, "Build options")
    need((info["server"],info["source"],info["patch"])==(server,source,delta), "Build inputs or product")
    files = info["generated"]
    need(build.GENERATED<=files.keys() and all(re.fullmatch(r"desktop-[\w-]+\.c(pp)?",k) for k in files),
         "Generated server files")
    need(info["units"].keys()==build.UNITS.keys(), "Wrong translation units")
    hashes = [info["database"],server,info["checker"],*files.values()]
    for name,unit in info["units"].items():
        cmd = unit["command"].split()
        need(unit["includes"]==build.UNITS[name] and ("$ROOT/"+name) in cmd and
             all(k in cmd for k in ("-O3","-DNDEBUG","-c","-o")) and
             not any(k.startswith(("-mavx512","-march=native","-DLLMCPU_TEST_AVX2_ONLY")) for k in cmd),
             "Kernel command or dependencies "+name)
        hashes.append(unit["object"])
    need(len(set(hashes[-4:]))==4 and info["checker"]!=server and
         all(re.fullmatch("[0-9a-f]{64}",h) for h in hashes), "Build hashes")
    need(set(info["tools"])=={"cc","c++","cmake","ninja"} and all(info["tools"].values()), "Tool versions")


def verify_history(commit, parent, before, after, delta):
    data = sp.check_output(["git","archive","--format=tar",commit,"--",
                            "src","scripts","tests","examples","Makefile","llmcpu.ps1"],cwd=ROOT)
    with tarfile.open(fileobj=BytesIO(data)) as tree:
        old = {p.name:digest(tree.extractfile(p).read()) for p in tree if p.isfile()}
    need(parent==old, "Wrong base code")
    archive.replay_patch(commit,before,after,delta)


def manifest(meta, _link, source=None, history=False):
    need(re.fullmatch(b"[0-9a-f]{64}\n",meta["base.txt"]), "Expected public base commit")
    commit = meta["base.txt"].decode().strip()
    pins = meta["launch.sha256"]
    gemv.identity(pins)
    launch = gemv.table(pins)
    server = launch.pop(gemv.BINARY)
    need(launch.pop(gemv.DRIVER)==digest(Path(gemv.__file__).read_bytes()), "Different driver")
    before = gemv.table(meta["before.sha256"])
    need(before.keys()==EDITED and gemv.ledger(before)==meta["before.sha256"], "Wrong original files")
    after = {k:launch[k] for k in EDITED}
    need(all(before[k]!=after[k] for k in EDITED) and gemv.ledger(after)==meta["after.sha256"], "Wrong edits")
    parent = launch | before
    need(len(parent) in (352,355) and gemv.ledger(parent)==meta["parent.sha256"], "Wrong parent")
    need(gemv.ledger(launch)==meta["source.sha256"], "Wrong source export")
    code = digest(meta["source.sha256"])
    delta = gzip.decompress(meta["release.patch.gz"])
    headers = [s for s in delta.decode().splitlines() if s.startswith("diff --git ")]
    need(headers==[f"diff --git a/{k} b/{k}" for k in sorted(after)], "Unexpected patch targets")
    need(meta["native.log"]==native.expected(), "Missing native checks")
    check_build(meta["build.json"],server,code,digest(delta))
    if source:
        gemv.snapshot(source.resolve(),pins)
        need(build.receipt(source,code,digest(delta))==meta["build.json"], "Build changed")
    if history:
        verify_history(commit,parent,before,after,delta)
    return dict(base=commit,server=server,source=code,manifest=digest(pins),patch=digest(delta),
                native=digest(meta["native.log"]),build=digest(meta["build.json"]))


def name(key, ext):
    return f"gemv131-{key}.{ext}"


METRICS = {"first":"Time to first token","body":"First to last token",
           "wall":"Complete request","decode":"Server decode"}
TASKS = {"cache":"CPU cache question","brief":"Library newsletter","total":"Both requests"}


def verify_times(doc):
    # Derive the table independently from the raw clock vectors. Pair by
    # launch order before any medians, including for the two-request total.
    runs = doc["launches"]
    need(len(runs)==12, "Expected six pairs")
    order = "AB" "BA" "BA" "AB" "AB" "BA"
    samples = []
    for i,run in enumerate(runs):
        need(run["arm"]==("plain" if order[i]=="A" else "x4") and run["pair"]==1+i//2, "Launch order")
        values = {}
        for row in run["rows"]:
            task = row["name"]
            if task=="warm":
                continue
            need(task in ("cache","brief") and task not in values, "Timing task")
            c = row["clock"]
            need(len(c)==(50 if task=="cache" else 66), "Wrong clock length")
            values[task] = dict(first=c[1]-c[0], body=c[-2]-c[1], wall=c[-1]-c[0], decode=row["predicted_ms"]/1000)
            need(all(t>0 for t in values[task].values()), "Nonpositive elapsed time")
        need(set(values)=={"cache","brief"}, "Missing timing task")
        values["total"] = {k:values["cache"][k]+values["brief"][k] for k in METRICS}
        samples.append(values)
    for key in TASKS:
        for metric in METRICS:
            times = [row[key][metric] for row in samples]
            a,b = ([v for arm,v in zip(order,times) if arm==wanted] for wanted in "AB")
            ratios = [x/y for x,y in zip(a,b)]
            ab,ba = ([r for r,first in zip(ratios,order[::2]) if first==wanted] for wanted in "AB")
            expected = dict(plain=median(a), x4=median(b), paired=median(ratios),
                            plain_first=median(ab), x4_first=median(ba), overall=sum(a)/sum(b))
            stats = doc["summary"][key][metric]
            need(len(stats["ratios"])==6 and all(isclose(v,w,rel_tol=1e-12) for v,w in zip(ratios,stats["ratios"]))
                 and stats["wins"]==sum(x<y for x,y in zip(b,a))
                 and all(isclose(v,stats[k],rel_tol=1e-12) for k,v in expected.items()),
                 "Paired timing statistics "+key+" "+metric)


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


def report(records):
    lines = ["# Four mapped Q4_K rows per activation", "",
             "[Method](README.md) · [Build](build.json) · [Statistics](captures.json) · [Native checks](native.log)", "",
             "A runs the existing single-row code. B requests groups of four rows. "
             "Each check compares the two settings under the same CPU dispatch. "
             "Counts include the warm-up and describe one setting. The last column counts B’s first-use marker. "
             "AVX2 must leave it at zero.", "",
             "| Model | CPU path | Console | Requests | Prompt IDs | Output IDs | EOS | FP32 scores | x4 marker |",
             "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for key,row in records.items():
        tag,phase = CASES[key]
        if phase=="time":
            continue
        s = row["summary"]
        label = "Automatic" if phase=="check" else "AVX2"
        lines.append(f"| {gemv.MODELS[tag]} | [{label}](raw/{name(key,'json')}.gz) | "
                     f"[Log](raw/{name(key,'log')}.gz) | {s['requests']} | {s['prompts']:,} | "
                     f"{s['outputs']:,} | {s['eos']} | {s['fp32']:,} | {s['markers']['x4']} |")
    for key,row in records.items():
        tag,phase = CASES[key]
        if phase!="time":
            continue
        s = row["summary"]
        a,b = (110/s["total"]["body"][k] for k in ("plain","x4"))
        lines += ["",f"## {gemv.MODELS[tag]} with three workers","",
                  f"[Original timings](raw/{name(key,'json')}.gz) · [Console](raw/{name(key,'log')}.gz)", "",
                  f"Excluding each first token, the two requests delivered 110 tokens at "
                  f"{a:.2f} tokens/s with A and {b:.2f} tokens/s with B. These rates divide 110 by "
                  "the median sum of the two first-to-last intervals. "
                  "Complete request time includes prompt processing and the end of the stream. "
                  "Tokenization and startup are outside the clock.", "",
                  "A and B show separate medians. The paired ratio is the median of six A/B times. "
                  "AB and BA separate those ratios by launch order. Overall divides the sums of the times. "
                  "A ratio above one favors B. Ties count as zero wins.", "",
                  "| Workload | Interval | A ms | B ms | Paired | B wins | AB | BA | Overall |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for task in ("total","cache","brief"):
            for metric,label in METRICS.items():
                m = s[task][metric]
                lines.append(f"| {TASKS[task]} | {label} | {m['plain']*1000:,.2f} | {m['x4']*1000:,.2f} | "
                             f"{m['paired']:.4f}× | {m['wins']}/{len(m['ratios'])} | "
                             f"{m['plain_first']:.4f}× | {m['x4_first']:.4f}× | {m['overall']:.4f}× |")
    return ("\n".join(lines)+"\n").encode()


archive.name,archive.manifest,archive.replay,archive.report = name,manifest,replay,report


def main(argv=None, folder=HERE):
    argv = sys.argv[1:] if argv is None else argv
    archive.main(["--link" if k=="--base" else k for k in argv],folder)


if __name__=="__main__":
    main()
