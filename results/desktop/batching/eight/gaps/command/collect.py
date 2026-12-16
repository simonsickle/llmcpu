"""Replay the command's ordinary, restricted and timed eight-slot queues."""
import gzip
from io import BytesIO
import json
from pathlib import Path
import re
import subprocess as sp
import sys
import tarfile
from types import ModuleType
from unittest.mock import patch

import build

HERE = Path(__file__).resolve().parent
if not (HERE/"gaps.py").exists():
    sys.path.insert(0, str(HERE.parent/"serve"))
import gaps
from gaps import digest, need

BASE = Path("results/desktop/batching/prefix-blocks/dense/partial")
ROOT = next(p for p in HERE.parents if (p/BASE/"collect.py").is_file())
EDITED = {"src/desktop/"+k for k in ("CMakeLists.txt","slot_context.inc","slot_order.inc","slots.hpp","slots.cmake")}
EDITED.update(("scripts/batch_prompts.py","scripts/local.py","tests/slot_windows.cpp","tests/test_eight_slots.py"))
NEW = {"src/desktop/"+k for k in ("gap_plan.hpp","gap_matrix.inc","gap_rows.cmake")}
CASES = {f"{tag}-{phase}":(tag,phase) for tag in gaps.MODELS for phase in ("check","avx2","time")}

# Reuse the previous study's checksummed writer and two-way patch replay.
archive = ModuleType("slot_archive")
archive.__file__ = str(ROOT/BASE/"collect.py")
with patch.dict(sys.modules, {"partial":gaps}):
    raw = Path(archive.__file__).read_bytes()
    need(digest(raw)=="6f3b3fb15239b1e72d380ee24b48049ed9c7d110421c4441fe8b044279a3ee5d","Archive helper changed")
    exec(compile(raw, archive.__file__, "exec"), archive.__dict__)
archive.HERE = HERE if (HERE/"patch.py").is_file() else HERE.parent/"gaps"
archive.CASES = CASES
archive.TOOLS = ("README.md","collect.py","test_collect.py","gaps.py","test_gaps.py",
                 "build.py","patch.py","cases.inc","native.py")
archive.INPUTS = dict(pins="launch.sha256", parent="parent.sha256", code="source.sha256",
                      before="before.sha256", after="after.sha256", patch="release.patch.gz",
                      link="base.txt", native="native.log", build="build.json")


def check_build(raw, server, source, delta):
    info = json.loads(raw)
    need(raw==build.encode(info) and info["options"]==build.OPTIONS, "Build options")
    need((info["server"],info["source"],info["patch"])==(server,source,delta), "Build inputs or product")
    generated = info["generated"]
    files = [name for command,names in info["commands"].items() for name in names]
    need(build.REQUIRED<=generated.keys() and sorted(files)==sorted(generated), "Generated translation units")
    need(all(re.fullmatch(r"desktop-[\w-]+\.c(pp)?",k) for k in files), "Generated filenames")
    need(all(re.fullmatch("[0-9a-f]{64}",h) for h in (info["database"],*generated.values())), "Source IDs")
    need(set(info["tools"])=={"cc","c++","cmake","ninja"} and all(info["tools"].values()), "Tool versions")


def native_log():
    lines = []
    for setting in ("unset","01","0","1"):
        lines += ["window checks passed", "PASS slot map and live ownership, LLMCPU_SLOT_GAPS "+setting]
    lines += ["334 synthetic dense prefix gate checks passed",
              "PASS dense context eligibility with the current slot implementation"]
    return ("\n".join(lines)+"\n").encode()


def verify_history(commit, parent, before, after, delta):
    # Read just the tracked code inputs from the base. Neither this nor
    # replay_patch applies the candidate patch to the user's working tree.
    keys = ("Makefile","llmcpu.ps1","examples","src","scripts","tests")
    data = sp.check_output(["git","archive","--format=tar",commit,"--",*keys],cwd=ROOT)
    with tarfile.open(fileobj=BytesIO(data)) as tree:
        old = {p.name:digest(tree.extractfile(p).read()) for p in tree if p.isfile()}
    need(parent==old, "Wrong base code")
    archive.replay_patch(commit, before, after, delta)


def manifest(meta, _link, source=None, history=False):
    need(re.fullmatch(b"[0-9a-f]{64}\n",meta["base.txt"]), "Expected public base commit")
    commit = meta["base.txt"].decode().strip()
    pins = meta["launch.sha256"]
    gaps.identity(pins)
    launch = gaps.table(pins)
    server = launch.pop(gaps.BINARY)
    launch.pop("driver/gaps.py")
    before = gaps.table(meta["before.sha256"])
    need(before.keys()==EDITED and gaps.ledger(before)==meta["before.sha256"], "Wrong original files")
    after = {k:launch[k] for k in EDITED|NEW}
    need(all(before[k]!=after[k] for k in EDITED) and gaps.ledger(after)==meta["after.sha256"], "Wrong edits")
    parent = {k:v for k,v in launch.items() if k not in NEW} | before
    need(len(parent)==354 and gaps.CSV_FILES.items()<=parent.items() and
         gaps.ledger(parent)==meta["parent.sha256"], "Wrong parent")
    need(len(launch)==357 and gaps.ledger(launch)==meta["source.sha256"], "Wrong measured sources")
    code = digest(meta["source.sha256"])
    delta = gzip.decompress(meta["release.patch.gz"])
    headers = [s for s in delta.decode().splitlines() if s.startswith("diff --git ")]
    need(headers==[f"diff --git a/{k} b/{k}" for k in sorted(after)], "Unexpected patch targets")
    need(meta["native.log"]==native_log(), "Missing native checks")
    check_build(meta["build.json"], server, code, digest(delta))
    if source:
        gaps.snapshot(source.resolve(), pins)
        need(build.receipt(source,server,code,digest(delta))==meta["build.json"], "Build changed")
    if history:
        verify_history(commit,parent,before,after,delta)
    return dict(base=commit,server=server,source=code,manifest=digest(pins),patch=digest(delta),
                native=digest(meta["native.log"]),build=digest(meta["build.json"]))


def name(key, ext):
    return f"gap123-{key}.{ext}"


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
        doc = gaps.validate(raw[name(key,"json")], pins, *refs)
        need(doc["phase"]==phase and doc["config"]["model"]==gaps.MODELS[tag], "Wrong model or phase")
        need(gaps.console(doc)==raw[name(key,"log")], "Console mismatch "+key)
        records[key] = dict(originals={name(key,e):digest(raw[name(key,e)]) for e in ("json","log")},
                            summary=doc["summary"])
    return records


def report(records):
    lines = ["# Eight slots with indexed attention", "",
             "[Method](README.md) · [Build](build.json) · [Statistics](captures.json) · [Native checks](native.log)", "",
             "Each check compares the ordinary pool and the indexed pool with serial answers. "
             "Counts below describe the indexed pool, including probes in the full vocabulary score total. "
             "Separated graphs contain active slots with at least one gap.", "",
             "| Model | CPU path | Console | Score rows | FP32 scores | Live refills | Separated graphs |",
             "| --- | --- | --- | ---: | ---: | ---: | ---: |"]
    for key,row in records.items():
        tag,phase = CASES[key]
        if phase=="time":
            continue
        s = row["summary"]["gaps"]
        label = "Automatic" if phase=="check" else "AVX2"
        lines.append(f"| {gaps.MODELS[tag]} | [{label}](raw/{name(key,'json')}.gz) | "
                     f"[Log](raw/{name(key,'log')}.gz) | {s['rows']:,} | {s['fp32']:,} | "
                     f"{s['refills']} | {sum(s['masks'].values())} |")
    for key,row in records.items():
        tag,phase = CASES[key]
        if phase!="time":
            continue
        s = row["summary"]
        a,b = (s["rates"][k] for k in ("pool8","gaps"))
        lines += ["",f"## {gaps.MODELS[tag]} queue times","",
                  f"[Raw pairs](raw/{name(key,'json')}.gz) · [Log](raw/{name(key,'log')}.gz)", "",
                  f"{s['requests']} requests produced {s['tokens']} output IDs. "
                  f"Median throughput changed from {a['requests_s']:.2f} to {b['requests_s']:.2f} requests/s "
                  f"and from {a['ids_s']:.2f} to {b['ids_s']:.2f} output IDs/s.", "",
                  "A uses the ordinary pool and B enables indexed attention. The arm columns show independent medians. "
                  "Ratios above one favor B. AB and BA split paired medians by launch order.", "",
                  "| Metric | A | B | Paired A/B | B wins | AB | BA |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for metric,label in (("wall_s","Queue seconds"),("latency_ms","Median request ms"),
                             ("p95_latency_ms","p95 request ms"),("p95_finish_ms","p95 completion ms"),
                             ("calls","Graph calls")):
            m = s[metric]
            lines.append(f"| {label} | {m['default']:.3f} | {m['gaps']:.3f} | {m['paired']:.4f}× | "
                         f"{m['wins']}/{len(m['ratios'])} | {m['default_first']:.4f}× | {m['gaps_first']:.4f}× |")
    return ("\n".join(lines)+"\n").encode()


archive.name,archive.manifest,archive.replay,archive.report = name,manifest,replay,report


def main(argv=None, folder=HERE):
    argv = sys.argv[1:] if argv is None else argv
    archive.main(["--link" if k=="--base" else k for k in argv],folder)


if __name__=="__main__":
    main()
