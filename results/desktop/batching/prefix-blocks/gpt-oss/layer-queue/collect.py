"""Check GPT-OSS layer-reader launches and recompute queue times from the saved line clocks."""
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
if not (HERE/"reads.py").is_file():
    sys.path.insert(0,str(HERE.parent/"proof"))
import reads
from reads import digest

BASE = Path("results/desktop/batching/prefix-blocks/dense/partial")
ROOT = next(p for p in HERE.parents if (p/BASE/"collect.py").is_file())
EDITED = {"scripts/batch_prompts.py","scripts/local.py","src/desktop/prefix_blocks.cmake",
          "tests/test_prefix_blocks.py","tests/test_prefix_oss.py"}
CASES = ("check","time")
ARMS = ("mapped","layer")
ORDER = ARMS+ARMS[::-1]+ARMS[::-1]+ARMS
METRICS = dict(first="First answer",document="First directory question",followups="Two follow-ups",
               queue="Last line",whole="Whole queue including shutdown")
ROUTE = re.compile(r"llmcpu raw GGUF demand routes (23|24) projections (69|72) selected_bytes ([1-9][0-9]{0,10}) "
                   r"hint_bytes ([0-9]{1,11}) fallback 0")
EXPERT = 2880*2880//32*17*3
VOCAB = 201088


def need(ok,why):
    if not ok:
        raise ValueError(why)


# Reuse the established append-only gzip writer and two independent patch checks.
archive = ModuleType("layer_queue_archive")
archive.__file__ = str(ROOT/BASE/"collect.py")
with patch.dict(sys.modules, {"partial":reads}):
    raw = Path(archive.__file__).read_bytes()
    need(digest(raw)=="6f3b3fb15239b1e72d380ee24b48049ed9c7d110421c4441fe8b044279a3ee5d",
         "Archive helper changed")
    exec(compile(raw,archive.__file__,"exec"),archive.__dict__)
archive.HERE = HERE if (HERE/"patch.py").is_file() else HERE.parent/"cli"
archive.CASES = CASES
archive.TOOLS = ("README.md","collect.py","test_collect.py","reads.py","test_reads.py",
                 "build.py","patch.py","native.py")
archive.INPUTS = dict(pins="launch.sha256", parent="parent.sha256", code="source.sha256",
                      before="before.sha256", after="after.sha256", patch="release.patch.gz",
                      link="base.txt", native="native.log", build="build.json")


def check_build(raw, server, source, delta):
    info = json.loads(raw)
    need(raw==build.encode(info) and info["options"]==build.OPTIONS, "Build options")
    need((info["server"],info["source"],info["patch"])==(server,source,delta), "Build inputs or product")
    files = info["generated"]
    need(build.REQUIRED<=files.keys() and all(re.fullmatch(r"desktop-[\w-]+\.c(pp)?",k) for k in files),
         "Missing generated files")
    cmd = info["command"].split()
    need(all(k in cmd for k in ("-O3","-DNDEBUG","-DGGML_USE_CPU","-c","-o")) and
         cmd[-1]=="$ROOT/build/linux/desktop-server.cpp" and
         not any(k.startswith(("-mavx512","-march=native","-DLLMCPU_TEST_AVX2_ONLY")) for k in cmd),
         "Server compiler flags")
    hashes = [info[k] for k in ("database","object","selector","fixture","server")]
    need(all(re.fullmatch("[0-9a-f]{64}",h) for h in (*hashes,*files.values())), "Build hashes")
    need(set(info["tools"])=={"cc","c++","cmake","ninja"} and all(info["tools"].values()), "Tool versions")


def native_log():
    return b"PASS Linux prefix reader selector 122 cases\nPASS disabled prefix reader selector 122 cases\n"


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
    reads.identity(pins)
    launch = reads.table(pins)
    server = launch.pop(reads.BINARY)
    need(launch.pop(reads.DRIVER)==digest(Path(reads.__file__).read_bytes()), "Changed driver")
    before = reads.table(meta["before.sha256"])
    need(before.keys()==EDITED and reads.ledger(before)==meta["before.sha256"], "Wrong original files")
    after = {k:launch[k] for k in EDITED}
    need(all(before[k]!=after[k] for k in EDITED) and reads.ledger(after)==meta["after.sha256"], "Wrong edits")
    parent = launch|before
    need(len(parent) in (354,357) and reads.CSV_FILES.items()<=parent.items() and
         reads.ledger(parent)==meta["parent.sha256"], "Wrong parent")
    need(reads.ledger(launch)==meta["source.sha256"], "Wrong measured sources")
    code = digest(meta["source.sha256"])
    delta = gzip.decompress(meta["release.patch.gz"])
    headers = [s for s in delta.decode().splitlines() if s.startswith("diff --git ")]
    need(headers==[f"diff --git a/{k} b/{k}" for k in sorted(after)], "Unexpected patch targets")
    need(meta["native.log"]==native_log(), "Missing native checks")
    check_build(meta["build.json"],server,code,digest(delta))
    if source:
        reads.snapshot(source.resolve(),pins)
        need(build.receipt(source,code,digest(delta))==meta["build.json"], "Build changed")
    if history:
        verify_history(commit,parent,before,after,delta)
    return dict(base=commit,server=server,source=code,manifest=digest(pins),patch=digest(delta),
                native=digest(meta["native.log"]),build=digest(meta["build.json"]))


def coverage(launch):
    """Each uncached prefill chunk and each nonterminal token uses one graph."""
    events = launch["reads"]
    if launch["arm"]=="mapped":
        need(events==[], "Unexpected reads on mapped control")
        return []
    offset = 0
    hints = []
    for row in launch["rows"]:
        n = row["evaluated"]
        widths = [min(256,n-i) for i in range(0,n,256)] + [1]*(row["generated"]-1)
        need(n>0 and row["generated"]>0 and offset+len(widths)<=len(events), "Missing read record")
        total = 0
        intermediate = (n-1)//256
        for j,(width,line) in enumerate(zip(widths,events[offset:offset+len(widths)],strict=True)):
            m = ROUTE.fullmatch(line)
            need(m, "Route or projection fallback")
            layers,projections,selected,hinted = map(int,m.groups())
            need((layers,projections)==((23,69) if j<intermediate else (24,72)), "Unexpected final-layer crop")
            count,tail = divmod(selected,EXPERT)
            high = 23*min(width*4,32) + (0 if j<intermediate else 4)
            need(not tail and hinted<=selected and layers*4<=count<=high, "Selected bytes")
            total += hinted
        hints.append(total)
        offset += len(widths)
    need(offset==len(events), "Unexpected trailing reads")
    return hints


def intervals(clocks):
    times = clocks["line_ns"]
    end = clocks["whole_ns"]
    need(len(times)==4 and all(type(x) is int for x in (*times,end)) and
         0<times[0]<times[1]<times[2]<times[3]<end, "Invalid line clocks")
    return dict(first=times[0],document=times[1]-times[0],followups=times[3]-times[1],queue=times[3],whole=end)


def paired(launches):
    need(tuple(x["arm"] for x in launches)==ORDER, "Expected four AB BA BA AB pairs")
    need(all(type(x["resident"]) is int and x["resident"]==0 for x in launches), "Warm launch")
    rows = [intervals(x["clocks"]) for x in launches]
    result = {}
    for k in METRICS:
        sides = [{ORDER[i]:rows[i][k], ORDER[i+1]:rows[i+1][k]} for i in range(0,8,2)]
        a,b = ([s[arm] for s in sides] for arm in ARMS)
        ratios = [x/y for x,y in zip(a,b)]
        result[k] = dict(mapped_s=median(a)/1e9,layer_s=median(b)/1e9,wins=sum(x>y for x,y in zip(a,b)),
                         paired=median(ratios),mapped_first=median([ratios[0],ratios[3]]),
                         layer_first=median(ratios[1:3]),ratios=ratios)
    return result


def compare_times(launches,reported):
    expected = paired(launches)
    need(reported.keys()==expected.keys(), "Timing breakdown")
    for key,stats in expected.items():
        actual = reported[key]
        for name,value in stats.items():
            values = [value] if name!="ratios" else value
            found = [actual[name]] if name!="ratios" else actual[name]
            need(len(found)==len(values) and all(isclose(x,y,rel_tol=1e-12) for x,y in zip(values,found)),
                 f"Different {key} {name}")


def inspect(doc):
    launches = doc["launches"]
    s = doc["summary"]
    proof = doc["phase"]=="check"
    token_counts = []
    hints = []
    design = [(arm,mode) for mode in ("recompute","reuse") for arm in ARMS] if proof else [(arm,"reuse") for arm in ORDER]
    need([(x["arm"],x["mode"]) for x in launches]==design,"Wrong reader or prefix mode")
    for launch in launches:
        rows = launch["rows"]
        cached = [r["cached"] for r in rows]
        need(cached==([0,0,256,256] if launch["mode"]=="reuse" else [0]*4), "Unexpected prompt credit")
        need(all(row["prompt_tokens"]==row["evaluated"]+row["cached"] for row in rows), "Prompt accounting")
        counts = [r["generated"] for r in rows]
        need(all(len(r["scores"])==(n if proof else 0) for r,n in zip(rows,counts,strict=True)), "Score rows")
        token_counts.append(counts)
        if values:=coverage(launch):
            hints.append(values)
    need(all(x==token_counts[0] for x in token_counts), "Changed output length")
    if proof:
        n = sum(token_counts[0])
        total = sum(r["prompt_tokens"] for r in launches[0]["rows"])
        need(s["answers"]==["4","2","5","7"] and s["generated"]==n and s["fp32"]==VOCAB*n,
             "Incorrect answers or score count")
        need((s["fresh"],s["reused"],s["cached"])==(total,total-512,[0,0,256,256]), "Prompt totals")
        need(s["graphs"]==len(launches[-1]["reads"]), "Graph total")
    else:
        need(s["pairs"]==4 and s["hints"]==hints and all(row[0]>0 for row in hints), "Paired hints")
        compare_times(launches,s["metrics"])


def name(key,ext):
    return f"oss132-{key}.{ext}"


def replay(raw, pins):
    keys = [k for k in CASES if name(k,"json") in raw]
    need("check" in keys and set(raw)=={name(k,e) for k in keys for e in ("json","log")},
         "Missing proof, transcript or unexpected report")
    records = {}
    for key in keys:
        refs = [raw[name("check","json")]] if key=="time" else []
        doc = reads.validate(raw[name(key,"json")],pins,*refs)
        need(doc["phase"]==key, "Wrong phase")
        need(reads.console(doc)==raw[name(key,"log")], "Console mismatch "+key)
        inspect(doc)
        records[key] = dict(originals={name(key,e):digest(raw[name(key,e)]) for e in ("json","log")},
                            summary=doc["summary"])
    return records


def report(records):
    s = records["check"]["summary"]
    lines = ["# Selected expert reads for a GPT-OSS 20B queue","",
             "[Method](README.md) · [Build](build.json) · [Statistics](captures.json) · [Native checks](native.log)","",
             "[Score check](raw/oss132-check.json.gz) · [Log](raw/oss132-check.log.gz)","",
             f"All four settings produced the same final answers ({', '.join(s['answers'])}). "
             f"The full vocabulary hashes matched across {s['generated']} sampled decisions, "
             f"covering {s['fp32']:,} FP32 scores per setting. The template date was {s['date']}. "
             + (f"Of these, {s['historical']} decisions also matched the [historical check](../integrated/summary.md)."
                if s["historical"] else "No prompts had an identical history in the [earlier check](../integrated/summary.md)."),"",
             f"Prefix reuse reduced prompt evaluation from {s['fresh']:,} to {s['reused']:,} tokens. "
             "The first two questions received no credit. The next two reused 256 tokens each. "
             f"With reuse enabled, the tuned reader covered all {s['graphs']} graphs.",""]
    if "time" in records:
        t = records["time"]["summary"]
        lines.extend(["## Four cold pairs","",
                      "[Original timings](raw/oss132-time.json.gz) · [Log](raw/oss132-time.log.gz)","",
                      "Both settings reuse prompt blocks. A uses ordinary mapped weights and B adds the "
                      "selected expert reader. Times are independent medians in seconds. "
                      "Ratios above one favor B. AB and BA split median paired ratios by order. "
                      "The first answer includes server startup. The directory and follow-up rows show additional "
                      "time after the preceding answer. Last line covers all four answers from launch.","",
                      "| Interval | A s | B s | Median paired A/B | B wins | AB | BA |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for k,label in METRICS.items():
            a = t["metrics"][k]
            lines.append(f"| {label} | {a['mapped_s']:.3f} | {a['layer_s']:.3f} | {a['paired']:.3f}× | "
                         f"{a['wins']}/4 | {a['mapped_first']:.3f}× | {a['layer_first']:.3f}× |")
        q = t["metrics"]["whole"]
        lines.extend(["","In launch order the whole queue ratios were "+", ".join(f"{v:.3f}×" for v in q["ratios"])+".",
                      "The median hinted payload per question was "+
                      ", ".join(f"{median(v)/2**20:,.1f}" for v in zip(*t["hints"],strict=True))+
                      " MiB in input order. Hints measure requested payload and cannot establish physical reads.",""])
    return "\n".join(lines).encode()


archive.name,archive.manifest,archive.replay,archive.report = name,manifest,replay,report


def main(argv=None,folder=HERE):
    argv = sys.argv[1:] if argv is None else argv
    archive.main(["--link" if k=="--base" else k for k in argv],folder)


if __name__=="__main__":
    main()
