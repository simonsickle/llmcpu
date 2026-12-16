"""Audit mixed-residency captures. A closed opportunity gate is a complete result."""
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
if not (HERE/"ready.py").is_file():
    sys.path[:0] = [str(HERE.parent/k) for k in ("proof","ready")]
import build
import native
import ready as r
from ready import digest,need,eq

BASE = r.ROOT/"results/desktop/batching/prefix-blocks/dense/partial"
archive = ModuleType("ready_archive")
archive.__file__ = str(BASE/"collect.py")
with patch.dict(sys.modules,{"partial":r}):
    helper = Path(archive.__file__).read_bytes()
    need(digest(helper)=="6f3b3fb15239b1e72d380ee24b48049ed9c7d110421c4441fe8b044279a3ee5d",
         "Archive helper changed")
    exec(compile(helper,archive.__file__,"exec"),archive.__dict__)

archive.HERE = HERE if (HERE/"patch.py").is_file() else HERE.parent/"ready"
archive.INPUTS = dict(pins="launch.sha256",parent="parent.sha256",code="source.sha256",
                      before="before.sha256",after="after.sha256",patch="release.patch.gz",
                      link="base.txt",native="native.log",build="build.json")
archive.TOOLS = ("README.md","collect.py","test_collect.py","ready.py","test_ready.py",
                 "build.py","patch.py","raw_ready.hpp","native.py","check.cpp")


def check_build(raw,files,source,delta):
    info = json.loads(raw)
    need(raw==build.encode(info) and info["options"]==build.OPTIONS and info["server"]==files[r.BINARY]
         and info["source"]==source and info["patch"]==delta,"Changed build")
    need(set(info["tools"])=={"cc","c++","cmake","ninja"} and all(info["tools"].values()),"Build tools")
    generated = info["generated"]
    need({"desktop-context.cpp","desktop-matmul.c","desktop-ops.cpp","desktop-server.cpp"}<=generated.keys()
         and set(info["units"])==build.UNITS,"Incomplete build")
    hashes = [info["database"],*generated.values()]
    for name,record in info["units"].items():
        cmd = record["command"].split()
        need(all(flag in cmd for flag in ("-O3","-DNDEBUG","-c","-o")) and "$ROOT" in record["command"] and
             not any(k.startswith(("-mavx512","-march=native","-DLLMCPU_TEST_AVX2_ONLY")) for k in cmd),
             "Unexpected compiler options")
        need(record["source"]==(generated[name] if name.startswith("desktop-") else files["src/desktop/"+name]),
             "Unexpected compiled source "+name)
        hashes.append(record["object"])
    need(all(re.fullmatch("[a-f0-9]{64}",h) for h in hashes),"Malformed object or source hash")


def manifest(meta,_link,source=None,history=False):
    need(re.fullmatch(b"[0-9a-f]{64}\n",meta["base.txt"]),"Expected a public base")
    base = meta["base.txt"].decode().strip()
    pins = meta["launch.sha256"]
    ids = r.identity(pins)
    files = r.table(pins)
    parent,code,before,after = (r.table(meta[k+".sha256"]) for k in ("parent","source","before","after"))
    need(len(parent) in (354,357) and r.CSV_FILES.items()<=parent.items(),"Unexpected base sources")
    need(files==code|{r.BINARY:ids["server"],r.DRIVER:ids["driver"]} and digest(meta["source.sha256"])==ids["source"]
         and parent|after==code and set(code)-set(parent)=={r.ADDED} and set(after)==r.CHANGED
         and all(parent.get(k)!=v for k,v in after.items()),"Six changed files required")
    eq(before,{k:parent[k] for k in r.CHANGED-{r.ADDED}},"Original file digests")
    need(digest((archive.HERE/"raw_ready.hpp").read_bytes())==after[r.ADDED],"Different classifier")
    delta = gzip.decompress(meta["release.patch.gz"])
    headers = [s for s in delta.decode().splitlines() if s.startswith("diff --git ")]
    eq(headers,[f"diff --git a/{k} b/{k}" for k in sorted(r.CHANGED)],"Unexpected patch targets")
    need(meta["native.log"]==native.expected(),"Native tests")
    check_build(meta["build.json"],files,ids["source"],digest(delta))
    if source:
        r.snapshot(source.resolve(),pins)
        need(build.receipt(source,ids["source"],digest(delta))==meta["build.json"],"Changed build")
    if history:
        data = sp.check_output(["git","archive",base,"src","scripts","tests","examples","Makefile","llmcpu.ps1"],
                               cwd=r.ROOT)
        with tarfile.open(fileobj=BytesIO(data)) as tree:
            original = {p.name:digest(tree.extractfile(p).read()) for p in tree if p.isfile()}
        need(parent==original,"Different historical source")
        archive.replay_patch(base,before,after,delta)
    return dict(base=base,patch=digest(delta),build=digest(meta["build.json"]),native=digest(meta["native.log"]),
                parent=digest(meta["parent.sha256"]),**ids)


def independent(row):
    # Derive the opportunity count and work volume without using the driver's
    # window or coverage routines.
    arm = row["arm"]
    events = row["events"]
    groups = [[line for line in events if line.startswith("llmcpu raw GGUF "+kind)] for kind in ("ready","demand")]
    ready,demand = groups
    need(len(demand)==16 and len(ready)==(0 if arm=="layer" else 16),"Singleton graph count")
    decoded,advice = [],[]
    for line in demand:
        values = [int(x) for x in line.split()[5::2]]
        need(values[:3]==[24,72,1269043200] and values[4]==0,"Selected graph work")
        advice.append(values[3])
    for line in ready:
        mode,total,warm,cold,mixed,experts,changed,failed = map(int,line.split()[5::2])
        need(total==warm+cold+mixed==24 and mode==(1 if arm=="observe" else 2)
             and not failed and changed==(mixed if arm=="active" else 0)
             and warm*4+mixed<=experts<=96-4*cold-mixed,"Mixed classification")
        decoded.append((warm,cold,mixed,experts,changed))
    for interval,start,end in (("first_graph",0,1),("decode",1,8),("repeat",8,16)):
        totals = decoded[start:end]
        stats = {key:sum(t[i] for t in totals)
                 for i,key in enumerate(("warm","cold","mixed","ready_experts","reordered"))}
        stats.update(steps=sum(t[2]!=0 for t in totals),routes=24*len(totals),hints=sum(advice[start:end]))
        eq(row["coverage"][interval],stats,"Different "+interval+" accounting")
    return sum(x[2] for x in decoded[1:8]),sum(x[2]!=0 for x in decoded[1:8])


METRICS = {"first_decode_s":"First, tokens 1 to 8","repeat_decode_s":"Repeat, tokens 1 to 8",
           "launch_ttft_s":"Launch to first token","launch_wall_s":"Launch to completion",
           "first_wall_s":"First request","repeat_wall_s":"Repeat request"}


def audit_metrics(doc):
    rows = doc["launches"]
    counts = [independent(row) for row in rows]
    reported = doc["summary"]
    if doc["phase"]=="check":
        eq([row["arm"] for row in rows],["layer","observe","active"],"Proof order")
        eq(reported["gate_open"],all(m>=24 and s>=3 for m,s in counts[1:]),"Gate mismatch")
        need(reported["fp32_per_arm"]==3_217_408 and
             all(row["scores"]==rows[0]["rows"][0]["scores"] for x in rows for row in x["rows"]),"FP32 parity")
        return
    need(len(rows)==12,"Six launch pairs")
    eq([x["arm"] for x in rows],["layer" if k=="A" else "active" for k in "ABBABAABABBA"],"Launch order")
    def value(x,key):
        part,measure = key.split("_",1)
        if measure=="decode_s":
            times = x["rows"][int(part=="repeat")]["arrival_s"]
            return times[-1]-times[0]
        return x["costs"][part][measure]

    for key in METRICS:
        groups = [{row["arm"]:value(row,key) for row in rows[i:i+2]} for i in range(0,12,2)]
        a,b = [[d[k] for d in groups] for k in ("layer","active")]
        ratios = [i/j for i,j in zip(a,b)]
        eq(reported[key],dict(layer=median(a),active=median(b),paired=median(ratios),ratios=ratios,
                              combined=sum(a)/sum(b),wins=sum(i<j for i,j in zip(b,a)),
                              layer_first=median(ratios[k] for k in (0,3,4)),
                              active_first=median(ratios[k] for k in (1,2,5))),"Paired metrics "+key)
    eq(reported["mixed"]["decode"],[m for (m,_),row in zip(counts,rows) if row["arm"]=="active"],
       "Dropped timing observations")


def name(k,ext):
    return f"ready138-{k}.{ext}"


def replay(raw,pins):
    cases = [k for k in r.PHASES if name(k,"json") in raw]
    need("check" in cases and set(raw)=={name(k,e) for k in cases for e in ("json","log")},"Missing proof or pair")
    records = {}
    for k in cases:
        body,transcript = raw[name(k,"json")],raw[name(k,"log")]
        doc = r.validate(body,pins,raw[name("check","json")] if k=="time" else None)
        need(doc["phase"]==k and r.console(doc)==transcript,"Different transcript")
        audit_metrics(doc)
        records[k] = dict(summary=doc["summary"],json_sha256=digest(body),log_sha256=digest(transcript))
    return records


def report(records):
    checked = records["check"]["summary"]
    lines = ["# GPT-OSS 20B and mixed-residency scheduling","",
             "[Method](README.md) · [Statistics](captures.json) · [Build](build.json) · [Source hashes](launch.sha256)","",
             "[Scored runs](raw/ready138-check.json.gz) · [Console](raw/ready138-check.log.gz)","",
             "Three settings matched the historical input and output ID hashes on both requests. "
             "Every setting produced the same 3,217,408 FP32 scores across the two eight-token responses. "
             "The ordinary reader reports selected bytes and hints only. The other two also classify "
             "the selected weights before the first projection in each layer.","",
             "| Mode | Stage | Routes | All warm | None ready | Mixed | Steps with a mix | Reordered | Ready experts |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for arm in ("observe","active"):
        for stage,label in (("first_graph","First token"),("decode","First request, decode"),("repeat","Repeat, all tokens")):
            c = checked["coverage"][arm][stage]
            lines.append(f"| {arm} | {label} | {c['routes']} | {c['warm']} | {c['cold']} | {c['mixed']} | "
                         f"{c['steps']} | {c['reordered']} | {c['ready_experts']} |")
    lines.extend(["","Each route selects four experts. The first request has seven decode steps after its first token. "
                  "The timing gate requires at least 24 mixed layer selections out of 168 and at least three steps with "
                  "a mix in **each** instrumented run. Neither the first token nor the repeat counts toward the gate.",""])
    if not checked["gate_open"]:
        lines.append("**The gate stayed closed.** This workload did not meet the predeclared threshold. "
                     "No timing comparison was run.")
    elif "time" not in records:
        lines.append("**The gate opened.** The score checks establish eligibility. Timing results are pending.")
    else:
        stats = records["time"]["summary"]
        mixed = ", ".join(map(str,stats["mixed"]["decode"]))
        lines.extend(["**The gate opened.** All six fresh pairs count. The active runs had "+mixed+
                      " mixed decode routes in launch order.","",
                      "[Paired timings](raw/ready138-time.json.gz) · [Console](raw/ready138-time.log.gz)","",
                      "A uses the ordinary current-layer reader. B uses the active schedule. Times are separate medians "
                      "in seconds. Ratios divide A by B. Above one favors B. The primary interval runs from receipt "
                      "of the first token through receipt of the eighth on the first request.","",
                      "| Interval | A s | B s | Paired median | B wins | A first | B first | Combined |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for key,label in METRICS.items():
            t = stats[key]
            lines.append(f"| {label} | {t['layer']:.3f} | {t['active']:.3f} | {t['paired']:.3f}× | "
                         f"{t['wins']}/6 | {t['layer_first']:.3f}× | {t['active_first']:.3f}× | "
                         f"{t['combined']:.3f}× |")
        pairs = ", ".join(f"{x:.3f}×" for x in stats["first_decode_s"]["ratios"])
        lines.extend(["","First-request decode ratios in pair order were "+pairs+".","",
                      "| Median process counters | A | B |","| --- | ---: | ---: |"])
        for key,label in (("launch_read_bytes","First completion, MiB read"),
                          ("launch_major_faults","First completion, major faults"),
                          ("repeat_read_bytes","Repeat, MiB read")):
            scale = 2**20 if key.endswith("bytes") else 1
            lines.append(f"| {label} | {stats[key]['layer']/scale:.1f} | {stats[key]['active']/scale:.1f} |")
        lines.extend(["","The read counters include other server files. Host storage caches can remain warm. "
                      "These small samples cover one raw input and one Linux machine."])
    return ("\n".join(lines)+"\n").encode()


archive.manifest,archive.name,archive.report,archive.replay = manifest,name,report,replay


def closed(folder,argv):
    if (folder/"SHA256SUMS").exists():
        pins = (folder/"launch.sha256").read_bytes()
        body = gzip.decompress((folder/"raw/ready138-check.json.gz").read_bytes())
    elif "--add" in argv and "--pins" in argv:
        pins = Path(argv[argv.index("--pins")+1]).read_bytes()
        inputs = [Path(x) for x in argv if Path(x).name==name("check","json")]
        if not inputs:
            return False
        body = inputs[0].read_bytes()
    else:
        return False
    return not r.validate(body,pins)["summary"]["gate_open"]


def main(argv=None,folder=HERE):
    args = sys.argv[1:] if argv is None else argv
    archive.CASES = ("check",) if closed(folder,args) else r.PHASES
    archive.main(args,folder)


if __name__=="__main__":
    main()
