"""Replay the GPT-OSS recent-route controls. A closed opportunity gate is a complete result."""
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
if not (HERE/"recent.py").is_file():
    sys.path[:0] = [str(HERE.parent/k) for k in ("proof","concept")]
import build
import native
import recent as r
from recent import digest,need,eq

BASE = r.ROOT/"results/desktop/batching/prefix-blocks/dense/partial"
archive = ModuleType("recent_archive")
archive.__file__ = str(BASE/"collect.py")
with patch.dict(sys.modules,{"partial":r}):
    helper = Path(archive.__file__).read_bytes()
    need(digest(helper)=="6f3b3fb15239b1e72d380ee24b48049ed9c7d110421c4441fe8b044279a3ee5d",
         "Archive helper changed")
    exec(compile(helper,archive.__file__,"exec"),archive.__dict__)

archive.HERE = HERE if (HERE/"patch.py").is_file() else HERE.parent/"concept"
archive.INPUTS = dict(pins="launch.sha256",parent="parent.sha256",code="source.sha256",
                      before="before.sha256",after="after.sha256",patch="release.patch.gz",
                      link="base.txt",native="native.log",build="build.json")
archive.TOOLS = ("README.md","collect.py","test_collect.py","recent.py","test_recent.py",
                 "build.py","patch.py","raw_recent.hpp","native.py","fixture.cpp")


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
        eq(record["includes"],build.HEADERS,"Changed header inputs")
        cmd = record["command"].split()
        need(all(flag in cmd for flag in ("-O3","-DNDEBUG","-c","-o")) and "$ROOT" in record["command"] and
             not any(k.startswith(("-mavx512","-march=native","-DLLMCPU_TEST_AVX2_ONLY")) for k in cmd),
             "Unexpected compiler options")
        need(record["source"]==(generated[name] if name.startswith("desktop-") else files["src/desktop/"+name]),
             "Unexpected compiled source "+name)
        hashes.append(record["object"])
    need(all(re.fullmatch("[a-f0-9]{64}",h) for h in hashes),"Malformed object or source hash")


def expected_native():
    masks,h = native.inputs(r.ROOT/native.DEFAULT)
    need(h=="5dc326fd0eae39c67e59acdfbc8c1516b076d5332b51b5dcf285ab14b2732ad4","Body of original route report")
    rows = ["Route report SHA-256 "+h,"Disabled combinations 12"]
    for offset in (0,32,2048,4095):
        total,covered,windows,candidates = native.measure(masks,offset)
        rows.append(f"skew {offset} synthetic hot payload {covered}/{total}, windows {candidates}/{windows}")
    return "".join("\n".join(rows+[f"PASS {mode} historical masks with simulated residency",""])
                   for mode in ("optimized","UBSan")).encode()


def manifest(meta,_link,source=None,history=False):
    need(re.fullmatch(b"[0-9a-f]{64}\n",meta["base.txt"]),"Expected a public base")
    base = meta["base.txt"].decode().strip()
    pins = meta["launch.sha256"]
    ids = r.identity(pins).copy()
    files = r.table(pins)
    parent,code,before,after = (r.table(meta[k+".sha256"]) for k in ("parent","source","before","after"))
    same = r.ROOT/"results/desktop/batching/eight/gaps/command/source.sha256"
    need(len(parent)==357 and meta["parent.sha256"]==same.read_bytes(),"Different 357-file server base")
    need(ids.pop("base")==digest(meta["parent.sha256"]),"Controller parent mismatch")
    need(files==code|{r.BINARY:ids["server"],r.DRIVER:ids["driver"]} and digest(meta["source.sha256"])==ids["source"]
         and parent|after==code and set(code)-set(parent)=={r.ADDED} and set(after)==r.CHANGED
         and all(parent.get(k)!=v for k,v in after.items()),"Four changed files required")
    eq(before,{k:parent[k] for k in r.CHANGED-{r.ADDED}},"Original file digests")
    need(digest((archive.HERE/"raw_recent.hpp").read_bytes())==after[r.ADDED],"Different recent-route test")
    delta = gzip.decompress(meta["release.patch.gz"])
    headers = [s for s in delta.decode().splitlines() if s.startswith("diff --git ")]
    eq(headers,[f"diff --git a/{k} b/{k}" for k in sorted(r.CHANGED)],"Unexpected patch targets")
    need(meta["native.log"]==expected_native(),"Native tests")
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


INTERVALS = {"first_graph":(0,1),"decode":(1,8),"repeat_first_graph":(8,9),"repeat_decode":(9,16),"repeat":(8,16)}


def independent(row):
    arm = row["arm"]
    demand,recent = [[line for line in row["events"] if line.startswith("llmcpu raw GGUF "+kind+" ")]
                     for kind in ("demand","recent")]
    need(len(demand)==16 and len(recent)==(0 if arm=="layer" else 16),"Singleton graph count")
    advice = []
    for line in demand:
        values = [int(x) for x in line.split()[5::2]]
        need(len(values)==5 and values[:3]==[24,72,1269043200] and values[4]==0,"Selected graph work")
        advice.append(values[3])
    keys = "follow keep runs windows candidates skip missed candidate_bytes missed_bytes".split()
    values = []
    for i,line in enumerate(recent):
        fields = line.split()[4:]
        stats = dict(zip(fields[::2],map(int,fields[1::2]),strict=True))
        mode,layers = stats.pop("mode"),stats.pop("layers")
        need(mode==(1 if arm=="observe" else 2) and layers==24 and set(stats)==set(keys),"Recent trace")
        # A run of k experts contributes 2k+1 windows, including the partial
        # window at the end, for any base-page alignment and k from 1 to 4.
        count,rem = divmod(stats["candidate_bytes"],4406400)
        need(not rem and stats["candidates"]==2*count+stats["runs"] and
             648<=stats["windows"]<=864 and stats["candidates"]<=stats["windows"] and
             stats["runs"]%3==0 and stats["runs"]<=count<=4*stats["runs"],"Run lengths or windows")
        need(stats["skip"]==(stats["candidates"] if arm=="active" else 0) and
             (not stats["candidates"] or stats["follow"]) and (i%8 or not stats["follow"]),
             "Unexpected recent history or bypass")
        need(stats["missed"]<=stats["candidates"] and stats["missed_bytes"]<=advice[i] and
             (arm=="observe" or not stats["missed"]),"Incorrect observer misses")
        values.append(stats)
    for stage,(start,end) in INTERVALS.items():
        items = values[start:end]
        totals = {k:sum(item[k] for item in items) for k in keys}
        totals.update(steps=sum(item["candidates"]>0 for item in items),graphs=end-start,
                      routes=24*(end-start),hints=sum(advice[start:end]))
        eq(row["coverage"][stage],totals,"Different "+stage+" totals")
    return row["coverage"]["repeat_decode"]


METRICS = {"repeat_decode_s":"Repeat, tokens 1 to 8","first_decode_s":"First, tokens 1 to 8",
           "launch_ttft_s":"Launch to first token","launch_wall_s":"Launch to completion",
           "first_wall_s":"First request","repeat_wall_s":"Repeat request"}


def audit_metrics(doc):
    rows = doc["launches"]
    counts = [independent(row) for row in rows]
    reported = doc["summary"]
    if doc["phase"]=="check":
        eq([row["arm"] for row in rows],["layer","observe","active"],"Proof order")
        passes = all(s["candidate_bytes"]>=1269043200 and s["steps"]>=3 for s in counts[1:])
        passed = passes and not counts[1]["missed"] and counts[2]["skip"]>0
        eq(reported["gate_open"],passed,"Gate mismatch")
        eq(reported["coverage"],{x["arm"]:x["coverage"] for x in rows},"Proof coverage")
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
    eq(reported["active_coverage"],[row["coverage"] for row in rows if row["arm"]=="active"],
       "Dropped timing observations")
    for key in ("launch_read_bytes","launch_major_faults","repeat_read_bytes","repeat_major_faults"):
        scope,field = key.split("_",1)
        eq(reported[key],{arm:median(x["costs"][scope][field] for x in rows if x["arm"]==arm)
                          for arm in ("layer","active")},"Process counters "+key)


def name(k,ext):
    return f"recent151-{k}.{ext}"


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
    lines = ["# GPT-OSS 20B and consecutive expert selections","",
             "[Method](README.md) · [Statistics](captures.json) · [Build](build.json) · [Native controls](native.log)","",
             "[Scored launches](raw/recent151-check.json.gz) · [Console](raw/recent151-check.log.gz)","",
             "All three modes matched the historical input and output ID hashes. Each mode matched all "
             "3,217,408 FP32 vocabulary scores across two eight-token responses. The first request began "
             "with the model file outside the Linux page cache. The same server then repeated it without "
             "prompt reuse or another eviction.","",
             "Observe checks every candidate and counts a miss when a window needed advice. Active skips "
             "those checks, so its misses are unknown. The layer control checks every window without "
             "tracking candidates.","",
             "| Mode | Interval | Steps with candidates | Candidate windows / all | Candidate MiB | Skipped checks | Observer misses | Hinted MiB |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for arm in ("layer","observe","active"):
        for stage,label in (("first_graph","First token"),("decode","First decode"),
                            ("repeat_first_graph","Repeat first token"),("repeat_decode","Repeat decode")):
            c = checked["coverage"][arm][stage]
            possible = f"{c['steps']}/{c['graphs']} | {c['candidates']:,}/{c['windows']:,} | {c['candidate_bytes']/2**20:,.1f}"
            misses = str(c["missed"]) if arm=="observe" else "—"
            if arm=="layer":
                possible = "— | — | —"
            lines.append(f"| {arm} | {label} | {possible} | {c['skip']:,} | {misses} | {c['hints']/2**20:,.1f} |")
    lines.extend(["","Timing requires at least 1,269,043,200 candidate bytes spread over at least three of the "
                  "seven repeat decode steps in both observe and active. Observe must see no missed candidate "
                  "on that request. Active must bypass at least one check. The candidate volume counts selected "
                  "expert bytes, without page padding. Hint payloads do not measure storage traffic.",""])
    if not checked["gate_open"]:
        lines.append("**The gate stayed closed.** The fixed workload did not meet the threshold. "
                     "No timings were collected.")
    elif "time" not in records:
        lines.append("**The gate opened.** The score checks establish eligibility. Timings are pending.")
    else:
        stats = records["time"]["summary"]
        skipped = ", ".join(str(c["repeat_decode"]["skip"]) for c in stats["active_coverage"])
        lines.extend(["**The gate opened.** All six timing pairs count. Repeat decode skipped "+skipped+
                      " residency checks in the six active launches, in order.","",
                      "[Paired timings](raw/recent151-time.json.gz) · [Console](raw/recent151-time.log.gz)","",
                      "A uses ordinary layer reads. B uses recent selections. Times are independent medians "
                      "in seconds. Ratios divide A by B, so values above one favor B. The primary interval "
                      "runs from receipt of the first token through receipt of the eighth on the repeat request.","",
                      "| Interval | A s | B s | Paired median | B wins | A first | B first | Combined |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for key,label in METRICS.items():
            t = stats[key]
            lines.append(f"| {label} | {t['layer']:.3f} | {t['active']:.3f} | {t['paired']:.3f}× | "
                         f"{t['wins']}/6 | {t['layer_first']:.3f}× | {t['active_first']:.3f}× | "
                         f"{t['combined']:.3f}× |")
        pairs = ", ".join(f"{x:.3f}×" for x in stats["repeat_decode_s"]["ratios"])
        lines.extend(["","Repeat decode ratios in pair order were "+pairs+".","",
                      "| Median process counters | A | B |","| --- | ---: | ---: |"])
        for key,label in (("launch_read_bytes","Launch to first completion, MiB read"),
                          ("launch_major_faults","Launch to first completion, major faults"),
                          ("repeat_read_bytes","Repeat, MiB read"),
                          ("repeat_major_faults","Repeat, major faults")):
            scale = 2**20 if key.endswith("bytes") else 1
            lines.append(f"| {label} | {stats[key]['layer']/scale:.1f} | {stats[key]['active']/scale:.1f} |")
        lines.extend(["","The process counters include other files read by the server. Host storage caches can "
                      "remain warm. These samples cover one raw input and one Linux machine."])
    return ("\n".join(lines)+"\n").encode()

archive.manifest,archive.name,archive.report,archive.replay = manifest,name,report,replay


def closed(folder,argv):
    if (folder/"SHA256SUMS").exists():
        pins = (folder/"launch.sha256").read_bytes()
        body = gzip.decompress((folder/"raw/recent151-check.json.gz").read_bytes())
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
