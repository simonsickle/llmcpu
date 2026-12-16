"""Verify the four forecast settings and replay score traces and complete command times."""
import gzip
from io import BytesIO
from itertools import combinations
import json
import math
from pathlib import Path
import re
from statistics import median
import subprocess as sp
import sys
import tarfile
from types import ModuleType
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
if not (HERE/"large.py").is_file():
    sys.path[:0] = [str(HERE.parent/k) for k in ("proof","schema")]
import build
import native
import large as r
from large import digest, need

BASE = "c6d870b4661b2c16d3dd7d271c6706d3c571c0c2e8e781422d0fa4a59716ebf7"
PARENT = "b14b7d3e34a76d75e279a0f4c768c040dec088963651501c130107a5ff130709"
EDITED = {build.HEADER,"scripts/local.py","tests/test_desktop.py"}
ROOT = next(p for p in HERE.parents if (p/"results/desktop/grammar-qwen/forecast/serve/schema_protocol.py").is_file())
DENSE = ROOT/"results/desktop/batching/prefix-blocks"
TOOLS = ("README.md","collect.py","test_collect.py","build.py","native.py","patch.py","large.py","test_large.py")
PHASES = ("check","avx2","time")
ARMS = {"direct":"Direct","schema":"Schema 15","medium":"Early 31","both":"Early 63"}
ORDER = (("direct","schema","both","medium"),("schema","medium","direct","both"),
         ("medium","both","schema","direct"),("both","direct","medium","schema"))
METRICS = {"command_ms":"Process exit","first_ms":"First byte","request_ms":"Chat request",
           "gap_ms":"Longest chunk gap"}

# Reuse the earlier append-only archive implementation, including byte-for-byte
# replay and both original and generated patches in history mode.
archive = ModuleType("large_archive")
archive.__file__ = str(DENSE/"dense/partial/collect.py")
with patch.dict(sys.modules,{"partial":r}):
    helper = Path(archive.__file__).read_bytes()
    need(digest(helper)=="6f3b3fb15239b1e72d380ee24b48049ed9c7d110421c4441fe8b044279a3ee5d",
         "Archive writer changed")
    exec(compile(helper,archive.__file__,"exec"),archive.__dict__)

archive.HERE = HERE if (HERE/"patch.py").is_file() else HERE.parent/"schema"
archive.INPUTS = dict(pins="launch.sha256",parent="parent.sha256",code="source.sha256",
                      before="before.sha256",after="after.sha256",patch="release.patch.gz",
                      link="base.txt",native="native.log",build="build.json")
archive.TOOLS = TOOLS
archive.CASES = PHASES


def check_build(raw,files,source,delta):
    info = json.loads(raw)
    need(set(info)=={"options","tools","units","database","server","generated","source","patch"}
         and raw==build.encode(info) and info["options"]==build.OPTIONS and info["server"]==files[r.BINARY]
         and info["source"]==source and info["patch"]==delta,"Changed build")
    need(set(info["tools"])=={"cc","c++","cmake","ninja"} and all(info["tools"].values()),"Build tools")
    generated = info["generated"]
    need({"desktop-model.cpp","desktop-speculative.cpp","desktop-server.cpp","desktop-context.cpp"}<=generated.keys()
         and set(info["units"])==set(build.UNITS),"Incomplete build")
    hashes = [info["database"],*generated.values()]
    for name,record in info["units"].items():
        cmd = record["command"].split()
        path = "src/desktop/" if name=="suffix.cpp" else "build/linux/"
        deps = ["$ROOT/"+path+name]
        if name!="desktop-model.cpp":
            deps.append("$ROOT/"+build.HEADER)
        need(record["inputs"]==deps and all(k in cmd for k in ("-O3","-DNDEBUG","-c","-o")) and
             "$ROOT" in record["command"] and
             not any(k.startswith(("-mavx512","-march=native","-DLLMCPU_TEST_AVX2_ONLY")) for k in cmd),
             "Wrong dependencies or build flags for "+name)
        need(record["source"]==(files[path+name] if name=="suffix.cpp" else generated[name]),
             "Unexpected compiled source "+name)
        hashes.append(record["object"])
    need(all(re.fullmatch("[a-f0-9]{64}",h) for h in hashes),"Malformed object digest")


def manifest(meta,_link,source=None,history=False):
    need(meta["base.txt"]==(BASE+"\n").encode(),"Wrong parent commit")
    anchor = (DENSE/"gpt-oss/layer-queue/source.sha256").read_bytes()
    need(meta["parent.sha256"]==anchor and digest(anchor)==PARENT,"Wrong parent sources")
    pins = meta["launch.sha256"]
    ids = r.identity(pins)
    files = r.table(pins)
    parent,code,before,after = (r.table(meta[k+".sha256"]) for k in ("parent","source","before","after"))
    need(len(parent)==357 and len(code)==357 and set(after)==EDITED and parent|after==code and
         before=={k:parent[k] for k in EDITED} and all(before[k]!=v for k,v in after.items()),
         "Expected the two launcher files and one native forecast header")
    need(files==code|{r.BINARY:ids["server"],r.DRIVER:ids["driver"]}
         and ids["source"]==digest(meta["source.sha256"]) and ids["launch"]==digest(pins),
         "Different source, server or driver")
    delta = gzip.decompress(meta["release.patch.gz"])
    headers = [s for s in delta.decode().splitlines() if s.startswith("diff --git ")]
    need(headers==[f"diff --git a/{k} b/{k}" for k in sorted(EDITED)],"Different patch targets")
    need(meta["native.log"]==native.expected(),"Native checks")
    check_build(meta["build.json"],files,ids["source"],digest(delta))
    if source:
        r.snapshot(source.resolve(),pins)
        need(build.receipt(source,ids["source"],digest(delta))==meta["build.json"],"Different build")
    if history:
        raw = sp.check_output(["git","archive",BASE,"src","scripts","tests","examples","Makefile","llmcpu.ps1"],
                              cwd=ROOT)
        with tarfile.open(fileobj=BytesIO(raw)) as tree:
            original = {p.name:digest(tree.extractfile(p).read()) for p in tree if p.isfile()}
        need(parent==original,"Different source at measured revision")
        archive.replay_patch(BASE,before,after,delta)
    return dict(base=BASE,parent=PARENT,patch=digest(delta),build=digest(meta["build.json"]),
                native=digest(meta["native.log"]),**ids)


def score_rows(run):
    """Read the scored prefix of each verification graph from the delivery order."""
    graphs = []
    for line in run["events"]:
        if line.startswith("llmcpu slots view "):
            graphs.append([[],[]])
        elif line.startswith("llmcpu slots scores "):
            need(graphs and line.split()[-2]=="151936","Missing graph or vocabulary")
            graphs[-1][0].append(line.split()[-1])
        elif line.startswith("llmcpu delivered "):
            need(graphs,"Token without graph")
            graphs[-1][1].append(int(line.split()[-1]))
    tokens,committed = [],[]
    for scores,ids in graphs:
        need(len(scores)>=len(ids) and bool(ids)==bool(scores),"Missing committed row")
        tokens.extend(ids)
        committed.extend(scores[:len(ids)])
    at = 0
    by_case = {}
    for row in run["rows"]:
        n = row["timings"]["predicted_n"]
        key = row["case"]
        need(n>0 and at+n<=len(tokens),"Too few token IDs")
        identity = dict(prompt=row["prompt"],output=tokens[at:at+n],text=row["text"],stop=row["finish"])
        pair = [identity,committed[at:at+n]]
        need(key not in by_case or by_case[key]==pair,"Reset changed scores")
        by_case[key] = pair
        at += n
    need(at==len(tokens)==len(committed),"Trailing token IDs")
    return by_case


def diagnostics(doc):
    rounds = doc["rounds"]
    need(len(rounds)==1 and set(rounds[0]["runs"])==set(ARMS),"Incomplete diagnostic")
    summary = doc["summary"]
    runs = rounds[0]["runs"]
    direct = score_rows(runs["direct"])
    need(set(direct)=={"plain","list","reverse","clipped"},"Different diagnostic cases")
    for arm in ARMS:
        run = runs[arm]
        need(direct==score_rows(run),"Different score digests or answers")
        for row in run["rows"]:
            k,t = row["case"],row["timings"]
            q = summary[k]
            s = q["arms"][arm]
            need(q["prompt"]==len(row["prompt"]) and q["answer"]==t["predicted_n"] and
                 q["fp32_per_arm"]==151936*t["predicted_n"] and q["trajectory"]==digest(r.encode(direct[k])),
                 "Incorrect score count or digest")
            need(s["accepted"]==t.get("draft_n_accepted",0) and s["offered"]==t.get("draft_n",0)
                 and s["offered"]==sum(width-1 for width in s["widths"]),"Incorrect proposal counts")
    need(summary["gate_open"]==r.approved(summary),"Incorrect timing decision")


def intervals(doc):
    """Regroup raw clocks by arm, without consulting the metric table."""
    groups = doc["rounds"]
    need(len(groups)==len(ORDER),"Incomplete rotation")
    samples = {m:{a:[] for a in ARMS} for m in METRICS}
    for order,group in zip(ORDER,groups,strict=True):
        need(list(order)==group["order"] and set(group["runs"])==set(ARMS),"Timing order")
        for arm in order:
            row = group["runs"][arm]
            start,first,end = row["clock_ns"]
            chat = row["report"]["chat"]
            need(0<start<first<=end and row["exit"]==0,"Not a successful command")
            samples["first_ms"][arm].append((first-start)/1e6)
            samples["command_ms"][arm].append((end-start)/1e6)
            samples["request_ms"][arm].append(chat["wall_s"]*1000)
            samples["gap_ms"][arm].append(chat["chunk_gap_max_ms"])
    for key,by_arm in samples.items():
        stats = doc["summary"][key]
        for arm,values in by_arm.items():
            need(all(math.isfinite(v) and v>0 for v in values) and
                 stats["arms"][arm]==dict(samples=values,median_ms=median(values)),"Different durations")
        need(set(stats["arms"])==set(ARMS) and len(stats["pairs"])==6,"All settings and pairs required")
        for a,b in combinations(ARMS,2):
            ratios = [x/y for x,y in zip(by_arm[a],by_arm[b],strict=True)]
            order = [group.index(a)<group.index(b) for group in ORDER]
            split = lambda side: median(x for x,first in zip(ratios,order) if first==side)
            expected = dict(ratios=ratios,paired=median(ratios),wins=sum(x>1 for x in ratios),
                            combined=sum(by_arm[a])/sum(by_arm[b]),a_first=split(True),b_first=split(False))
            need(stats["pairs"][a+"/"+b]==expected,"Different paired statistics")


def name(phase,ext):
    return f"list159-{phase}.{ext}"


def replay(raw,pins):
    keys = [k for k in PHASES if name(k,"json") in raw]
    need(keys and set(raw)=={name(k,e) for k in keys for e in ("json","log")},"Missing or unknown raw file")
    records = {}
    for phase in keys:
        body,log = raw[name(phase,"json")],raw[name(phase,"log")]
        refs = []
        if phase=="time":
            need(set(records)=={"check","avx2"} and all(x["summary"]["gate_open"] for x in records.values()),
                 "Both eligible diagnostic reports required")
            refs = [raw[name(k,"json")] for k in ("check","avx2")]
        doc = r.validate(body,pins,*refs)
        need(doc["phase"]==phase and r.console(doc)==log,"Phase or console mismatch")
        if phase=="time":
            intervals(doc)
        else:
            diagnostics(doc)
        records[phase] = dict(summary=doc["summary"],json_sha256=digest(body),log_sha256=digest(log))
    if "check" in records and "avx2" in records:
        measured = r.gate(pins,raw[name("check","json")],raw[name("avx2","json")])
        need(measured==all(records[k]["summary"]["gate_open"] for k in PHASES[:2]),"Inconsistent gate")
    return records


def report(records):
    out = ["# Qwen3 4B string lists with target verification","",
           "[Method](README.md) · [Build](build.json) · [Raw statistics](captures.json) · [Native tests](native.log)","",
           "Each setting must match the direct command on token IDs, stop reason, text and the vocabulary score "
           "digest at every committed position within its CPU path. The clipped list deliberately stops early.","",
           "| CPU path | Log | Task | Output IDs | Scores per setting | Exact values | Strict format |",
           "| --- | --- | --- | ---: | ---: | --- | --- |"]
    checks = []
    labels = {"plain":"City","list":"24 names","reverse":"Reverse eight","clipped":"Clipped"}
    for phase,cpu in (("check","AVX-512"),("avx2","AVX2")):
        if phase not in records:
            continue
        summary = records[phase]["summary"]
        checks.append((cpu,summary))
        for key,label in labels.items():
            q = summary[key]
            out.append(f"| [{cpu}](raw/{name(phase,'json')}.gz) | [Log](raw/{name(phase,'log')}.gz) | "
                       f"{label} | {q['answer']} | {q['fp32_per_arm']:,} | "
                       f"{'Yes' if q['values'] else 'No'} | {'Yes' if q['strict'] else 'No'} |")
    out += ["","The following counts cover the 24-name list. Early and wide columns count accepted tokens "
            "from those predictions. The target also evaluates one extra position per batch.","",
            "| CPU path | Setting | Accepted | Offered | Early | Wide | Largest verified batch |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for cpu,summary in checks:
        for arm,label in ARMS.items():
            s = summary["list"]["arms"][arm]
            out.append(f"| {cpu} | {label} | {s['accepted']} | {s['offered']} | {s['selected']['seed']} | "
                       f"{s['selected']['wide']} | {max(s['widths'],default=1)} |")
    if len(checks)<2:
        out += ["","The remaining CPU check is pending."]
    elif not all(s["gate_open"] for _,s in checks):
        out += ["","The timing gate stayed closed. At least one CPU path missed a required list or proposal check. "
                "The score comparison is complete. No speed estimate is available."]
    elif "time" not in records:
        out += ["","Both CPU checks passed. The timing comparison is pending."]
    else:
        stats = records["time"]["summary"]
        out += ["","## Four fresh process launches per setting","",
                "[Timing records](raw/list159-time.json.gz) · [Log](raw/list159-time.log.gz)","",
                "All columns show median milliseconds. The first two begin before the Python command starts. "
                "The request interval and maximum chunk gap come from the chat client.","",
                "| Setting | First byte | Process exit | Chat request | Longest chunk gap |",
                "| --- | ---: | ---: | ---: | ---: |"]
        for arm,label in ARMS.items():
            times = [stats[k]["arms"][arm]["median_ms"] for k in ("first_ms","command_ms","request_ms","gap_ms")]
            out.append(f"| {label} | "+" | ".join(f"{v:,.2f}" for v in times)+" |")
        out += ["","Intervals are paired within a round. A ratio above one favors B. The order columns split "
                "the four rounds by which setting launched first. Overall divides the sums of elapsed times.","",
                "| Interval | A | B | Paired A/B | B wins | A first | B first | Overall |",
                "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |"]
        for key,title in METRICS.items():
            for a,b in combinations(ARMS,2):
                q = stats[key]["pairs"][a+"/"+b]
                out.append(f"| {title} | {ARMS[a]} | {ARMS[b]} | {q['paired']:.3f}× | {q['wins']}/4 | "
                           f"{q['a_first']:.3f}× | {q['b_first']:.3f}× | {q['combined']:.3f}× |")
    return ("\n".join(out)+"\n").encode()


def required(folder,argv):
    # A gate can close only after both diagnostics, including when the
    # second one is supplied on the same invocation as --complete.
    if "--complete" not in argv:
        return PHASES
    candidates = {Path(x).name:Path(x) for x in argv}
    bodies = []
    for key in PHASES[:2]:
        f = name(key,"json")
        original = folder/"raw"/(f+".gz")
        if original.is_file():
            bodies.append(gzip.decompress(original.read_bytes()))
        elif f in candidates:
            bodies.append(candidates[f].read_bytes())
        else:
            return PHASES
    pins = ((folder/"launch.sha256") if (folder/"launch.sha256").is_file() else
            Path(argv[argv.index("--pins")+1])).read_bytes()
    if r.gate(pins,*bodies):
        return PHASES
    return PHASES[:2]


archive.manifest,archive.name,archive.replay,archive.report = manifest,name,replay,report


def main(argv=None,folder=HERE):
    args = sys.argv[1:] if argv is None else argv
    archive.CASES = required(folder,args)
    archive.main(args,folder)


if __name__=="__main__":
    main()
