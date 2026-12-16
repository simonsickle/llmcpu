"""Replay the build, ordered requests, full vocabulary checks and timing pairs."""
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
if not (HERE/"medium.py").is_file():
    sys.path[:0] = [str(HERE.parent/k) for k in ("proof","kv")]
import build
import medium as r
import native
from build import digest

BASE = "4d03b4ab4114f390ef38d9e6547fef741565fc7c6467e041dfa5835790ada62a"
PARENT = "d5cd26ceda6263c55627638f04131ec1db29e4392d204c8f5b3420e3c2188631"
CHANGED = {"src/desktop/kv512.inc","src/desktop/grouped_attention.inc","tests/paired_attention.inc"}
HELPER = Path("results/desktop/batching/prefix-blocks/dense/partial/collect.py")
ROOT = next(p for p in HERE.parents if (p/HELPER).is_file())
CASES = ("check","time")
ARMS = ("paired","mid")
LENGTHS = (1025,1537,1793)
VOCAB = 151936
EVENTS = ("llmcpu paired KV AVX-512","llmcpu paired KV prefetch AVX-512",
          "llmcpu paired KV medium AVX-512")


def need(ok,why):
    if not ok:
        raise ValueError(why)


# Retain the repository's append-only raw capture protocol and --history
# replay, including the independent reconstruction from patch.py.
archive = ModuleType("mid_archive")
archive.__file__ = str(ROOT/HELPER)
with patch.dict(sys.modules,{"partial":r}):
    helper = (ROOT/HELPER).read_bytes()
    need(digest(helper)=="6f3b3fb15239b1e72d380ee24b48049ed9c7d110421c4441fe8b044279a3ee5d",
         "Archive helper changed")
    exec(compile(helper,archive.__file__,"exec"),archive.__dict__)

archive.HERE = HERE if (HERE/"patch.py").is_file() else HERE.parent/"kv"
archive.INPUTS = dict(pins="launch.sha256",parent="parent.sha256",code="source.sha256",
                      before="before.sha256",after="after.sha256",patch="release.patch.gz",
                      link="base.txt",native="native.log",build="build.json")
archive.TOOLS = ("README.md","collect.py","test_collect.py","medium.py","test_medium.py",
                 "build.py","patch.py","native.py","partial.cpp")
archive.CASES = CASES


def check_build(raw,files,source,delta):
    info = json.loads(raw)
    need(set(info)==set("options tools source patch server unit object command headers database".split())
         and raw==build.encode(info) and info["options"]==build.OPTIONS
         and info["server"]==files[r.BINARY] and info["source"]==source and info["patch"]==delta,
         "Different toolchain or server")
    need(set(info["tools"])=={"cc","c++","cmake","ninja"} and all(info["tools"].values()),"Build tools")
    need(info["headers"]=={k:files[k] for k in build.HEADERS},"Missing attention dependencies")
    need(all(re.fullmatch("[a-f0-9]{64}",info[k]) for k in ("database","unit","object")),"Build hashes")
    flags = info["command"].split()
    need(all(s in flags for s in ("-O3","-DNDEBUG","-c","-o","-mf16c","-mfma","-mavx2"))
         and flags[flags.index("-o")+1].endswith("/desktop-ops.cpp.o")
         and flags[flags.index("-c")+1]=="$ROOT/build/linux/desktop-ops.cpp"
         and not any(k.startswith(("-mavx512","-march=native","-DLLMCPU_TEST_AVX2_ONLY",
                                   "-DLLMCPU_KV512_EXTERNAL")) for k in flags),
         "Unexpected base target or compiler options")


def manifest(meta,_link,source=None,history=False):
    need(meta["base.txt"]==(BASE+"\n").encode() and digest(meta["parent.sha256"])==PARENT,"Different parent")
    pins = meta["launch.sha256"]
    r.identity(pins)
    files = r.table(pins)
    parent,code,before,after = (r.table(meta[k+".sha256"]) for k in ("parent","source","before","after"))
    need(len(parent)==358 and set(before)==set(after)==CHANGED and parent|after==code
         and all(parent[k]==before[k]!=after[k] for k in CHANGED),"Expected three source edits")
    need(files==code|{r.DRIVER:digest(Path(r.__file__).read_bytes()),r.BINARY:files[r.BINARY]},
         "Different source or proof driver")
    delta = gzip.decompress(meta["release.patch.gz"])
    headers = [s for s in delta.decode().splitlines() if s.startswith("diff --git ")]
    need(headers==[f"diff --git a/{k} b/{k}" for k in sorted(CHANGED)],"Unexpected patch targets")
    need(meta["native.log"]==native.expected(),"Native evidence changed")
    h = digest(meta["source.sha256"])
    check_build(meta["build.json"],files,h,digest(delta))
    if source:
        r.snapshot(source.resolve(),pins)
        need(build.receipt(source,h,digest(delta))==meta["build.json"],"Changed build")
    if history:
        data = sp.check_output(["git","archive",BASE,"src","scripts","tests","examples","Makefile","llmcpu.ps1"],
                               cwd=ROOT)
        with tarfile.open(fileobj=BytesIO(data)) as tree:
            original = {p.name:digest(tree.extractfile(p).read()) for p in tree if p.isfile()}
        need(parent==original,"Different historical source")
        archive.replay_patch(BASE,before,after,delta)
    return dict(base=BASE,parent=PARENT,source=h,driver=files[r.DRIVER],server=files[r.BINARY],
                launch=digest(pins),patch=digest(delta),build=digest(meta["build.json"]),
                native=digest(meta["native.log"]))


INTERVALS = {"body_ms":"First to last token", "first_ms":"First token", "wall_ms":"Complete request",
             "decode_ms":"Server decode"}


def balance(doc):
    """Rebuild all clocks from matched requests in both orders."""
    rows = doc["rows"]
    reported = doc["summary"]["metrics"]
    need(set(reported)==set(map(str,LENGTHS)),"Expected three prompt lengths")
    for n in LENGTHS:
        clocks = [e for e in rows if e["n"]==n and e["pair"]>=0]
        need(len(clocks)==16,"Eight pairs per length")
        rounds = []
        for i,first in enumerate("ABBABAAB"):
            a,b = clocks[2*i:2*i+2]
            need(a["pair"]==b["pair"]==i and a["place"]==0 and b["place"]==1 and
                 [a["arm"],b["arm"]]==list(ARMS if first=="A" else ARMS[::-1]),"Unexpected pair order")
            pair = {}
            for e in (a,b):
                c = e["clocks"]
                t = c["arrival_ns"]
                need(len(t)==32 and t==sorted(t) and 0<t[0]<t[-1]<=c["wall_ns"],"Token delivery order")
                pair[e["arm"]] = dict(first_ms=t[0]/1e6,body_ms=(t[-1]-t[0])/1e6,
                                      wall_ms=c["wall_ns"]/1e6,decode_ms=c["decode_ms"])
            rounds.append(pair)
        need(set(reported[str(n)])==set(INTERVALS),"Wrong interval set")
        for field in INTERVALS:
            a,b = ([trial[arm][field] for trial in rounds] for arm in ARMS)
            ratios = [x/y for x,y in zip(a,b,strict=True)]
            stats = dict(paired_ms=median(a),mid_ms=median(b),ratios=ratios,median_ratio=median(ratios),
                         combined=sum(a)/sum(b),wins=sum(x>y for x,y in zip(a,b,strict=True)),
                         paired_first=median(ratios[j] for j in (0,3,5,6)),
                         mid_first=median(ratios[j] for j in (1,2,4,7)))
            need(reported[str(n)][field]==stats,"Pair statistics disagree "+field)


def independent(doc):
    """Check cache credit, paired outputs and the two full-vocabulary traces independently."""
    timed = doc["phase"]=="time"
    s = doc["summary"]
    signature = [(1023,0,-2)]
    for n,hit in zip(LENGTHS,(768,1024,1536),strict=True):
        signature += [(n,hit,-2),(n,n-1,-1)]
        if timed:
            signature += [(n,n-1,i) for i in range(8)]
    totals = (len(signature),sum(n-hit for n,hit,_ in signature),sum(hit for _,hit,_ in signature),
              32*len(signature),0 if timed else 32*VOCAB*len(signature))
    need(tuple(s[k] for k in ("requests","prompt","cached","generated","fp32"))==totals,"Work totals")
    rows = doc["rows"]
    need(len(rows)==2*len(signature),"Missing rows")
    for arm in ARMS:
        events = doc["launches"][arm]["trace"]
        observed = tuple(x for x in events if x.startswith("llmcpu paired KV"))
        need(observed==(EVENTS if arm=="mid" else ()),"Unexpected KV kernel")
        if timed:
            need(not any(x.startswith("llmcpu slots scores ") for x in events),"Scores in timings")
        elif arm=="mid":
            # The first output is from 1,023 keys. The first singleton
            # still has only 1,024. Pairing must begin one step later.
            idx = events.index(EVENTS[0])
            need(tuple(events[idx:idx+3])==EVENTS and
                 sum(x.startswith("llmcpu slots scores ") for x in events[:idx])==2,
                 "Expected first pairing at 1,025 visible keys")
        sequence = [(e["n"],e["cached"],e["pair"]) for e in rows if e["arm"]==arm]
        need(signature==sequence,"Unexpected cache credit or length")
    answers = {}
    for e in rows:
        output = (e["input_sha256"],e["tokens"],e["text"])
        need(len(e["tokens"])==32 and answers.setdefault(e["n"],output)==output,"Repeated outputs changed")
    if timed:
        balance(doc)
        return
    need(s["metrics"]=={} and all(e["clocks"] is None for e in rows),"Untimed checks expected")
    scores = []
    for arm in ARMS:
        lines = [s for s in doc["launches"][arm]["trace"] if s.startswith("llmcpu slots scores ")]
        need(len(lines)==32*len(signature),"Wrong score count")
        for i,line in enumerate(lines):
            n = signature[i//32][0]
            pos = n-1+i%32
            need(re.fullmatch(f"llmcpu slots scores 0 {pos} {int(i%32==0)} {VOCAB} [a-f0-9]{{64}}",line),
                 "Unexpected vocabulary or position")
        scores.append(lines)
    need(scores[0]==scores[1],"Score digests changed")


def name(key,ext):
    return f"mid204-{key}.{ext}"


def replay(raw,pins):
    keys = [k for k in CASES if name(k,"json") in raw]
    need("check" in keys and set(raw)=={name(k,e) for k in keys for e in ("json","log")},
         "Missing score proof or unexpected files")
    records = {}
    for key in keys:
        proof = raw[name("check","json")] if key=="time" else None
        doc = r.validate(raw[name(key,"json")],pins,proof)
        need(doc["phase"]==key and doc["proof_sha256"]==(digest(proof) if proof else None),"Wrong proof")
        need(r.console(doc)==raw[name(key,"log")],"Console transcript changed")
        independent(doc)
        records[key] = dict(originals={name(key,e):digest(raw[name(key,e)]) for e in ("json","log")},
                            summary=doc["summary"])
    return records


def report(records):
    lines = ["# Qwen3 0.6B paired attention from 1,025 keys","",
             "[Method](README.md) · [Native checks](native.log) · [Build](build.json) · [Statistics](captures.json)","",
             "A starts pairing at 2,049 keys. B starts at 1,025 keys. "
             "Both use the same mapped Q8_0 weights and three Linux workers.","",
             "[Score proof](raw/mid204-check.json.gz) · [Log](raw/mid204-check.log.gz)","",
             "All seven requests per setting matched on output IDs, text and full vocabulary digests. "
             "Each row below counts work for one setting. Cached positions include repeated prompts.","",
             "| Phase | Requests | Prompt IDs evaluated | Cached IDs | Generated IDs | FP32 values checked |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for k,label in (("check","Score check"),("time","Timing run including setup requests")):
        if k in records:
            s = records[k]["summary"]
            lines.append(f"| {label} | {s['requests']} | {s['prompt']:,} | {s['cached']:,} | "
                         f"{s['generated']} | {s['fp32']:,} |")
    if "time" in records:
        stats = records["time"]["summary"]["metrics"]
        lines += ["","[Timing pairs](raw/mid204-time.json.gz) · [Log](raw/mid204-time.log.gz)","",
                  "Each timed request reuses all but one input token. The first-to-last interval covers "
                  "31 generation steps. Complete requests include the first token. "
                  "Times are medians in milliseconds. Ratios divide A time by B time within each pair. "
                  "Values above one favor B. The order columns split those pairs by which setting ran first. "
                  "Overall divides the sums of all eight times per setting.","",
                  "| Prompt | Interval | A ms | B ms | Median paired ratio | B wins | A first | B first | Overall |",
                  "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for n in LENGTHS:
            for field,label in INTERVALS.items():
                d = stats[str(n)][field]
                lines.append(f"| {n:,} | {label} | {d['paired_ms']:,.2f} | {d['mid_ms']:,.2f} | "
                             f"{d['median_ratio']:.4f}× | {d['wins']}/8 | {d['paired_first']:.4f}× | "
                             f"{d['mid_first']:.4f}× | {d['combined']:.4f}× |")
        lines += ["","Generation rate from the first delivered token to the last. Each rate divides "
                  "31 by the corresponding median duration in seconds. This excludes the first token "
                  "and initial prompt processing.","",
                  "| Prompt | A tokens/s | B tokens/s |",
                  "| ---: | ---: | ---: |"]
        for n in LENGTHS:
            m = stats[str(n)]["body_ms"]
            lines.append(f"| {n:,} | {31000/m['paired_ms']:.2f} | {31000/m['mid_ms']:.2f} |")
        lines += ["","First-to-last ratios in pair order",""]
        for n in LENGTHS:
            values = stats[str(n)]["body_ms"]["ratios"]
            lines.append(f"- {n:,} tokens — "+", ".join(f"{v:.4f}×" for v in values))
    return ("\n".join(lines)+"\n").encode()


archive.manifest,archive.name,archive.replay,archive.report = manifest,name,replay,report

if __name__=="__main__":
    archive.main(folder=HERE)
