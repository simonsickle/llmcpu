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
if not (HERE/"huge.py").is_file():
    sys.path[:0] = [str(HERE.parent/k) for k in ("proof","client")]
import build
import huge as r
import native
from build import digest

BASE = "1e4f4b0b2d56db651453a28d8126416de8f02ec4f53ad16c7b63d16cc8ab74a8"
PARENT = "07f3e28858280dd1a6569904a405e8ef182f5c2cf46cf341feaec8745906c2eb"
CHANGED = {"src/desktop/kv_pages.hpp"}
HELPER = Path("results/desktop/batching/prefix-blocks/dense/partial/collect.py")
ROOT = next(p for p in HERE.parents if (p/HELPER).is_file())
CASES = ("check","avx2","time")
ARMS = ("pages","huge")
LENGTHS = (4097,7169)
VOCAB = 151936


def need(ok,why):
    if not ok:
        raise ValueError(why)


# Retain the repository's append-only raw capture protocol and --history
# replay, including the independent reconstruction from patch.py.
archive = ModuleType("huge_archive")
archive.__file__ = str(ROOT/HELPER)
with patch.dict(sys.modules,{"partial":r}):
    helper = (ROOT/HELPER).read_bytes()
    need(digest(helper)=="6f3b3fb15239b1e72d380ee24b48049ed9c7d110421c4441fe8b044279a3ee5d",
         "Archive helper changed")
    exec(compile(helper,archive.__file__,"exec"),archive.__dict__)

archive.HERE = HERE if (HERE/"patch.py").is_file() else HERE.parent/"client"
archive.INPUTS = dict(pins="launch.sha256",parent="parent.sha256",code="source.sha256",
                      before="before.sha256",after="after.sha256",patch="release.patch.gz",
                      link="base.txt",native="native.log",build="build.json")
archive.TOOLS = ("README.md","collect.py","test_collect.py","huge.py","test_huge.py",
                 "build.py","patch.py","native.py","huge.cpp")
archive.CASES = CASES


def check_build(raw,files,source,delta):
    info = json.loads(raw)
    need(set(info)==set("options tools source patch server upstream unit object command headers database".split())
         and raw==build.encode(info) and info["options"]==build.OPTIONS
         and info["server"]==files[r.BINARY] and info["source"]==source and info["patch"]==delta,
         "Different toolchain or server")
    need(set(info["tools"])=={"cc","c++","cmake","ninja"} and all(info["tools"].values()),"Build tools")
    need(info["headers"]=={k:files[k] for k in build.HEADERS},"Missing KV dependencies")
    need(all(re.fullmatch("[a-f0-9]{64}",info[k]) for k in ("database","upstream","unit","object")),"Build hashes")
    flags = info["command"].split()
    need(all(s in flags for s in ("-O3","-DNDEBUG","-c","-o","-DGGML_USE_CPU"))
         and flags[flags.index("-o")+1].endswith("/desktop-memory.cpp.o")
         and flags[flags.index("-c")+1]=="$ROOT/build/linux/desktop-memory.cpp"
         and not any(k.startswith(("-mavx512","-march=native","-DLLMCPU_TEST_AVX2_ONLY",
                                   "-DLLMCPU_REFERENCE_ONLY")) for k in flags),
         "Unexpected base target or compiler options")


def manifest(meta,_link,source=None,history=False):
    need(meta["base.txt"]==(BASE+"\n").encode() and digest(meta["parent.sha256"])==PARENT,"Different parent")
    pins = meta["launch.sha256"]
    r.identity(pins)
    files = r.table(pins)
    parent,code,before,after = (r.table(meta[k+".sha256"]) for k in ("parent","source","before","after"))
    need(len(parent)==358 and set(before)==set(after)==CHANGED and parent|after==code
         and all(parent[k]==before[k]!=after[k] for k in CHANGED),"Expected one change to the KV header")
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
    setup = {str(n):{e["arm"]:e["clocks"]["arrival_ns"][0]/1e6 for e in rows if e["n"]==n and e["pair"]==-2}
             for n in (4095,*LENGTHS)}
    need(setup==doc["summary"]["setup"],"Wrong setup times")
    reported = doc["summary"]["metrics"]
    need(set(reported)==set(map(str,LENGTHS)),"Expected both long contexts")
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
                need(len(t)==17 and t==sorted(t) and 0<t[0]<t[-1]<=c["wall_ns"],"Token delivery order")
                pair[e["arm"]] = dict(first_ms=t[0]/1e6,body_ms=(t[-1]-t[0])/1e6,
                                      wall_ms=c["wall_ns"]/1e6,decode_ms=c["decode_ms"])
            rounds.append(pair)
        need(set(reported[str(n)])==set(INTERVALS),"Wrong interval set")
        for field in INTERVALS:
            a,b = ([trial[arm][field] for trial in rounds] for arm in ARMS)
            ratios = [x/y for x,y in zip(a,b,strict=True)]
            stats = dict(pages_ms=median(a),huge_ms=median(b),ratios=ratios,median_ratio=median(ratios),
                         combined=sum(a)/sum(b),wins=sum(x>y for x,y in zip(a,b,strict=True)),
                         pages_first=median(ratios[j] for j in (0,3,5,6)),
                         huge_first=median(ratios[j] for j in (1,2,4,7)))
            need(reported[str(n)][field]==stats,"Pair statistics disagree "+field)


def independent(doc):
    """Check cache credit, paired outputs and the two full-vocabulary traces independently."""
    timed = doc["phase"]=="time"
    s = doc["summary"]
    signature = [(4095,0,-2)]
    for n,hit in zip(LENGTHS,(3840,4096),strict=True):
        signature += [(n,hit,-2),(n,n-1,-1)]
        if timed:
            signature += [(n,n-1,i) for i in range(8)]
    totals = (len(signature),sum(n-hit for n,hit,_ in signature),sum(hit for _,hit,_ in signature),
              17*len(signature),0 if timed else 17*VOCAB*len(signature))
    need(tuple(s[k] for k in ("requests","prompt","cached","generated","fp32"))==totals,"Work totals")
    rows = doc["rows"]
    need(len(rows)==2*len(signature),"Missing rows")
    for arm in ARMS:
        sequence = [(e["n"],e["cached"],e["pair"]) for e in rows if e["arm"]==arm]
        need(signature==sequence,"Unexpected cache credit or length")
    answers = {}
    for e in rows:
        output = (e["input_sha256"],e["tokens"],e["text"])
        need(len(e["tokens"])==17 and answers.setdefault(e["n"],output)==output,"Repeated outputs changed")
    if timed:
        balance(doc)
        return
    need(s["metrics"]=={} and all(e["clocks"] is None for e in rows),"Untimed checks expected")
    scores = []
    for arm in ARMS:
        lines = [s for s in doc["launches"][arm]["trace"] if s.startswith("llmcpu slots scores ")]
        need(len(lines)==17*len(signature),"Wrong score count")
        for i,line in enumerate(lines):
            n = signature[i//17][0]
            pos = n-1+i%17
            need(re.fullmatch(f"llmcpu slots scores 0 {pos} {int(i%17==0)} {VOCAB} [a-f0-9]{{64}}",line),
                 "Unexpected vocabulary or position")
        scores.append(lines)
    need(scores[0]==scores[1],"Score digests changed")


def name(key,ext):
    return f"huge193-{key}.{ext}"


# 28 layers, K and V, 8 heads, 128 FP16 components and 8,192 positions.
KIB = 28*2*8*128*2*8192//1024
STAGES = ("ready","4095","4097","7169")


def bounds(sample,key):
    """Exclude unknown contributions from adjacent mappings sharing a VMA."""
    excess = sample["vma_kib"]-KIB
    return max(0,sample[key]-excess),min(KIB,sample[key])


def memory(doc):
    m = {arm:doc["launches"][arm]["memory"] for arm in ARMS}
    need(m==doc["summary"]["memory"],"Memory record changed")
    for arm,samples in m.items():
        need(set(samples)==set(STAGES),"Incomplete mapping samples")
        hint = any("huge-advised" in line for line in doc["launches"][arm]["advice"])
        need((arm=="huge" or not hint) and all(s["hinted"] is hint for s in samples.values()),
             "Hint and mapping flags disagree")
        for s in samples.values():
            need(s["vma_kib"]>=KIB and 0<=s["huge_kib"]<=s["rss_kib"]<=s["vma_kib"]
                 and s["huge_kib"]<=s["proc_huge_kib"]<=s["proc_rss_kib"]
                 and s["rss_kib"]<=s["proc_rss_kib"],"Invalid resident page counts")
    # Half of 112 KiB per token over the first 4096 or 7168 positions.
    ok = all(m["pages"][n]["huge_kib"]==0 and m["huge"][n]["hinted"]
             and bounds(m["huge"][n],"huge_kib")[0]>=limit*1024
             for n,limit in (("4097",224),("7169",392)))
    need(doc["summary"]["eligible"] is ok,"Wrong decision from huge-page counts")


def replay(raw,pins):
    keys = [k for k in CASES if name(k,"json") in raw]
    need(keys and tuple(keys)==CASES[:len(keys)] and set(raw)=={name(k,e) for k in keys for e in ("json","log")},
         "Missing earlier proof or unexpected files")
    records = {}
    for key in keys:
        refs = [raw[name(k,"json")] for k in CASES[:2]] if key=="time" else []
        doc = r.validate(raw[name(key,"json")],pins,*refs)
        need(doc["phase"]==key and r.console(doc)==raw[name(key,"log")],"Phase or transcript changed")
        independent(doc)
        memory(doc)
        if key=="time":
            need(all(s["summary"]["eligible"] for s in records.values()),"Ineligible proofs")
        records[key] = dict(originals={name(key,e):digest(raw[name(key,e)]) for e in ("json","log")},
                            summary=doc["summary"])
    return records


def extent(s,key):
    low,high = bounds(s,key)
    return f"{low/1024:.2f}" if low==high else f"{low/1024:.2f}–{high/1024:.2f}"


def report(records):
    lines = ["# Transparent huge pages for Qwen3 0.6B attention","",
             "[Method](README.md) · [Native checks](native.log) · [Build](build.json) · [Statistics](captures.json)","",
             "Both settings use a dedicated 896 MiB KV mapping with three Linux workers. "
             "A lets Linux choose page sizes. B adds a transparent huge page hint.","",
             "Each check matched on output IDs, text and vocabulary scores within its CPU path. "
             "Totals cover one setting and include setup requests. The timing run skips score tracing.","",
             "| Run | Log | Requests | Evaluated IDs | Cached IDs | Generated IDs | FP32 values |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    labels = dict(check="AVX-512 check",avx2="AVX2 check",time="Timing")
    for k,bundle in records.items():
        s = bundle["summary"]
        lines.append(f"| [{labels[k]}](raw/{name(k,'json')}.gz) | [Log](raw/{name(k,'log')}.gz) | {s['requests']} | "
                     f"{s['prompt']:,} | {s['cached']:,} | {s['generated']} | {s['fp32']:,} |")
    lines += ["","## Did Linux allocate huge pages?","",
              "Values in MiB show resident KV memory and the subset backed by anonymous huge pages. "
              "A range covers uncertainty when Linux merged adjacent regions. Process RSS includes weights. "
              "These are snapshots, so allocations between samples can go unobserved.","",
              "| Run | Stage | A KV | B KV | A huge | B huge | A process RSS | B process RSS |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for k,bundle in records.items():
        m = bundle["summary"]["memory"]
        for stage in STAGES:
            a,b = (m[arm][stage] for arm in ARMS)
            label = "Ready" if stage=="ready" else f"{int(stage):,}"
            lines.append(f"| {labels[k]} | {label} | {extent(a,'rss_kib')} | {extent(b,'rss_kib')} | "
                         f"{extent(a,'huge_kib')} | {extent(b,'huge_kib')} | "
                         f"{a['proc_rss_kib']/1024:.1f} | {b['proc_rss_kib']/1024:.1f} |")
    lines += ["","Linux reported the following results for B’s huge page request.",""]
    for k,bundle in records.items():
        s = bundle["summary"]
        request = "accepted" if s["memory"]["huge"]["ready"]["hinted"] else "unavailable"
        outcome = "sufficient" if s["eligible"] else "insufficient"
        lines.append(f"- {labels[k]} showed {outcome} coverage. The hint was {request}.")
    if "avx2" in records:
        if not all(records[k]["summary"]["eligible"] for k in CASES[:2]):
            lines += ["","At least one check missed the required difference in page coverage. "
                      "The experiment ended without a speed estimate."]
        else:
            lines += ["","Both checks met the page coverage thresholds for timing."]
    if "time" in records:
        s = records["time"]["summary"]
        lines += ["","## Repeated requests","",
                  "Each timed request reuses all but one input token. The first-to-last interval covers "
                  "16 generation steps. Complete requests include the first token. "
                  "Times are medians in milliseconds. Ratios divide A time by B time within each pair. "
                  "Values above one favor B. The order columns split those pairs by which setting ran first. "
                  "Overall divides the sums of all eight times per setting.","",
                  "| Prompt | Interval | A ms | B ms | Median paired ratio | B wins | A first | B first | Overall |",
                  "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for n in LENGTHS:
            for field,label in INTERVALS.items():
                d = s["metrics"][str(n)][field]
                lines.append(f"| {n:,} | {label} | {d['pages_ms']:,.2f} | {d['huge_ms']:,.2f} | "
                             f"{d['median_ratio']:.4f}× | {d['wins']}/8 | {d['pages_first']:.4f}× | "
                             f"{d['huge_first']:.4f}× | {d['combined']:.4f}× |")
        lines += ["","## Setup requests","",
                  "Each row shows a single wait for the first token in milliseconds during setup. "
                  "The servers were already running. These observations give context for the warm measurements. "
                  "A single pair cannot establish a speedup.","",
                  "| Prompt | Evaluated IDs | A ms | B ms |","| ---: | ---: | ---: | ---: |"]
        for n,evaluated in ((4095,4095),(4097,257),(7169,3073)):
            d = s["setup"][str(n)]
            lines.append(f"| {n:,} | {evaluated:,} | {d['pages']:,.2f} | {d['huge']:,.2f} |")
    return ("\n".join(lines)+"\n").encode()


def required(folder,argv):
    # A closed gate still needs both diagnostics. The latter can be
    # supplied on the same invocation as --complete.
    if "--complete" not in argv:
        return CASES
    candidates = {Path(x).name:Path(x) for x in argv}
    bodies = []
    for key in CASES[:2]:
        f = name(key,"json")
        original = folder/"raw"/(f+".gz")
        if original.is_file():
            bodies.append(gzip.decompress(original.read_bytes()))
        elif f in candidates:
            bodies.append(candidates[f].read_bytes())
        else:
            return CASES
    pins = ((folder/"launch.sha256") if (folder/"launch.sha256").is_file() else
            Path(argv[argv.index("--pins")+1])).read_bytes()
    proofs = [r.validate(data,pins) for data in bodies]
    return CASES if r.gate(*proofs) else CASES[:2]


archive.manifest,archive.name,archive.replay,archive.report = manifest,name,replay,report


def main(argv=None,folder=HERE):
    args = sys.argv[1:] if argv is None else argv
    archive.CASES = required(folder,args)
    archive.main(args,folder)


if __name__=="__main__":
    main()
