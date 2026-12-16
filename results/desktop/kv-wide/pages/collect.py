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
if not (HERE/"pages.py").is_file():
    sys.path[:0] = [str(HERE.parent/k) for k in ("proof","kv","verify")]
import build
import native
import pages as r
from build import digest

BASE = "d23a9b0b2b523302d4250f849c8aabb5b3d96bcbdd187782d72cec5da3a39584"
PARENT = "e00390277fe9d03587a4a36699f741e5fe067e1ab4c8bffd2b0f635016352c00"
CHANGED = {"src/desktop/CMakeLists.txt"}
ADDED = {"src/desktop/kv_pages.hpp"}
HELPER = Path("results/desktop/batching/prefix-blocks/dense/partial/collect.py")
ROOT = next(p for p in HERE.parents if (p/HELPER).is_file())
CASES = ("check","avx2","time")
ARMS = ("plain","pages")
CONTEXTS = dict(short4096=4096,short8192=8192,article=4096,follow=4096)
PROMPTS = dict(short4096="Short, 4,096",short8192="Short, 8,192",article="Article, 4,096",follow="Two turns, 4,096")
VOCAB = 151936


def need(ok,why):
    if not ok:
        raise ValueError(why)


# Retain the repository's append-only raw capture protocol and --history
# replay, including the independent reconstruction from patch.py.
archive = ModuleType("pages_archive")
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
archive.TOOLS = ("README.md","collect.py","test_collect.py","pages.py","test_pages.py",
                 "build.py","patch.py","native.py","pages.cpp")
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
    need(len(parent)==357 and set(before)==CHANGED and set(after)==CHANGED|ADDED
         and not ADDED&parent.keys() and parent|after==code
         and all(parent[k]==before[k]!=after[k] for k in CHANGED),"Expected the new KV header and build change")
    need(files==code|{r.DRIVER:digest(Path(r.__file__).read_bytes()),r.BINARY:files[r.BINARY]},
         "Different source or proof driver")
    delta = gzip.decompress(meta["release.patch.gz"])
    headers = [s for s in delta.decode().splitlines() if s.startswith("diff --git ")]
    need(headers==[f"diff --git a/{k} b/{k}" for k in sorted(CHANGED|ADDED)],"Unexpected patch targets")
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


INTERVALS = dict(first_ms="First byte",whole_ms="Process exit",setup_ms="Loading",
                 cpu_ms="CPU time",minflt="Minor faults")


def values(row):
    start,first,stop = row["clock_ns"]
    need(0<start<first<=stop, "Invalid launch times")
    loading, = re.findall(r"\(([0-9]+\.[0-9]{2})s loading, repack\)",row["stderr"])
    u = row["usage"]
    return dict(first_ms=first-start,whole_ms=stop-start,setup_ms=round(float(loading)*1000),
                cpu_ms=(u["utime"]+u["stime"])*1000,minflt=u["minflt"])


def balance(doc):
    """Regroup the launch clocks and usage counters by command and pair."""
    timed = ("short4096","short8192","article")
    summary = doc["summary"]
    need(set(summary)==set(timed) and len(doc["launches"])==56,"Unexpected timed prompts")
    end = 0
    for row in doc["launches"]:
        need(row["clock_ns"][0]>end,"Overlapping commands")
        end = row["clock_ns"][2]
    for case in timed:
        pairs = 4 if case=="article" else 12
        seq = [row for row in doc["launches"] if row["case"]==case]
        need(len(seq)==pairs*2,"Wrong number of pairs")
        rounds = []
        for i in range(pairs):
            a,b = seq[2*i:2*i+2]
            order = ARMS if i%4 in (0,3) else ARMS[::-1]
            need(a["pair"]==b["pair"]==i+1 and (a["arm"],b["arm"])==order,"Launch order")
            need(a["stdout"]==b["stdout"],"Paired answer text")
            rounds.append({r["arm"]:values(r) for r in (a,b)})
        need(set(summary[case])==set(INTERVALS),"Missing time or counter")
        for field in INTERVALS:
            scale = 1e6 if field in ("first_ms","whole_ms") else 1
            plain,pages = ([pair[arm][field] for pair in rounds] for arm in ARMS)
            need(min(plain+pages)>0,"Invalid time or counter")
            ratios = [a/b for a,b in zip(plain,pages,strict=True)]
            stats = dict(plain=median(plain)/scale,pages=median(pages)/scale,ratios=ratios,
                         paired=median(ratios),combined=sum(plain)/sum(pages),
                         plain_first=median(x for i,x in enumerate(ratios) if i%4 in (0,3)),
                         pages_first=median(x for i,x in enumerate(ratios) if i%4 in (1,2)),
                         wins=sum(x>1 for x in ratios))
            need(stats==summary[case][field],"Invalid pair statistics "+case+" "+field)


def independent(doc):
    """Recount vocabulary rows, cache bytes, page resets and resident high-water marks."""
    m,s = doc["config"],doc["summary"]
    need(m["model"]=="qwen3-0.6b" and m["cpus"]==[0,2,4] and m["threads"]==3 and
         m["width"]==VOCAB and m["contexts"]==CONTEXTS and m["avx2"]==(doc["phase"]=="avx2"),
         "Unexpected model, CPU selection or context")
    if doc["phase"]=="time":
        balance(doc)
        return
    rows = doc["launches"]
    need(set(s)==set(CONTEXTS) and len(rows)==8,"Diagnostic cases")
    for case,ctx in CONTEXTS.items():
        entry = s[case]
        turns = entry["turns"]
        generated = sum(t["predicted"] for t in turns)
        need(len(turns)==1+(case=="follow") and generated>0 and
             entry["fp32"]==generated*VOCAB and all(t["fp32"]==t["predicted"]*VOCAB for t in turns),
             "Wrong FP32 totals")
        pair = [row for row in rows if row["case"]==case]
        need([row["arm"] for row in pair]==list(ARMS) and pair[0]["stdout"]==pair[1]["stdout"],
             "Diagnostic command or answer")
        # 28 layers, 8 KV heads, 128 components, K and V, 2 bytes per FP16.
        size = ctx*28*8*128*2*2
        need(entry["mapped_bytes"]==size and entry["clears"]>=(1 if case=="follow" else 2),"KV geometry")
        stamps = [f"llmcpu KV pages mapped {size} bytes"]+[f"llmcpu KV pages cleared {size} bytes"]*entry["clears"]
        traces = []
        for row in pair:
            arm = row["arm"]
            values = row["vmhwm_kib"]
            need(len(values)==len(turns) and values==entry["vmhwm_kib"][arm]
                 and all(type(x) is int and x>0 for x in values),"Server memory samples")
            evidence = row["evidence"]
            need([x for x in evidence if x.startswith("llmcpu KV pages ")]==(stamps if arm=="pages" else []),
                 "KV mapping or zeroing markers")
            scores = [x for x in evidence if x.startswith("llmcpu slots scores ")]
            ids = [x for x in evidence if x.startswith("llmcpu delivered ")]
            need(len(scores)==len(ids)==generated and all(re.fullmatch(
                f"llmcpu slots scores 0 [0-9]+ [01] {VOCAB} [a-f0-9]{{64}}",x) for x in scores),"Score count")
            traces.append((scores,ids))
        need(traces[0]==traces[1],"Changed scores or delivered IDs")


def name(key,ext):
    return f"pages167-{key}.{ext}"


def replay(raw,pins):
    keys = [k for k in CASES if name(k,"json") in raw]
    need(keys and tuple(keys)==CASES[:len(keys)] and set(raw)=={name(k,e) for k in keys for e in ("json","log")},
         "Missing earlier proof or unexpected files")
    records = {}
    for key in keys:
        refs = [raw[name(k,"json")] for k in ("check","avx2")] if key=="time" else []
        doc = r.validate(raw[name(key,"json")],pins,*refs)
        need(doc["phase"]==key and r.console(doc)==raw[name(key,"log")],"Phase or transcript changed")
        independent(doc)
        records[key] = dict(originals={name(key,e):digest(raw[name(key,e)]) for e in ("json","log")},
                            summary=doc["summary"])
    return records


def report(records):
    lines = ["# Qwen3 0.6B with demand-zero KV memory","",
             "[Method](README.md) · [Native checks](native.log) · [Build](build.json) · [Statistics](captures.json)","",
             "A uses the ordinary allocator. B requests private anonymous KV pages on Linux. "
             "Both use the same Q8_0 model, three CPU workers and the tuned attention settings.","",
             "In each check, A and B matched on token IDs, answer text and every output score. "
             "Work counts refer to one setting. The last row for each check includes both turns.","",
             "| Check | Log | Prompt and context | Evaluated IDs | Reused IDs | Output IDs | FP32 values |",
             "| --- | --- | --- | ---: | ---: | ---: | ---: |"]
    memory = []
    for k,label in (("check","AVX-512"),("avx2","AVX2")):
        if k not in records:
            continue
        for case,entry in PROMPTS.items():
            v = records[k]["summary"][case]
            turns = v["turns"]
            evaluated,cached,output = (sum(t[col] for t in turns) for col in ("prompt","cached","predicted"))
            lines.append(f"| [{label}](raw/{name(k,'json')}.gz) | [Log](raw/{name(k,'log')}.gz) | {entry} | "
                         f"{evaluated:,} | {cached:,} | {output} | {v['fp32']:,} |")
            a,b = (max(v["vmhwm_kib"][arm])/1024 for arm in ARMS)
            memory.append(f"| {label} | {entry} | {v['mapped_bytes']//(1024**2):,} | {v['clears']} | "
                          f"{a:,.1f} | {b:,.1f} | {a-b:,.1f} |")
    lines += ["","## Server memory during the score checks","",
              "KV size is the virtual extent mapped by B. Resets count successful page discards. "
              "A and B show the server’s resident high-water mark through the last sampled answer. "
              "This includes model pages and other allocations. A positive difference favors B.","",
              "| Check | Prompt and context | KV MiB | Resets | A MiB | B MiB | A − B MiB |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: |",*memory]
    if "time" in records:
        lines += ["","## Fresh launches","",
                  "[Original timings](raw/pages167-time.json.gz) · [Log](raw/pages167-time.log.gz)","",
                  "Each row compares medians across fresh commands. Elapsed times to the first answer byte "
                  "and to exit start before Python launches. Loading ends at server readiness. "
                  "All times are in milliseconds. CPU time sums the threads’ work. Minor faults count events. "
                  "Ratios divide A by B, so values above one favor B. AB and BA separate paired medians "
                  "by launch order. Overall divides the two sums.","",
                  "| Prompt and context | Measure | A | B | Paired ratio | B wins | AB | BA | Overall |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for case in ("short4096","short8192","article"):
            for field,label in INTERVALS.items():
                d = records["time"]["summary"][case][field]
                lines.append(f"| {PROMPTS[case]} | {label} | {d['plain']:,.2f} | {d['pages']:,.2f} | "
                             f"{d['paired']:.4f}× | {d['wins']}/{len(d['ratios'])} | {d['plain_first']:.4f}× | "
                             f"{d['pages_first']:.4f}× | {d['combined']:.4f}× |")
        lines += ["","Short questions touch a small fraction of the KV allocation. Longer requests "
                  "can move page faults into prompt processing. These checks do not measure the "
                  "resident memory of a full context or the speed of every prompt."]
    return ("\n".join(lines)+"\n").encode()


archive.manifest,archive.name,archive.replay,archive.report = manifest,name,replay,report

if __name__=="__main__":
    archive.main(folder=HERE)
