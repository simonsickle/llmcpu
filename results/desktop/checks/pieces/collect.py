"""Replay the vocabulary comparison, including build records and both launch orders."""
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
if not (HERE/"pieces.py").is_file():
    sys.path[:0] = [str(HERE.parent/k) for k in ("proof","fast","verify")]
import build
import native
import pieces as r
from build import digest

BASE = "670205825783f278624b66324ae45d75ca8383255a18a449ea69355cc942c952"
PARENT = "62164a3630fcc47a04802927015d05cfdcbf57fbd14194893714b6a753729903"
CHANGES = {"src/desktop/CMakeLists.txt",build.HEADER}
HELPER = Path("results/desktop/batching/prefix-blocks/dense/partial/collect.py")
ROOT = next(p for p in HERE.parents if (p/HELPER).is_file())
CASES = ("check","time")
MODELS = ("qwen3-0.6b","qwen2.5-1.5b","qwen3-4b","granite-moe","smollm2-135m")
ARMS = ("plain","auto")


def need(ok,why):
    if not ok:
        raise ValueError(why)


# Share the append-only archive writer and independent Git patch replay.
archive = ModuleType("pieces_archive")
archive.__file__ = str(ROOT/HELPER)
with patch.dict(sys.modules,{"partial":r}):
    helper = (ROOT/HELPER).read_bytes()
    need(digest(helper)=="6f3b3fb15239b1e72d380ee24b48049ed9c7d110421c4441fe8b044279a3ee5d","Changed archive writer")
    exec(compile(helper,archive.__file__,"exec"),archive.__dict__)

archive.HERE = HERE if (HERE/"patch.py").is_file() else HERE.parent/"fast"
archive.INPUTS = dict(pins="launch.sha256",parent="parent.sha256",code="source.sha256",
                      before="before.sha256",after="after.sha256",patch="release.patch.gz",
                      link="base.txt",native="native.log",build="build.json")
archive.TOOLS = ("README.md","collect.py","test_collect.py","pieces.py","test_pieces.py",
                 "build.py","patch.py","native.py","pieces.cpp")
archive.CASES = CASES


def check_build(raw,files,source,delta):
    info = json.loads(raw)
    need(set(info)==set("options tools source patch checker upstream unit object command header database".split())
         and raw==build.encode(info) and info["options"]==build.OPTIONS
         and info["checker"]==files[r.BINARY] and info["source"]==source and info["patch"]==delta,
         "Changed toolchain or binary")
    need(set(info["tools"])=={"cc","c++","cmake","ninja"} and all(info["tools"].values()),"Build tools")
    need(info["header"]==files[build.HEADER],"Changed vocabulary header")
    need(all(re.fullmatch("[a-f0-9]{64}",info[k]) for k in ("database","upstream","unit","object")),"Build hashes")
    flags = info["command"].split()
    need(all(s in flags for s in ("-O3","-DNDEBUG","-c","-o","-DGGML_USE_CPU"))
         and not any(k.startswith(("-mavx512","-march=native","-DLLMCPU_TEST_AVX2_ONLY",
                                   "-DLLMCPU_REFERENCE_ONLY")) for k in flags),"Unexpected compiler settings")
    unit = flags[flags.index("-c")+1]
    need(re.fullmatch(r"\$ROOT/build/linux/(desktop-vocab\.cpp|llama/src/CMakeFiles/llama\.dir/Unity/unity_\d+_cxx\.cxx)",unit)
         and flags[flags.index("-o")+1].endswith("/"+Path(unit).name+".o"),"Wrong vocabulary object")


def manifest(meta,_link,source=None,history=False):
    need(meta["base.txt"]==(BASE+"\n").encode() and digest(meta["parent.sha256"])==PARENT,"Changed parent")
    pins = meta["launch.sha256"]
    r.identity(pins)
    files = r.table(pins)
    parent,code,before,after = (r.table(meta[k+".sha256"]) for k in ("parent","source","before","after"))
    need(len(parent)==357 and set(before)==set(after)==CHANGES and parent|after==code
         and all(parent[k]==before[k]!=after[k] for k in CHANGES),"Unexpected vocabulary edits")
    need(files==code|{r.DRIVER:digest(Path(r.__file__).read_bytes()),r.BINARY:files[r.BINARY]},
         "Unbound driver or source")
    delta = gzip.decompress(meta["release.patch.gz"])
    headers = [s for s in delta.decode().splitlines() if s.startswith("diff --git ")]
    need(headers==[f"diff --git a/{k} b/{k}" for k in sorted(CHANGES)],"Unexpected patch targets")
    need(meta["native.log"]==native.expected(),"Native transcript changed")
    h = digest(meta["source.sha256"])
    check_build(meta["build.json"],files,h,digest(delta))
    if source:
        r.snapshot(source.resolve(),pins)
        need(build.receipt(source,h,digest(delta))==meta["build.json"],"Changed build")
    if history:
        raw = sp.check_output(["git","archive",BASE,"src","scripts","tests","examples","Makefile","llmcpu.ps1"],cwd=ROOT)
        with tarfile.open(fileobj=BytesIO(raw)) as tree:
            original = {p.name:digest(tree.extractfile(p).read()) for p in tree if p.isfile()}
        need(parent==original,"Different historical source")
        archive.replay_patch(BASE,before,after,delta)
    return dict(base=BASE,parent=PARENT,source=h,driver=files[r.DRIVER],checker=files[r.BINARY],
                launch=digest(pins),patch=digest(delta),build=digest(meta["build.json"]),native=digest(meta["native.log"]))


def independent(doc):
    """Rebuild all order splits and elapsed intervals from the command records."""
    timed = doc["phase"]=="time"
    width = 32 if timed else 5
    rows,summary = doc["launches"],doc["summary"]
    need(len(rows)==len(MODELS)*width and set(summary)==set(MODELS),"Unexpected case count")
    last = 0
    for idx,key in enumerate(MODELS):
        items = rows[idx*width:(idx+1)*width]
        expected = summary[key]
        large = key.startswith("qwen")
        need(expected["direct"] is large and large==(expected["stream"]["tokens"]>=65536),"Wrong controls")
        for row in items:
            need(row["model"]==key and row["stream"]==expected["stream"] and row["exit"]==0,"Changed stream")
            start,stop = row["clock_ns"]
            need(last<start<stop and row["load_us"]>0,"Launch clocks")
            last = stop
        if not timed:
            need([q["arm"] for q in items]==["stock","disabled","plain","direct","auto"],"Diagnostic order")
            for q in items:
                markers = []
                if large and q["arm"] in ("direct","auto"):
                    markers.append("llmcpu direct BPE pieces")
                if large and q["arm"] in ("plain","direct","auto"):
                    markers.append("llmcpu parallel BPE vocabulary")
                need(q["trace"]==markers,"Wrong piece-cache path")
            continue
        pairs = []
        for i in range(16):
            a,b = items[2*i:2*i+2]
            order = ARMS if i%4 in (0,3) else ARMS[::-1]
            need((a["arm"],b["arm"])==order and i+1==a["pair"]==b["pair"] and not (a["trace"] or b["trace"]),
                 "Wrong pair order or instrumentation")
            pairs.append({q["arm"]:q for q in (a,b)})
        for field in ("load_us","whole_ms"):
            def sample(q):
                return q["load_us"] if field=="load_us" else q["clock_ns"][1]-q["clock_ns"][0]
            scale = 1 if field=="load_us" else 1e6
            a,b = ([sample(p[arm]) for p in pairs] for arm in ARMS)
            ratios = [x/y for x,y in zip(a,b,strict=True)]
            stats = dict(plain=median(a)/scale,auto=median(b)/scale,ratios=ratios,paired=median(ratios),
                         combined=sum(a)/sum(b),wins=sum(v>1 for v in ratios),
                         plain_first=median(v for i,v in enumerate(ratios) if i%4 in (0,3)),
                         auto_first=median(v for i,v in enumerate(ratios) if i%4 in (1,2)))
            need(stats==expected[field],"Timing summary changed")


def name(key,ext):
    return f"pieces171-{key}.{ext}"


def replay(raw,pins):
    keys = [k for k in CASES if name(k,"json") in raw]
    need("check" in keys and set(raw)=={name(k,e) for k in keys for e in ("json","log")},
         "Missing controls or unexpected raw files")
    records = {}
    for key in keys:
        proof = raw[name("check","json")] if key=="time" else None
        doc = r.validate(raw[name(key,"json")],pins,proof)
        need(doc["phase"]==key and r.console(doc)==raw[name(key,"log")],"Changed phase or transcript")
        independent(doc)
        records[key] = dict(originals={name(key,e):digest(raw[name(key,e)]) for e in ("json","log")},
                            summary=doc["summary"])
    return records


def report(records):
    lines = ["# Loading the byte-pair vocabulary","",
             "[Method](README.md) · [Native checks](native.log) · [Build](build.json) · [Statistics](captures.json)","",
             "[Five settings per model](raw/pieces171-check.json.gz) · [Transcript](raw/pieces171-check.log.gz)","",
             "All five settings matched the full stock vocabulary payload for each model. "
             "The three Qwen vocabularies exercise direct decoding. The smaller vocabularies serve as controls.","",
             "| Model | Tokens | Merges | Payload bytes | Direct decoding eligible |",
             "| --- | ---: | ---: | ---: | --- |"]
    for key in MODELS:
        item = records["check"]["summary"][key]
        s = item["stream"]
        lines.append(f"| {key} | {s['tokens']:,} | {s['merges']:,} | {s['bytes']:,} | "
                     f"{'Yes' if item['direct'] else 'No'} |")
    if "time" in records:
        lines += ["","## Paired measurements","",
                  "[Raw launches](raw/pieces171-time.json.gz) · [Transcript](raw/pieces171-time.log.gz)","",
                  "A disables direct decoding. B uses the candidate default. Each model has 16 pairs. "
                  "Time columns show medians. The paired ratio is the median of A divided by B, so values above one "
                  "favor B. AB and BA split that ratio by which setting ran first. Overall divides summed times.","",
                  "| Model | Interval | A ms | B ms | Paired ratio | B wins | AB | BA | Overall |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for key in MODELS:
            for field,label,scale in (("load_us","Vocabulary",1000),("whole_ms","Checker",1)):
                s = records["time"]["summary"][key][field]
                lines.append(f"| {key} | {label} | {s['plain']/scale:.3f} | {s['auto']/scale:.3f} | "
                             f"{s['paired']:.4f}× | {s['wins']}/16 | {s['plain_first']:.4f}× | "
                             f"{s['auto_first']:.4f}× | {s['combined']:.4f}× |")
        lines += ["","The checker also serializes the full vocabulary. Neither clock measures generation "
                  "or time to first answer. These runs use recently read model files on one Linux machine."]
    return ("\n".join(lines)+"\n").encode()


archive.manifest,archive.name,archive.replay,archive.report = manifest,name,replay,report

if __name__=="__main__":
    archive.main(folder=HERE)
