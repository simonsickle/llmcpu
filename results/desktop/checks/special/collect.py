"""Replay special-token index checks and both orders of the paired startup trials."""
import gzip
from io import BytesIO
from pathlib import Path
import subprocess as sp
import sys
import tarfile
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
if not (HERE/"index.py").is_file():
    sys.path[:0] = [str(HERE.parent/k) for k in ("proof","fast")]
import build
import index as r
import native
from build import digest

BASE = "1e4f4b0b2d56db651453a28d8126416de8f02ec4f53ad16c7b63d16cc8ab74a8"
PARENT = "07f3e28858280dd1a6569904a405e8ef182f5c2cf46cf341feaec8745906c2eb"
# The same checker, vocabulary payloads and pair order allow direct reuse
# of the original build, clock and append-only archive verifiers.
with patch.dict(sys.modules,{"pieces":r}):
    previous = build.helper("collect.py","6b9cd715f654858b0154c68907019e1fc8f5a3ad219fb354c343974f15e4800e")
archive,need = previous.archive,previous.need
ROOT,CHANGES = previous.ROOT,previous.CHANGES
MODELS,CASES = previous.MODELS,previous.CASES
archive.HERE = HERE if (HERE/"patch.py").is_file() else HERE.parent/"fast"
archive.TOOLS = ("README.md","collect.py","test_collect.py","index.py","test_index.py",
                 "build.py","patch.py","native.py","native.cpp")


def manifest(meta,_link,source=None,history=False):
    need(meta["base.txt"]==(BASE+"\n").encode() and digest(meta["parent.sha256"])==PARENT,"Changed parent")
    pins = meta["launch.sha256"]
    r.identity(pins)
    files = r.table(pins)
    parent,code,before,after = (r.table(meta[k+".sha256"]) for k in ("parent","source","before","after"))
    need(len(parent)==358 and set(before)==set(after)==CHANGES and parent|after==code
         and all(parent[k]==before[k]!=after[k] for k in CHANGES),"Unexpected vocabulary edits")
    need(files==code|{r.DRIVER:digest(Path(r.__file__).read_bytes()),r.BINARY:files[r.BINARY]},
         "Unbound driver or source")
    delta = gzip.decompress(meta["release.patch.gz"])
    headers = [s for s in delta.decode().splitlines() if s.startswith("diff --git ")]
    need(headers==[f"diff --git a/{k} b/{k}" for k in sorted(CHANGES)],"Unexpected patch targets")
    need(meta["native.log"]==native.expected(),"Native transcript changed")
    h = digest(meta["source.sha256"])
    previous.check_build(meta["build.json"],files,h,digest(delta))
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
    """Check short-model bypass, exact markers, prior payloads and both timing orders."""
    rows,summary = doc["launches"],doc["summary"]
    need(set(summary)==set(MODELS) and all(summary[k]["stream"]==r.STOCK[k] for k in MODELS),
         "Changed historical vocabulary")
    if doc["phase"]=="time":
        previous.independent(doc)
        return
    arms = ("stock","disabled","plain","direct","auto")
    need(len(rows)==len(MODELS)*len(arms),"Unexpected launch count")
    last = 0
    for i,key in enumerate(MODELS):
        large = key.startswith("qwen")
        need(summary[key]["direct"] is large and large==(r.STOCK[key]["tokens"]>=65536),"Wrong eligibility")
        for arm,row in zip(arms,rows[i*5:i*5+5],strict=True):
            start,stop = row["clock_ns"]
            need(row["model"]==key and row["arm"]==arm and row["exit"]==0 and row["stream"]==r.STOCK[key]
                 and row["load_us"]>0 and last<start<stop,"Wrong diagnostic launch")
            last = stop
            expected = []
            if large and arm in ("direct","auto"):
                expected.append("llmcpu indexed BPE specials")
            if large and arm in ("plain","direct","auto"):
                expected.append("llmcpu parallel BPE vocabulary")
            need(row["trace"]==expected,"Unexpected special-token dispatch")


def name(key,ext):
    return f"index194-{key}.{ext}"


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
    lines = ["# Indexing special tokens during vocabulary loading","",
             "[Method](README.md) · [Native checks](native.log) · [Build](build.json) · [Statistics](captures.json)","",
             "[Five settings per model](raw/index194-check.json.gz) · [Transcript](raw/index194-check.log.gz)","",
             "All five settings matched the full [historical vocabulary payload](../pieces/captures.json) for each model. "
             "The three Qwen vocabularies exercise the index. The smaller vocabularies serve as controls.","",
             "| Model | Tokens | Merges | Payload bytes | Index eligible |",
             "| --- | ---: | ---: | ---: | --- |"]
    for key in MODELS:
        item = records["check"]["summary"][key]
        s = item["stream"]
        lines.append(f"| {key} | {s['tokens']:,} | {s['merges']:,} | {s['bytes']:,} | "
                     f"{'Yes' if item['direct'] else 'No'} |")
    if "time" in records:
        lines += ["","## Paired measurements","",
                  "[Raw launches](raw/index194-time.json.gz) · [Transcript](raw/index194-time.log.gz)","",
                  "A disables the index. B uses the candidate default. Each model has 16 pairs. "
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
