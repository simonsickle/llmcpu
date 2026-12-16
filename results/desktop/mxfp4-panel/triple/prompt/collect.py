"""Replay GPT-OSS prompt work, committed vocabulary scores and paired request timings."""
import gzip
from io import BytesIO
from pathlib import Path
import re
from statistics import median
import subprocess as sp
import sys
import tarfile
from types import ModuleType
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
if not (HERE/"prompt.py").is_file():
    sys.path[:0] = [str(HERE.parent/k) for k in ("proof","native")]
import build
import prompt as r
import native
from prompt import digest,need

BASE = "4d03b4ab4114f390ef38d9e6547fef741565fc7c6467e041dfa5835790ada62a"
PARENT = "d5cd26ceda6263c55627638f04131ec1db29e4392d204c8f5b3420e3c2188631"
CHANGED = {"src/desktop/"+k for k in ("CMakeLists.txt","dispatch.cpp","experts.inc","kquants_vl.S","rows.h")}
CHANGED.add("tests/mxrows.inc")
ADDED = {"src/desktop/mxtriple_512.hpp":"b81c160666e60f7261ed044b747e091713abd4cd5b71baa28195c28fb65e285d",
         "src/desktop/mxtriple_512.inc":"e1370117270df86c8fb13f4d2e268cf6ed9fb9d600c33bdc3e180ee9c44ceb51"}
HELPER = Path("results/desktop/batching/prefix-blocks/dense/partial/collect.py")
ROOT = next(p for p in HERE.parents if (p/HELPER).is_file())
TRIAL = ROOT/"results/desktop/mxfp4-panel/triple"
CASES = ("check","avx2","time")
ARMS = ("plain","triple")
LENGTHS = (128,767)
VOCAB = 201088
MARK = "llmcpu MXFP4 triple AVX-512 VNNI"
INTERVALS = dict(first_ms="First token",prompt_ms="Server prompt",wall_ms="Complete request",
                 body_ms="First to last token",decode_ms="Server decode")


def load(path,expected):
    body = path.read_bytes()
    need(digest(body)==expected,"Different verifier "+path.name)
    mod = ModuleType(path.stem)
    mod.__file__ = str(path)
    exec(compile(body,mod.__file__,"exec"),mod.__dict__)
    return mod


def screening():
    """Recheck the criterion for trying the 16-position product on a model."""
    d = TRIAL/"groups"
    probe = load(d/"summarize.py","754f92bdf289273e6b681d297f4f52c0765f89eca3edb872cf4b970839bee054")
    results = probe.compare(d/"time",d/"native")
    pairs = probe.tsv(results).encode()
    need(probe.gate(results)[0] and pairs==(d/"pairs.tsv").read_bytes() and
         digest(pairs)=="fc20b946f44f3cdb3147aa9a6d6a21f3c95f717bc6558c0afd7c7e17ef9523dd" and
         probe.summary(results)==(d/"summary.md").read_text(),"Unexpected screening evidence")
    return digest(pairs)


SCREEN = screening()
with patch.dict(sys.modules,{"partial":r}):
    archive = load(ROOT/HELPER,"6f3b3fb15239b1e72d380ee24b48049ed9c7d110421c4441fe8b044279a3ee5d")
archive.HERE = HERE if (HERE/"patch.py").is_file() else HERE.parent/"kernel"
archive.INPUTS = dict(pins="launch.sha256",parent="parent.sha256",code="source.sha256",
                      before="before.sha256",after="after.sha256",patch="release.patch.gz",
                      link="base.txt",native="native.log",build="build.json")
archive.TOOLS = ("README.md","collect.py","test_collect.py","prompt.py","test_prompt.py",
                 "build.py","patch.py","native.py","check.cpp")
archive.CASES = CASES


def manifest(meta,_link,source=None,history=False):
    need(meta["base.txt"]==(BASE+"\n").encode() and digest(meta["parent.sha256"])==PARENT,"Different parent")
    pins = meta["launch.sha256"]
    r.identity(pins)
    files = r.table(pins)
    parent,code,before,after = (r.table(meta[k+".sha256"]) for k in ("parent","source","before","after"))
    need(len(parent)==358 and set(before)==CHANGED and set(after)==CHANGED|ADDED.keys()
         and not ADDED.keys()&parent.keys() and parent|after==code
         and all(parent[k]==before[k]!=after[k] for k in CHANGED),"Expected six edits and two new files")
    for k,h in ADDED.items():
        need(code[k]==h==digest((TRIAL/("triple"+Path(k).suffix)).read_bytes()),"Different kernel "+k)
    need(files==code|{r.DRIVER:digest(Path(r.__file__).read_bytes()),r.BINARY:files[r.BINARY]},
         "Different source or driver")
    delta = gzip.decompress(meta["release.patch.gz"])
    targets = [s for s in delta.decode().splitlines() if s.startswith("diff --git ")]
    need(targets==[f"diff --git a/{k} b/{k}" for k in sorted(after)],"Unexpected patch targets")
    need(meta["native.log"]==native.expected(),"Native evidence changed")
    h = digest(meta["source.sha256"])
    build.check_build(meta["build.json"],files,h,digest(delta))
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
    return dict(base=BASE,parent=PARENT,source=h,screen=SCREEN,driver=files[r.DRIVER],server=files[r.BINARY],
                launch=digest(pins),patch=digest(delta),build=digest(meta["build.json"]),native=digest(meta["native.log"]))


def clocks(doc):
    """Recompute every paired interval and order split from stream deliveries."""
    stats = doc["summary"]["metrics"]
    need(set(stats)==set(map(str,LENGTHS)),"Wrong lengths")
    for n in LENGTHS:
        rows = [e for e in doc["rows"] if e["n"]==n and e["pair"]>=0]
        need(len(rows)==12 and set(stats[str(n)])==set(INTERVALS),"Missing pairs or clocks")
        pairs = []
        for i,first in enumerate("ABBAAB"):
            a,b = rows[2*i:2*i+2]
            need(a["pair"]==b["pair"]==i and (a["place"],b["place"])==(0,1)
                 and (a["arm"],b["arm"])==(ARMS if first=="A" else ARMS[::-1]),"Unexpected order")
            values = {}
            for e in (a,b):
                c = e["clocks"]
                t = c["arrival_ns"]
                need(len(t)==8 and t==sorted(t) and 0<t[0]<t[-1]<=c["wall_ns"],"Delivery times")
                values[e["arm"]] = dict(first_ms=t[0]/1e6,body_ms=(t[-1]-t[0])/1e6,
                                        wall_ms=c["wall_ns"]/1e6,prompt_ms=c["prompt_ms"],decode_ms=c["decode_ms"])
            pairs.append(values)
        for field in INTERVALS:
            a,b = ([e[k][field] for e in pairs] for k in ARMS)
            need(min(a+b)>0,"Nonpositive time")
            ratios = [x/y for x,y in zip(a,b,strict=True)]
            expected = dict(plain_ms=median(a),triple_ms=median(b),ratios=ratios,median_ratio=median(ratios),
                            combined=sum(a)/sum(b),wins=sum(x>y for x,y in zip(a,b,strict=True)),
                            plain_first=median(ratios[j] for j in (0,3,4)),
                            triple_first=median(ratios[j] for j in (1,2,5)))
            need(stats[str(n)][field]==expected,"Paired statistics disagree "+field)


def independent(doc):
    """Recount work and the first successful dispatch, distinct from kernel coverage."""
    timed = doc["phase"]=="time"
    fallback = doc["phase"]=="avx2"
    s = doc["summary"]
    output = 2 if fallback else 8
    shape = [(n,-1) for n in ((16,256) if fallback else (16,*LENGTHS))]
    if timed:
        shape.extend((n,i) for n in LENGTHS for i in range(6))
    generated = len(shape)*output
    totals = (len(shape),sum(n for n,_ in shape),0,generated,0 if timed else generated*VOCAB)
    need(tuple(s[k] for k in ("requests","prompt","cached","generated","fp32"))==totals,"Work totals")
    need(len(doc["rows"])==2*len(shape),"Unexpected request count")
    outputs = {}
    first = None
    for arm in ARMS:
        rows = [e for e in doc["rows"] if e["arm"]==arm]
        need([(e["n"],e["pair"]) for e in rows]==shape,"Prompt or repeat count")
        points = [e["n"] for e in rows if e["triple"]]
        expected = int(arm=="triple" and not fallback)
        need(len(points)==expected and doc["launches"][arm]["kernels"].count(MARK)==expected,"Dispatch count")
        if expected:
            first, = points
            need(first in LENGTHS,"Unexpected first use")
        for e in rows:
            n = e["n"]
            need(e["prompt_n"]==n and e["cached"]==0 and e["predicted_n"]==output and e["stop"]=="limit",
                 "Unexpected prompt or output length")
            need(not e["triple"] or e["pair"]==-1,"Late dispatch")
            hashes = [e[k] for k in ("input_sha256","output_sha256","text_sha256")]
            scores = e["scores"]
            need(len(scores)==(0 if timed else output) and all(re.fullmatch("[0-9a-f]{64}",h) for h in hashes+scores),
                 "Output or score coverage")
            need(outputs.setdefault(n,hashes+scores)==hashes+scores,"Different inputs, outputs or scores")
    if timed:
        clocks(doc)
    return first


def name(key,ext):
    return f"mx205-{key}.{ext}"


def replay(raw,pins):
    keys = [k for k in CASES if name(k,"json") in raw]
    need(keys and tuple(keys)==CASES[:len(keys)] and set(raw)=={name(k,e) for k in keys for e in ("json","log")},
         "Missing earlier proof or unexpected files")
    records = {}
    for key in keys:
        refs = [raw[name(k,"json")] for k in CASES[:2]] if key=="time" else []
        doc = r.validate(raw[name(key,"json")],pins,*refs)
        need(doc["phase"]==key and r.console(doc)==raw[name(key,"log")],"Phase or transcript changed")
        records[key] = dict(originals={name(key,e):digest(raw[name(key,e)]) for e in ("json","log")},
                            summary=doc["summary"],first_use=independent(doc))
    return records


def report(records):
    lines = ["# GPT-OSS 20B prompt processing on three CPU workers","",
             "[Method](README.md) · [Build](build.json) · [Native checks](native.log) · [Statistics](captures.json)","",
             "A uses the normal mapped MXFP4 path. B permits the three-row kernel for experts with at least 32 "
             "positions. All corresponding outputs matched on token IDs and text digests within each CPU path. "
             "Score checks matched at every generated position. Totals cover one setting, including warm-up. "
             "First use identifies the prompt length at which the server first reported B’s kernel.","",
             "| Run | Log | Requests | Input IDs | Output IDs | FP32 values checked | First use |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for k,entry in records.items():
        s = entry["summary"]
        label = {"check":"AVX-512 check","avx2":"AVX2 check","time":"Timing"}[k]
        lines.append(f"| [{label}](raw/{name(k,'json')}.gz) | [Log](raw/{name(k,'log')}.gz) | "
                     f"{s['requests']} | {s['prompt']:,} | {s['generated']} | {s['fp32']:,} | "
                     f"{entry['first_use'] or 'None'} |")
    if "time" in records:
        stats = records["time"]["summary"]["metrics"]
        lines += ["","## Repeated requests without prompt reuse","",
                  "Rates divide the input length by median server prompt time in seconds. First-token waits "
                  "start at request submission. Both servers were already running.","",
                  "| Prompt | A tokens/s | B tokens/s | A first token, s | B first token, s |",
                  "| ---: | ---: | ---: | ---: | ---: |"]
        for n in LENGTHS:
            d = stats[str(n)]
            p,t = d["prompt_ms"],d["first_ms"]
            lines.append(f"| {n} | {n*1000/p['plain_ms']:.2f} | {n*1000/p['triple_ms']:.2f} | "
                         f"{t['plain_ms']/1000:.3f} | {t['triple_ms']/1000:.3f} |")
        lines += ["","Times are separate medians in milliseconds. Ratios divide A time by B time within each "
                  "pair. Above one favors B. Order columns split those paired medians by request order. "
                  "Overall divides the sums of all six times for each setting.","",
                  "| Prompt | Interval | A ms | B ms | Paired ratio | B wins | A first | B first | Overall |",
                  "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for n in LENGTHS:
            for field,label in INTERVALS.items():
                d = stats[str(n)][field]
                lines.append(f"| {n:,} | {label} | {d['plain_ms']:,.2f} | {d['triple_ms']:,.2f} | "
                             f"{d['median_ratio']:.4f}× | {d['wins']}/6 | {d['plain_first']:.4f}× | "
                             f"{d['triple_first']:.4f}× | {d['combined']:.4f}× |")
        lines += ["","These are complete model requests. Weights can move in and out of memory between requests. "
                  "The kernel’s first-use marker cannot measure its share of the work."]
    return ("\n".join(lines)+"\n").encode()


archive.manifest,archive.name,archive.replay,archive.report = manifest,name,replay,report


if __name__=="__main__":
    archive.main(folder=HERE)
