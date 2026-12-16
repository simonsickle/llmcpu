"""Replay dense Qwen slot assignments, historical answers, directory grades and response times."""
import csv
import json
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
if not (HERE/"office.py").is_file():
    sys.path[:0] = [str(HERE.parent/k) for k in ("proof","native")]
import build
import native
import office as r
from build import digest, need

SOURCE = "c8f7c5a624b8a75561fe77a7b169bdfdbf0820cbf466388d37fc99777795778f"
MODELS = {"q2":("Qwen2.5 1.5B",151936),"q3":("Qwen3 4B",151936)}
CASES = {f"{tag}-{phase}":(tag,phase) for phase in ("check","avx2","time") for tag in MODELS}
QUEUES = {"eight":"Revisits","edges":"Eviction"}

# The two studies use the same cache policy, slot trace and client clocks.
# Load a private copy of the earlier verifier with this study's driver.
with patch.dict(sys.modules,{"holds":r}):
    prior = r.helper(r.BASE/"interleaved/collect.py",
                     "71717c549391f17718eced82b6c86a507f1dbd8c68f4a79699f4e77544473af0")
prior.MODELS,prior.CHANGED,prior.check_build = MODELS,set(build.BEFORE),build.check_build
archive = prior.archive
archive.CASES = prior.CASES = CASES
archive.HERE = HERE if (HERE/"patch.py").is_file() else HERE.parent/"merge"
archive.TOOLS = ("README.md","build.py","collect.py","test_collect.py","patch.py","native.py",
                 "gates.cpp","office.py","test_office.py")
route,balance,METRICS,replay = prior.route,prior.balance,prior.METRICS,prior.replay
check_slots = prior.diagnostics


def manifest(meta,link,source=None,history=False):
    need(meta["base.txt"]==(build.BASE+"\n").encode() and digest(meta["parent.sha256"])==build.PARENT and
         digest(meta["source.sha256"])==SOURCE,"Different source revision")
    return prior.manifest(meta,link,source,history)


def name(key,ext):
    return f"desk208-{key}.{ext}"


def diagnostics(doc):
    check_slots(doc)
    m = doc["config"]
    with r.STAFF.open(encoding="utf-8",newline="") as f:
        directory = {name:dict(zip(("city","team","desk"),rest,strict=True))
                     for name,*rest in list(csv.reader(f,delimiter=";"))[1:]}
    for case in QUEUES:
        summary = doc["summary"][case]
        answers = summary["answers"]
        fields = r.q.QUESTIONS[:len(answers)]
        need([a["id"] for a in answers]==[name for _,name,_ in fields],"Unexpected lookup order")
        expected = [directory[name][key if case=="eight" else "city"] for _,name,key in fields]
        flags = [a["response"]==v and a["stop"]=="eos" for a,v in zip(answers,expected,strict=True)]
        r.same(summary["quality"],dict(expected=expected,exact=flags,correct=sum(flags)),"Directory grade")
    # Verify the one-slot contract against the actual earlier launch.
    # The common checks have already compared every logical row to four slots.
    first = doc["launches"][0]
    config = first["launch"].copy()
    config["slot"], = config.pop("slots")
    old = r.history(m)
    r.same(config,old["launch"],"Historical one-slot controls")
    need(doc["summary"]["eight"]["historical_sha256"]==r.HISTORICAL[m["key"],m["avx2"]] and
         first["stdout"]==old["stdout"] and first["prefix"]==old["prefix"],"Historical command")
    for new,reference in zip(first["rows"],old["rows"],strict=True):
        need(new["trace"]==reference["trace"] and new["ids"]==reference["ids"] and
             new["template"]==reference["template"],"Historical score, output ID or prompt")
    for e in doc["launches"]:
        states = e["launch"]["slots"]
        need(all(s.get("llmcpu_prefix_dense")==m["model"] for s in states),"Dense slot identity")
        pages = [x for x in e["markers"] if x.startswith("llmcpu KV pages ")]
        size = (224 if m["key"]=="q2" else 1152)*1024**2
        expected = [f"llmcpu KV pages {kind} {size} bytes" for kind in ("cleared","mapped")]
        need(pages==(expected if e["arm"]=="four" else []),"KV page capacity")


def quoted(text):
    escaped = json.dumps(text).replace("|","\\u007c").replace(chr(96),"\\u0060")
    return chr(96)+escaped+chr(96)


def report(records):
    lines = ["# Switching between directories with dense Qwen models","",
             "[Method](README.md) · [Build](build.json) · [Native checks](native.log) · "
             "[Answers and clocks](captures.json)","",
             "A keeps one prompt history. B keeps four. Both serve the same questions in input order. "
             "The eight-question queue revisits three directories. The seven-question queue tests eviction. "
             "An exact answer must end naturally and match the requested field, including case and whitespace.","",
             "For each check, A and B matched on prompt and output IDs, text, stops and full vocabulary "
             "score digests. The revisits also matched the [earlier input-order command](../../dense/window/README.md). "
             "Counts describe one setting. A high-water mark includes weights and other server allocations.","",
             "| Model | Check | Log | Queue | Exact | Prompt IDs | Output IDs | FP32 scores |",
             "| --- | --- | --- | --- | ---: | ---: | ---: | ---: |"]
    reuse,misses = [],{}
    for k,d in records.items():
        tag,phase = CASES[k]
        if phase=="time":
            continue
        isa = "AVX2" if phase=="avx2" else "AVX-512"
        for case,label in QUEUES.items():
            model = MODELS[tag][0]
            s = d["summary"][case]
            a,b = s["one"],s["four"]
            q = s["quality"]
            lines.append(f"| {model} | [{isa}](raw/{name(k,'json')}.gz) | [Log](raw/{name(k,'log')}.gz) | "
                         f"{label} | {q['correct']}/{len(q['exact'])} | {s['prompt']:,} | "
                         f"{s['generated']:,} | {s['fp32']:,} |")
            reuse.append(f"| {model} | {isa} | {label} | {a['total']:,} | {b['total']:,} | "
                         f"{s['prompt']-a['total']:,} | {s['prompt']-b['total']:,} | "
                         f"{a['peak_kib']/1024:,.1f} | {b['peak_kib']/1024:,.1f} |")
            for item,want,ok in zip(s["answers"],q["expected"],q["exact"],strict=True):
                if not ok:
                    key = model,label,item["id"],want,item["response"],item["stop"]
                    misses.setdefault(key,[]).append(isa)
    lines += ["","## Prompt tokens and peak server memory","",
              "| Model | CPU | Queue | A reused | B reused | A evaluated | B evaluated | A MiB | B MiB |",
              "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",*reuse]
    if misses:
        lines += ["","## Answers that missed the exact field","",
                  "Both settings returned each response shown. Quotes and escapes preserve whitespace.","",
                  "| Model | CPU | Queue | Name | Expected | Returned | Stop |","| --- | --- | --- | --- | --- | --- | --- |"]
        for (model,label,person,want,response,stop),paths in misses.items():
            lines.append(f"| {model} | {', '.join(paths)} | {label} | {person} | {quoted(want)} | {quoted(response)} | {stop} |")
    for tag,(model,_) in MODELS.items():
        k = tag+"-time"
        if k not in records:
            continue
        lines += ["",f"## {model} with eight questions","",
                  f"[Command clocks](raw/{name(k,'json')}.gz) · [Log](raw/{name(k,'log')}.gz)","",
                  "Times start at client launch except for the first-to-last interval. They mark complete "
                  "replies. Times are medians in milliseconds. The paired ratio is the median of four "
                  "A/B duration ratios. Above one favors B. Order columns show the median for "
                  "each launch order. Overall divides summed times.","",
                  "| Interval | A ms | B ms | Paired ratio | B wins | A first | B first | Overall |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for key,(title,_,_) in METRICS.items():
            s = records[k]["summary"][key]
            lines.append(f"| {title} | {s['one']:,.2f} | {s['four']:,.2f} | {s['paired']:.4f}× | "
                         f"{s['wins']}/4 | {s['one_first']:.4f}× | {s['four_first']:.4f}× | {s['combined']:.4f}× |")
    return ("\n".join(lines)+"\n").encode()


prior.diagnostics = diagnostics
archive.name = prior.name = name
archive.manifest,archive.report = manifest,report

if __name__=="__main__":
    archive.main(folder=HERE)
