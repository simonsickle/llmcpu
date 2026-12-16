"""Replay the fixed and queued Q4_K strip comparisons."""
import json
from pathlib import Path
from statistics import median
import sys
from unittest.mock import patch

import build
from build import digest, need, four, FOUR

HERE = Path(__file__).resolve().parent
if not (HERE/"schedule.py").is_file():
    sys.path[:0] = [str(HERE.parent/s) for s in ("proof","candidate")]
import native
import schedule

BASE = "79d15e12c6b4895d97a7bf9c78238d9577ca5f3c4378916488bdb7d9e73bcab2"
CAPS = four.ROOT/"results/desktop/grammar-qwen/forecast/stream/command/after.sha256"
EDITED = {"src/desktop/dispatch.cpp","src/desktop/matrix.cpp","src/desktop/tiles.hpp","tests/q4raw.inc"}
CASES = four.CASES
archive = four.archive
archive.HERE = HERE if (HERE/"patch.py").is_file() else HERE.parent/"candidate"
archive.TOOLS = ("README.md","build.py","collect.py","test_collect.py","schedule.py","test_schedule.py",
                 "patch.py","native.py")
previous = (FOUR/"captures.json").read_bytes()
need(digest(previous)=="a35a0f06796261425a4bf4ae4115711ee444b02cddcde1994dabacded63e8095","Prior results changed")
checks = json.loads(previous)["captures"]


def manifest(meta, link, source=None, history=False):
    # This parent already shipped the four-row code and two independent
    # launcher edits. Every other file must retain its original hash.
    need(meta["base.txt"]==(BASE+"\n").encode(),"Wrong parent commit")
    caps = CAPS.read_bytes()
    need(digest(caps)=="ee95460fa4581f4a391f81948e3c143d2472ac6e13f8f24a9d7277797366038e","Launcher edits changed")
    parent = schedule.table((FOUR/"source.sha256").read_bytes()) | schedule.table(caps)
    need(len(parent)==352 and schedule.ledger(parent)==meta["parent.sha256"],"Wrong parent sources")
    with patch.multiple(four,EDITED=EDITED,native=native,gemv=schedule), patch.object(four.build,"receipt",build.receipt):
        record = four.manifest(meta,link,source,history)
    build.changed(meta["build.json"])
    return record


def name(key, ext):
    return f"work150-{key}.{ext}"


def verify_times(doc):
    # Keep the independently checked clock definitions from the original
    # four-row comparison. Translate only the setting names for that checker.
    arms = {"fixed":"plain","queue":"x4"}
    renames = arms | {k+"_first":v+"_first" for k,v in arms.items()}
    runs = []
    for run in doc["launches"]:
        need(run["arm"] in arms,"Unexpected scheduler")
        runs.append(run | {"arm":arms[run["arm"]]})
    normalized = {}
    for task,metrics in doc["summary"].items():
        normalized[task] = {}
        for key,fields in metrics.items():
            need(set(fields)==set(renames)|{"ratios","wins","paired","overall"},"Unexpected timing fields")
            normalized[task][key] = {renames.get(k,k):v for k,v in fields.items()}
    four.verify_times({"launches":runs,"summary":normalized})

    # Each launch has 47 + 63 inter-token intervals. Keep request boundaries,
    # the first-token wait and the stream terminator outside the distribution.
    pauses = {k:[] for k in arms}
    for run in doc["launches"]:
        gaps = []
        for row in run["rows"]:
            if row["name"]!="warm":
                c = row["clock"][1:-1]
                gaps.extend(y-x for x,y in zip(c,c[1:]))
        need(len(gaps)==110 and all(x>=0 for x in gaps),"Missing or negative token interval")
        gaps.sort()
        pauses[run["arm"]].append((gaps[104],gaps[-1]))
    out = {}
    for i,metric in enumerate(("p95","max")):
        a,b = ([p[i] for p in pauses[k]] for k in ("fixed","queue"))
        need(min(a+b)>0,"Undefined pause ratio")
        ratios = [x/y for x,y in zip(a,b)]
        out[metric] = dict(fixed=median(a),queue=median(b),ratios=ratios,paired=median(ratios),
                           fixed_first=median(ratios[j] for j in (0,3,4)),
                           queue_first=median(ratios[j] for j in (1,2,5)),
                           overall=sum(a)/sum(b),wins=sum(x>y for x,y in zip(a,b)))
    return out


def verify_scores(key, s):
    expected = checks[key]["summary"]
    wide = int(key.endswith("-check"))
    for label in ("requests","prompts","outputs","fp32","eos"):
        need(s[label]==expected[label],"Different count for "+label)
    need(s["markers"]==dict(fixed=0,queue=wide),"Wrong queue activation")
    need(s["x4_markers"]==dict(fixed=wide,queue=wide),"Wrong four-row activation")


def replay(raw,pins):
    keys = [k for k in CASES if name(k,"json") in raw]
    need(keys and set(raw)=={name(k,e) for k in keys for e in ("json","log")},"Missing or unknown report")
    records = {}
    for key in keys:
        tag,phase = CASES[key]
        refs = []
        if phase=="time":
            for mode in ("check","avx2"):
                proof = tag+"-"+mode
                need(proof in records,"Missing "+proof)
                refs.append(raw[name(proof,"json")])
        doc = schedule.validate(raw[name(key,"json")],pins,*refs)
        need(doc["phase"]==phase and doc["config"]["model"]==schedule.MODELS[tag],"Model or phase mismatch")
        need(schedule.console(doc)==raw[name(key,"log")],"Transcript mismatch "+key)
        records[key] = dict(originals={name(key,e):digest(raw[name(key,e)]) for e in ("json","log")},
                            summary=doc["summary"])
        if phase=="time":
            records[key]["pauses"] = verify_times(doc)
        else:
            verify_scores(key,doc["summary"])
    return records


def report(records):
    lines = ["# Fixed and queued rows for a single mapped Q4_K input","",
             "[Method](README.md) · [All pairs](captures.json) · [Native checks](native.log) · [Build](build.json)","",
             "A uses fixed strips. B asks workers to take additional strips from a shared queue. "
             "Both request the same four-row dot products. Counts cover one setting, including the warm-up. "
             "The marker columns list first uses on A and B. Each CPU path must match its own "
             "[earlier score checks](../summary.md).","",
             "| Model | CPU path | Console | Prompt IDs | Output IDs | FP32 scores | Four rows A/B | Queue A/B |",
             "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for key,row in records.items():
        tag,phase = CASES[key]
        if phase=="time":
            continue
        label = "Automatic" if phase=="check" else "AVX2"
        s = row["summary"]
        x,q = s["x4_markers"],s["markers"]
        lines.append(f"| {schedule.MODELS[tag]} | [{label}](raw/{name(key,'json')}.gz) | "
                     f"[Log](raw/{name(key,'log')}.gz) | {s['prompts']:,} | {s['outputs']:,} | {s['fp32']:,} | "
                     f"{x['fixed']}/{x['queue']} | {q['fixed']}/{q['queue']} |")
    for key,row in records.items():
        tag,phase = CASES[key]
        if phase!="time":
            continue
        s = row["summary"]
        a,b = (110/s["total"]["body"][k] for k in ("fixed","queue"))
        lines += ["",f"## {schedule.MODELS[tag]} on three workers","",
                  f"[Raw timings](raw/{name(key,'json')}.gz) · [Log](raw/{name(key,'log')}.gz)","",
                  f"Across the two responses, A delivered {a:.2f} and B delivered {b:.2f} tokens/s "
                  "after the first tokens. This divides 110 by the median sum of first-to-last intervals. "
                  "Complete requests include the first wait and stream close. "
                  "The final two rows measure gaps between streamed tokens across both responses.","",
                  "A and B are separate medians. Paired is the median A/B ratio across six pairs. "
                  "AB and BA split it by launch order. Overall divides the A and B sums. "
                  "Above one favors B. A tie counts as zero wins.","",
                  "| Workload | Interval | A ms | B ms | Paired | B wins | AB | BA | Overall |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        metrics = [(four.TASKS[t],label,s[t][k]) for t in ("total","cache","brief") for k,label in four.METRICS.items()]
        metrics += [("Both requests",label,row["pauses"][k]) for k,label in (("p95","p95 gap"),("max","Longest gap"))]
        for task,label,m in metrics:
            lines.append(f"| {task} | {label} | {m['fixed']*1000:,.2f} | {m['queue']*1000:,.2f} | "
                         f"{m['paired']:.4f}× | {m['wins']}/{len(m['ratios'])} | "
                         f"{m['fixed_first']:.4f}× | {m['queue_first']:.4f}× | {m['overall']:.4f}× |")
    return ("\n".join(lines)+"\n").encode()


archive.name,archive.manifest,archive.replay,archive.report = name,manifest,replay,report


def main(argv=None,folder=HERE):
    four.main(argv,folder)


if __name__=="__main__":
    main()
