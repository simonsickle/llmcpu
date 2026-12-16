"""Verify the 16×8 prefill experiment and recompute timing statistics from the raw clocks."""
import json
from math import isclose
from pathlib import Path
from statistics import median
import sys
from unittest.mock import patch

import build
from build import four, need

HERE = Path(__file__).resolve().parent
if not (HERE/"prefill.py").exists():
    sys.path[:0] = [str(HERE.parent/k) for k in ("proof","fold")]
import native
import prefill

EDITED = {"src/desktop/fold4.cpp","src/desktop/fold4_512.inc","tests/fold4.inc"}
SHORT = ("8","16","24","32")
LONG = ("128","256","512","697")
LENGTHS = SHORT+LONG
GROUPS = {"total":LENGTHS,"short":SHORT,"long":LONG} | {n:(n,) for n in LENGTHS}
METRICS = {"prefill":"Server prompt","first":"First token","wall":"Request"}
CASES = four.CASES


def name(key, ext):
    return f"fold141-{key}.{ext}"


def manifest(meta, link, source=None, history=False):
    # Reuse the complete source inventory, server binding and dual patch
    # reconstruction. Only the three edits, driver and native inputs change.
    with patch.multiple(four, EDITED=EDITED, gemv=prefill, native=native), \
            patch.object(four.build,"UNITS",build.UNITS):
        result = four.manifest(meta,link,None,history)
    build.check(meta["build.json"],result["server"],result["source"],result["patch"])
    if source:
        prefill.snapshot(source.resolve(),meta["launch.sha256"])
        need(build.receipt(source,result["source"],result["patch"])==meta["build.json"],"Build changed")
    return result


def verify_times(doc):
    # Reconstruct elapsed times directly from the client and server clocks.
    # Each arm in a launch pair must run the same collection of input lengths.
    runs = doc["launches"]
    order = "AB" "BA" "BA" "AB" "AB" "BA"
    need(len(runs)==len(order) and doc["summary"].keys()==GROUPS.keys(), "Missing timings")
    trials = []
    for i,run in enumerate(runs):
        need(run["arm"]==("plain" if order[i]=="A" else "w16") and run["pair"]==i//2+1,"Pair order")
        values = {}
        for row in run["rows"]:
            k = row["name"]
            if k=="warm":
                continue
            need(k in LENGTHS and k not in values and len(row["ids"])==int(k)==row["prompt_n"] and
                 row["cache_n"]==0, "Wrong prompt length or cache hit")
            c = row["clock"]
            values[k] = dict(first=c[1]-c[0],wall=c[-1]-c[0],prefill=row["prompt_ms"]/1000)
            need(0<values[k]["first"]<values[k]["wall"] and values[k]["prefill"]>0,"Invalid elapsed time")
        need(values.keys()==set(LENGTHS),"Missing prompt")
        trials.append(values)

    for label,group in GROUPS.items():
        totals = [{k:sum(r[n][k] for n in group) for k in METRICS} for r in trials]
        a,b = ([v for v,arm in zip(totals,order) if arm==want] for want in "AB")
        stats = doc["summary"][label]
        tokens = sum(map(int,group))
        need(tokens==stats["tokens"], "Input count "+label)
        for arm,times in (("plain",a),("w16",b)):
            rate = median(tokens/row["prefill"] for row in times)
            need(isclose(stats["tps"][arm],rate,rel_tol=1e-12),"Prompt rate "+label)
        for metric in METRICS:
            x,y = ([t[metric] for t in times] for times in (a,b))
            ratios = [u/v for u,v in zip(x,y,strict=True)]
            ab,ba = ([r for r,first in zip(ratios,order[::2]) if first==want] for want in "AB")
            expected = dict(plain=median(x),w16=median(y),paired=median(ratios),
                            plain_first=median(ab),w16_first=median(ba),overall=sum(x)/sum(y))
            got = stats[metric]
            need(len(got["ratios"])==6 and all(isclose(v,w,rel_tol=1e-12) for v,w in zip(got["ratios"],ratios))
                 and got["wins"]==sum(u>v for u,v in zip(x,y)) and
                 all(isclose(got[k],v,rel_tol=1e-12) for k,v in expected.items()),
                 "Paired timing "+label+" "+metric)


def replay(raw,pins):
    with patch.multiple(four, gemv=prefill, name=name, verify_times=verify_times):
        records = four.replay(raw,pins)
    for key,record in records.items():
        _,phase = CASES[key]
        if phase=="time":
            continue
        s = record["summary"]
        need(s["fp32"]==s["outputs"]*151936 and s["outputs"]>0 and
             s["markers"]==dict(plain=0,w16=int(phase=="check")), "Wrong score or marker count")
    return records


def report(records):
    lines = ["# Prompt processing with a 16×8 Q4_K tile","",
             "[Method](README.md) · [Statistics](captures.json) · [Build](build.json) · [Native checks](native.log)","",
             "A uses the existing kernel. B requests the transposed 16×8 tile. "
             "The two settings must match on every checked score and generated token within each CPU path. "
             "Counts cover one setting and include the warm-up. The extra 8- and 16-token probes "
             "repeat a subset of the automatic check and are excluded from these totals.","",
             "| Model | CPU selection | Console | Requests | Input IDs | Output IDs | FP32 scores | B marker |",
             "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for key,record in records.items():
        tag,phase = CASES[key]
        if phase=="time":
            continue
        s = record["summary"]
        label = "AVX2" if phase=="avx2" else "Automatic"
        lines.append(f"| {prefill.MODELS[tag]} | [{label}](raw/{name(key,'json')}.gz) | [Log](raw/{name(key,'log')}.gz) | "
                     f"{s['requests']} | {s['prompts']:,} | {s['outputs']:,} | {s['fp32']:,} | {s['markers']['w16']} |")
    for key,record in records.items():
        tag,phase = CASES[key]
        if phase!="time":
            continue
        s = record["summary"]
        lines += ["",f"## {prefill.MODELS[tag]} on three workers","",
                  f"[Timings](raw/{name(key,'json')}.gz) · [Console](raw/{name(key,'log')}.gz)","",
                  "Short includes 8, 16, 24 and 32 input tokens. Long includes 128, 256, 512 and 697. "
                  "Each rate is the median of the six launch rates, using input count divided by server prompt time. "
                  "Totals add the work and elapsed times within a launch. The warm-up is excluded.","",
                  "| Input | Tokens | A tokens/s | B tokens/s | Paired A/B time | B wins | A first | B first | Overall |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for label in GROUPS:
            r = s[label]
            lines.append(f"| {label} | {r['tokens']:,} | {r['tps']['plain']:.2f} | {r['tps']['w16']:.2f} | "
                         +comparison(r["prefill"]))
        lines += ["","The paired ratio is the median A/B elapsed time over six pairs. "
                  "A value above one favors B. Ties count as zero wins. The order columns separate pairs by first launch. "
                  "Overall divides the sums of all six times for A and B. The next table gives median times "
                  "in milliseconds. The first token and request intervals are measured by the client.","",
                  "| Input | Interval | A ms | B ms | Paired A/B | B wins | A first | B first | Overall |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for label in ("total","short","long"):
            for metric,title in METRICS.items():
                m = s[label][metric]
                lines.append(f"| {label} | {title} | {m['plain']*1000:,.2f} | {m['w16']*1000:,.2f} | "+comparison(m))
    return ("\n".join(lines)+"\n").encode()


def comparison(m):
    return (f"{m['paired']:.4f}× | {m['wins']}/6 | {m['plain_first']:.4f}× | "
            f"{m['w16_first']:.4f}× | {m['overall']:.4f}× |")


# The original writer validates existing compressed reports before admitting
# new captures and reconstructs every output file on a read-only replay.
archive = four.archive
archive.HERE = Path(native.__file__).resolve().parent
archive.TOOLS = ("README.md","build.py","collect.py","test_collect.py","prefill.py","test_prefill.py",
                 "patch.py","native.py","kernel.inc","check.cpp")
archive.name,archive.manifest,archive.replay,archive.report = name,manifest,replay,report


def main(argv=None,folder=HERE):
    four.main(argv,folder)


if __name__=="__main__":
    main()
