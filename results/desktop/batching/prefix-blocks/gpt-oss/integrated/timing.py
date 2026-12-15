"""Four independent pairs of one-slot CPU launches, admitted only after exact score checks."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median
import sys

import cases
from cases import a
import gate
import study

ORDER = ("recompute", "reuse", "reuse", "recompute", "reuse", "recompute", "recompute", "reuse")


def protocol(proof, fixture):
    scores, pin = gate.validate(proof, fixture)
    a.need(scores["result"]["passed"] is True, "A passing score proof is required")
    scenario = scores["meta"]["scenario"]
    a.need(scenario in ("directory", "chat"), "Use a natural directory or ordinary chat proof")
    a.need(all(n == 0 or n % 256 == 0 for n in scores["result"]["cache_n"]) and
           min(scores["result"]["cache_n"][1:]) > 0, "Expected shared document hits")
    identity = dict(proof_sha256=pin, protocol_sha256=sha256(Path(__file__).read_bytes()).hexdigest(), order=list(ORDER))
    return scores, identity


def positive(n, allow_zero=False):
    return type(n) in (float,int) and math.isfinite(n) and (n >= 0 if allow_zero else n > 0)


def phases(launch):
    rows = launch["rows"]
    durations = [r["times"] for r in rows]
    setup, wall = launch["startup"], launch["wall"]
    a.need(positive(setup) and positive(wall), "Startup or sequence duration")
    for i, t in enumerate(durations):
        a.keys(t, "wall first prompt_ms generation_ms")
        a.need(all(positive(t[k]) for k in ("wall","first","prompt_ms")) and positive(t["generation_ms"], True),
               ("Invalid clock", i))
        a.need(t["first"] <= t["wall"] and t["prompt_ms"] <= 1000*t["first"]+2 and
               t["prompt_ms"] + t["generation_ms"] <= 1000*t["wall"]+2, ("Inconsistent clocks",i))
    a.need(sum(t["wall"] for t in durations) <= wall + 1e-6, "Sequence shorter than its requests")
    return dict(sequence=wall, setup_plus_sequence=wall+setup, later=sum(t["wall"] for t in durations[1:]),
                later_first=sum(t["first"] for t in durations[1:]),
                later_prompts=sum(t["prompt_ms"] for t in durations[1:])/1000,
                later_generation=sum(t["generation_ms"] for t in durations[1:])/1000,
                first_request=durations[0]["wall"], setup=setup)


def summarize(pairs, name):
    fresh = [p["recompute"][name] for p in pairs]
    reuse = [p["reuse"][name] for p in pairs]
    ratios = [f/r for f,r in zip(fresh,reuse,strict=True)]
    ratio = median(ratios)
    blocks = [sum(fresh[i:i+2])/sum(reuse[i:i+2]) for i in (0,2)]
    return dict(recompute_s=median(fresh), reuse_s=median(reuse), paired_ratio=ratio, wins=sum(r>1 for r in ratios),
                mad=median(abs(r-ratio) for r in ratios), paired=ratios, adjacent=blocks,
                recompute_first=median([ratios[0],ratios[3]]), reuse_first=median(ratios[1:3]))


def evaluate(doc, scores, identity, fixture):
    gate.metadata(doc["meta"],True)
    a.equal(doc["protocol"],identity,"Different timing protocol or proof")
    a.equal(doc["meta"],dict(scores["meta"],timed=True),"Different timings and score proof configuration")
    a.equal(doc["inputs"],scores["inputs"],"Text inputs or tokenization changed")
    inputs_sha = a.digest(doc["inputs"])
    plans = cases.plans(doc["meta"]["scenario"], doc["inputs"], fixture)
    reference, _ = gate.trace(scores["launches"][0],"original",plans,False,inputs_sha)
    pairs = []
    for i,(arm,run) in enumerate(zip(ORDER,doc["launches"],strict=True)):
        answers, misses = gate.trace(run,arm,plans,True,inputs_sha)
        a.need(not misses,("Cache misses",i,misses))
        delta = gate.compare([dict(row,scores=[]) for row in reference],answers)
        a.need(not delta, ("Outputs changed during timings",i,delta))
        if not i % 2:
            pairs.append({})
        pairs[-1][arm] = phases(run)
    summary = {name:summarize(pairs,name) for name in pairs[0]["reuse"]}
    return dict(scenario=doc["meta"]["scenario"], pairs=pairs, summary=summary)


def validate(path,proof,fixture):
    scores, identity = protocol(proof,fixture)
    raw = path.read_bytes()
    report = a.parse(raw)
    a.need("invalid" not in report,report.get("invalid"))
    a.keys(report,"meta launches inputs protocol result")
    a.equal(report["result"],evaluate(report,scores,identity,fixture),"Different timings summary")
    return report,sha256(raw).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command",required=True)
    run = commands.add_parser("run")
    study.options(run)
    check = commands.add_parser("check")
    check.add_argument("report",type=Path)
    check.add_argument("--fixture",type=Path,default=a.FIXTURE)
    for cmd in (run, check):
        cmd.add_argument("--proof",type=Path,required=True)
    args = p.parse_args()
    if args.command == "run":
        args.fixture = args.repo/a.FIXTURE
        scores, identity = protocol(args.proof,args.fixture)
        args.scenario = scores["meta"]["scenario"]
        report = dict(launches=[],protocol=identity)
        args.report = args.out
        with args.out.open("xb") as stream:
            try:
                study.collect(args,report,ORDER,timed=True)
                report["result"] = evaluate(report,scores,identity,args.fixture)
            except Exception as exc:
                report["invalid"] = f"{type(exc).__name__}: {exc}"
            finally:
                stream.write(json.dumps(report,ensure_ascii=False,allow_nan=False,separators=(",",":")).encode()+b"\n")
    doc,pin = validate(args.report,args.proof,args.fixture)
    print("VERIFIED",args.report,pin,json.dumps(doc["result"]["summary"],sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("INVALID",str(exc),file=sys.stderr)
        sys.exit(2)
