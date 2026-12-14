"""Measure greedy DSpark state transitions on a common Inkling 2 target."""
import argparse
import json
import os
from pathlib import Path
import statistics
import time
from unittest.mock import patch

import bench_desktop as bench
import bench_projection as projection
import local


def validate(record):
    mode, rank = record["chain"], record["rank"]
    if (mode not in ("off","check","direct") or rank not in (0,-2) or record["shadow"] or
            record["name"]!="inkling2" or record["model"]!=local.MODELS["inkling2"]):
        raise ValueError("Wrong DSpark experiment")
    lines=record["evidence"]
    bench.evidence("cpu",lines)
    if rank==-2:
        projection.check_recent(record)
    elif record["projection"] or any("DSpark recent" in s for s in lines):
        raise ValueError("Unexpected DSpark shortlist")
    direct="llmcpu DSpark greedy AVX2"
    checked="llmcpu DSpark transition checked 200058"
    if ((direct in lines)!=(mode=="direct") or (checked in lines)!=(mode=="check") or
            any(s.startswith("llmcpu DSpark transition") and s!=checked for s in lines)):
        raise ValueError("Missing or conflicting DSpark transition evidence")
    for case in record["cases"]:
        if not case["trials"] or case["median"]!=bench.summary(case["trials"]):
            raise ValueError("Invalid DSpark measurements")
        for t in case["trials"]:
            tm=t["timings"]
            if (tm.get("cache_n",0) or tm["predicted_n"]!=case["outputs"] or tm["prompt_n"]!=case["inputs"] or
                    not 0<tm.get("draft_n",0) or not 0<=tm.get("draft_n_accepted",-1)<=tm["draft_n"] or
                    not 0<t["ttft_s"]<=t["wall_s"]):
                raise ValueError("Invalid or cached request")
    return lines.count(checked)


def signature(t):
    return t["output_sha256"],t["timings"]["draft_n"],t["timings"]["draft_n_accepted"]


def render(folder):
    data={}
    for path in folder.glob("*.json"):
        record=json.loads(path.read_text(encoding="utf-8"))
        validate(record)
        key=record["rank"],record["chain"]
        if key in data:
            raise ValueError("Duplicate experiment")
        data[key]=record
    if not data:
        raise ValueError("No DSpark measurements")
    lines=["# Greedy transitions in the Inkling 2 draft", "",
           "Inkling's DSpark block conditions each prediction on the previous winner. "
           "The direct path reads the same scores and selects the last maximum in AVX2. "
           "The reference also constructs a distribution over 64 tokens for stochastic decoding. "
           "The check builds both paths, compares each intermediate ID and returns the original ID.", "",
           "Every measured request evaluates its entire prompt after a separate warm-up. Times are medians "
           "in seconds, gaps are in milliseconds, and decode rate excludes prompt work. Engines run in "
           "separate blocks. The output comparison also requires the same numbers of proposed and "
           "accepted tokens within each vocabulary setting. The recent list can change proposals.", ""]
    for rank in sorted({k[0] for k in data},reverse=True):
        records=[data.get((rank,m)) for m in ("off","check","direct")]
        if not all(records):
            raise ValueError("Each setting needs the original, checked and direct graphs")
        ref,shadow,direct=records
        controls=("weights","batch","mask","threads","draft_tokens","projection")
        if any(r[k]!=ref[k] for r in records[1:] for k in controls):
            raise ValueError("Inconsistent controls")
        count=validate(shadow)
        lines += ["## "+("Recent candidate list" if rank else "Full draft vocabulary"), "",
                  f"The check matched {count:,} intermediate choices. Each block proposes up to "
                  f"{ref['draft_tokens']} tokens.", "",
                  "| Input → output | Graph | TTFT | Gap p95 | Gap max | Decode t/s | End | Speedup | Accepted | Same |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for orig,checked,fast in zip(*(r["cases"] for r in records),strict=True):
            if any(orig[k]!=x[k] for x in (checked,fast) for k in ("case","inputs","outputs","input_sha256")):
                raise ValueError("Mismatched prompts")
            if len(orig["trials"])!=len(fast["trials"]):
                raise ValueError("Unpaired timings")
            expected=signature(orig["trials"][0])
            for case in (orig,checked,fast):
                if any(signature(t)!=expected for t in case["trials"]):
                    raise ValueError("Changed output or acceptance count")
            for case,label in ((orig,"original"),(fast,"AVX2")):
                m,ts=case["median"],case["trials"]
                gap=statistics.median(t["itl_max_ms"] for t in ts)
                lines.append(f"| {case['case']} → {case['outputs']} | {label} | {m['ttft_s']:.3f} | "
                             f"{m['itl_p95_ms']:.1f} | {gap:.1f} | {m['predicted_per_second']:.2f} | "
                             f"{m['wall_s']:.3f} | {orig['median']['wall_s']/m['wall_s']:.2f}× | "
                             f"{expected[2]}/{expected[1]} | {len(ts)}/{len(ts)} |")
        lines.append("")
    return "\n".join(lines)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs",nargs="+",default=["32","copy","code","zh"])
    parser.add_argument("--outputs",type=int,default=64)
    parser.add_argument("--trials",type=int,default=3)
    parser.add_argument("--draft-tokens",type=int,default=4)
    parser.add_argument("--keep",type=int,default=4096)
    parser.add_argument("--ranks",nargs="+",type=int,choices=[0,-2],default=[0,-2])
    parser.add_argument("--out",type=Path,default=local.ROOT/"local-runs"/time.strftime("spark-%Y%m%d-%H%M%S"))
    parser.add_argument("--report",type=Path)
    args=parser.parse_args()
    if args.report:
        args.report.write_text(render(args.out),encoding="utf-8")
        return
    if not 2<=args.draft_tokens<=7 or not 4<=args.outputs<=2048 or args.trials<1:
        parser.error("Use 2–7 draft tokens, 4–2048 output tokens and positive trials.")
    args.out.mkdir(parents=True,exist_ok=True)
    trials=args.trials
    for rank in args.ranks:
        for mode,flag in (("check","check"),("off","0"),("direct","1")):
            path=args.out/f"{rank}-{mode}.json"
            if path.exists():
                raise FileExistsError(path)
            args.trials=1 if mode=="check" else trials
            print("Inkling DSpark",mode,rank,flush=True)
            with patch.dict(os.environ,{"LLMCPU_DSPARK_CHAIN":flag}):
                r=projection.run("inkling2",rank,False,args)
            r["chain"]=mode
            validate(r)
            path.write_text(json.dumps(r,indent=2)+"\n",encoding="utf-8")
    print(render(args.out),flush=True)


if __name__=="__main__":
    main()
