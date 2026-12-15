"""Validate retained HTTP evidence without touching a model, server or GPU."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from protocol import ARMS, paired, require, validate


def scores(doc):
    print("  scores",doc["summary"]["fp32_per_arm"],"per arm")
    for arm in ARMS:
        runs=[g[arm] for g in doc["rounds"]]
        counts=Counter()
        for run in runs:
            counts.update({int(k):n for k,n in run["widths"].items()})
        print(" ",arm,"calls",sum(counts.values()),"refills",sum(r["refills"] for r in runs),
              "widths",dict(sorted(counts.items())))


def timing(doc):
    for arm in ARMS:
        stats=doc["summary"][arm]
        print(f"  {arm:5} {stats['ids_s']:.2f} IDs/s   queue {stats['wall_s']:.3f}s   "
              f"first ID {stats['ttft_s']:.3f}s   request {stats['latency_s']:.3f}s   "
              f"completion p95 {stats['completed_p95_s']:.3f}s")
    print("  pool8 paired queue gains")
    for base in ("solo","exact","cap4"):
        stats=doc["summary"]["pool8"]["vs_"+base]
        gains=[g[base]["wall_s"]/g["pool8"]["wall_s"] for g in doc["rounds"]]
        print(f"    vs {base:5} {stats['paired_median']:.3f}x   {stats['wins']}/{stats['pairs']} faster   "
              f"range {min(gains):.3f}–{max(gains):.3f}")
    wide=sum(g["pool8"]["eight_graph"] for g in doc["rounds"])
    refills=[g["pool8"]["refills"] for g in doc["rounds"]]
    print(f"  actual eight-row graphs in {wide}/{len(refills)} rounds, median {median(refills)} active refills")


def run(paths,complete):
    inputs={}
    records={}
    proofs={}
    widths={}
    for path in paths:
        raw=path.read_bytes()
        digest=sha256(raw).hexdigest()
        require(digest not in records,"Duplicate report")
        doc=json.loads(raw)
        records[digest]=(path.name,doc)
        ids=validate(doc)
        setting=(doc["model"],doc["server_sha256"],doc["weights"],doc["mask"],doc["forced_avx2"])
        key=setting+(doc["requests"],doc["scenario"],doc["steps_base"])
        require(ids==inputs.setdefault(key,ids),"Serial responses or inputs changed")
        seen=widths.setdefault(setting,set())
        if doc["logit_audit"]:
            seen.update(doc["summary"]["wide_graphs"])
            proofs[digest]=doc
    for name,doc in records.values():
        print(name,doc["model"],doc["weights"],doc["cpus"],doc["scenario"],doc["requests"],"requests",
              "AVX2 controls" if doc["forced_avx2"] else "automatic")
        if doc["logit_audit"]:
            scores(doc)
        else:
            ref=doc.get("proof_sha256")
            if ref:
                require(ref in proofs,"Include the matching full-score report")
                paired(proofs[ref],doc)
            elif complete:
                raise ValueError("Timing run has no matching proof")
            else:
                print("  IDs only, no paired score evidence")
            if complete:
                require(len(doc["rounds"])%4==0,"Incomplete four-round block")
                require(all(g["pool8"]["eight_graph"] for g in doc["rounds"]),"Missing eight-row launch")
            timing(doc)
    for setting,seen in widths.items():
        alias,server,layout,mask,avx2=setting
        print("verified wide graph sizes",alias,layout,mask,"avx2" if avx2 else "auto",server[:12],sorted(seen))
        if complete:
            require(seen=={5,6,7,8},"Run the missing score-only --scenario widths for "+alias)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("reports",type=Path,nargs="+")
    p.add_argument("--complete",action="store_true",
                   help="Require scores for all wide shapes, matched timing and whole blocks when timed")
    args=p.parse_args()
    run(args.reports,args.complete)
