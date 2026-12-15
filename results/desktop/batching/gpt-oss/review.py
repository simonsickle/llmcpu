"""Describe grouped logical weight coverage and paired elapsed time independently."""
from collections import Counter
from pathlib import Path
from statistics import median
import argparse
import json
import math

from proof import Q8, match, need, validate


# Count a distinct matrix once per generation graph. These are weights
# represented by input rows, not actual cache reads or a bandwidth budget.
Q8_BYTES = sum(math.prod(map(int, shape.split("x")))*34//32 * count for shape, count in Q8.items())
ROUTER_BYTES = 24*32*2880*4
DENSE = Q8_BYTES + ROUTER_BYTES
MX = 2880*2880*17//32
SINGLES = 24*3*4
need(DENSE==1300999680 and MX*SINGLES==1269043200, "Projection layout changed")


def coverage(report):
    validate(report)
    need(report["logit_audit"], "Use score records to measure overlap")
    run = report["rounds"][0]["exact"]
    graphs = run["graphs"]
    counts = Counter(g["width"] for g in graphs)
    shared_ids = sum(g["width"] for g in graphs)
    decode_ids = run["output_ids"] - len(run["rows"])
    singles = decode_ids - shared_ids
    need(singles>=0 and run["calls"]==singles+len(graphs)+len(run["rows"]), "Graph accounting")
    active = sum(int(k)*n for g in graphs for arm in ("paired","distinct")
                 for k,n in g[arm].items())
    original = (DENSE+MX*SINGLES)*decode_ids
    grouped = DENSE*(len(graphs)+singles) + MX*(active + singles*SINGLES)
    need(0 < grouped <= original, "Accounting exceeds solo")
    return dict(scores=report["summary"]["fp32_scores_per_arm"],
                output_positions=run["output_ids"], prompt_calls=len(run["rows"]),
                decode_positions=decode_ids, decode_calls=len(graphs)+singles,
                grouped_positions=shared_ids, grouped_widths=dict(counts),
                grouped_expert_uses=SINGLES*shared_ids, grouped_distinct_expert_matrices=active,
                grouped_reuse_fraction=1-active/(SINGLES*shared_ids),
                logical_decode_bytes_per_graph_summed=dict(solo=original, exact=grouped),
                logical_decode_reduction=1-grouped/original,
                peak_server_rss_mib={k:r["peak_rss_kib"]/1024 for k,r in report["rounds"][0].items()})


def rates(control, timed, raw):
    match(control, timed, raw)
    groups=timed["rounds"]
    results = {}
    for arm in groups[0]:
        launches = [g[arm] for g in groups]
        rows = [r for run in launches for r in run["rows"]]
        for run in launches:
            need(math.isfinite(run["setup_s"]) and run["setup_s"]>0 and
                 all(0<=r["queue_s"]<r["completed_s"]<=run["wall_s"] for r in run["rows"]),
                 "Unexpected queue or setup time")
        summary = timed["summary"][arm]
        medians = {k:median(r[k] for r in rows) for k in ("ttft_s","completed_s","latency_s")}
        medians["completed_p95_s"]=sorted(r["completed_s"] for r in rows)[math.ceil(.95*len(rows))-1]
        medians["ids_s"]=median(run["ids_s"] for run in launches)
        need(all(math.isclose(summary[k], v) for k,v in medians.items()), "Changed latency summary")
        pairs=[g["solo"]["wall_s"]/g[arm]["wall_s"] for g in groups]
        changed=sum(r["different_ids"] for r in launches)
        pair=None if changed or arm=="solo" else dict(ratio=median(pairs),wins=sum(p>1 for p in pairs),
                    rounds=len(pairs),mad=median(abs(p-median(pairs)) for p in pairs))
        results[arm] = dict(**medians, changed_ids=changed, solo_over_this=pair,
                            wall_s=median(r["wall_s"] for r in launches),
                            setup_s=median(r["setup_s"] for r in launches),
                            peak_server_rss_mib=max(r["peak_rss_kib"] for r in launches)/1024)
    return results


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("scores",type=Path)
    p.add_argument("timing",type=Path,nargs="?")
    args=p.parse_args()
    raw=args.scores.read_bytes()
    reference=json.loads(raw)
    final={"coverage":coverage(reference)}
    if args.timing:
        final["elapsed"]=rates(reference,json.loads(args.timing.read_bytes()),raw)
    print(json.dumps(final,allow_nan=False,indent=2))
