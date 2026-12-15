"""Explore the unchanged-length controls and opposite launch orders in the padding study."""
import argparse
from itertools import product
import json
import math
from pathlib import Path
from statistics import correlation, median
import sys

HERE = Path(__file__).resolve().parent
MODEL = HERE.parent if (HERE.parent/"archive.py").is_file() else HERE.parent/"release"
sys.path.insert(0,str(MODEL))
import study as s
from study import need

GROUPS = {"active":("28","29","30","31"),"controls":("15","32")}
METRICS = {"ttft_ms":"First token","wall_ms":"Whole request","prompt_ms":"Prompt"}
SERIES = {"active":"Active","controls":"Controls","relative":"Active / controls"}


def corr(x,y):
    return None if len(set(x))==1 or len(set(y))==1 else correlation(x,y)


def sensitivity(values,orders):
    need(len(values)==len(orders)==12 and all(orders[i]!=orders[i+6] for i in range(6)),
         "Expected six opposite-order blocks")
    logs = [math.log(x) for x in values]
    blocks = [(logs[j]+logs[j+6])/2 for j in range(6)]
    observed = math.fsum(blocks)/6
    # Swap labels in both pairs having the same request order, or in neither.
    # These are the 64 assignments preserving one of each launch order per block.
    swaps = 0
    for signs in product((-1,1),repeat=6):
        mean = math.fsum(a*b for a,b in zip(signs,blocks,strict=True))/6
        swaps += abs(mean)>=abs(observed)-1e-14
    center = median(values)
    split = {arm:median(r for r,first in zip(values,orders,strict=True) if first==arm)
             for arm in ("off","on")}
    return dict(median=center,mad=median(abs(r-center) for r in values),above_one=sum(x>1 for x in values),
                first=split,order_r=corr(logs,[int(arm=="off") for arm in orders]),
                geometric_mean=math.exp(observed),as_extreme=swaps)


def compare(doc,metric):
    pairs,orders,positions = [],[],[]
    for i in range(12):
        first,second = doc["trials"][2*i:2*i+2]
        need(first["round"]==second["round"]==i+1 and {first["arm"],second["arm"]}=={"on","off"},
             "Unexpected pair")
        orders.append(first["arm"])
        cases = tuple(r["case"] for r in first["requests"])
        need(cases==tuple(r["case"] for r in second["requests"]) and
             cases[0]=="warm" and cases[-1]=="natural" and set(cases[1:-1])==set(s.SIX),"Prompt order changed")
        positions.append(cases)
        raw,ratios = {},{}
        for group,wanted in GROUPS.items():
            times = {trial["arm"]:math.fsum(r[metric] for r in trial["requests"] if r["case"] in wanted)
                     for trial in (first,second)}
            raw[group] = times
            ratios[group] = times["off"]/times["on"]
        ratios["relative"] = ratios["active"]/ratios["controls"]
        pairs.append(dict(round=i+1,first=first["arm"],ms=raw,ratios=ratios))
    need(positions[:6]==positions[6:] and len(set(positions))==6,"Unmatched request rotation")
    values = {name:[p["ratios"][name] for p in pairs] for name in SERIES}
    stats = {key:sensitivity(r,orders) for key,r in values.items()}
    for group in GROUPS:
        expected = doc["summary"][group][metric]
        computed = stats[group]
        need(computed["above_one"]==expected["wins"] and
             math.isclose(computed["median"],expected["paired"],rel_tol=1e-12) and
             all(math.isclose(computed["first"][arm],expected[arm+"_first"],rel_tol=1e-12)
                 for arm in ("off","on")),"Different paired ratios")
    common = corr(*([math.log(r) for r in values[name]] for name in GROUPS))
    return dict(pairs=pairs,stats=stats,active_control_r=common)


def result(tag):
    report,sha = s.read(MODEL/"raw"/f"pad59-serve-complete-{tag}.json")
    score,proof = s.read(MODEL/"raw"/f"pad59-serve-scores-{tag}.json")
    s.verify(report,score,proof)
    alias,mode = (s.Q8,1) if tag=="q8" else (s.Q4,3)
    need(report["kind"]=="complete" and report["settings"]==s.settings(alias,mode),"Unexpected timing series")
    return dict(report_sha256=sha,proof_sha256=proof,model=alias,mode=mode,
                intervals={key:compare(report,key) for key in METRICS})


def presentation(data):
    def fmt(r):
        return "—" if r is None else f"{r:.3f}"
    lines = ["# Sensitivity to controls and launch order","",
             "This exploratory check follows the [original paired measurements](../summary.md). "
             "The [method](README.md) describes the 64 label assignments and their limitations. "
             "See [all pair sums and ratios](pairs.json).",""]
    for tag,model in data.items():
        lines += [f"## {model['model']} · mode {model['mode']}","",
                  "| Interval | Ratio | Median | MAD | Above 1 | Off first | On first | "
                  "Order r | Geometric mean | As extreme |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        common = []
        for key,title in METRICS.items():
            row = model["intervals"][key]
            common.append(title.lower()+" "+fmt(row["active_control_r"]))
            for series,name in SERIES.items():
                a = row["stats"][series]
                lines.append(f"| {title} | {name} | {a['median']:.4f} | {a['mad']:.4f} | {a['above_one']}/12 | "
                             f"{a['first']['off']:.4f} | {a['first']['on']:.4f} | {fmt(a['order_r'])} | "
                             f"{a['geometric_mean']:.4f} | {a['as_extreme']}/64 |")
        lines += ["","Pearson correlations between active and control log ratios were "
                  +", ".join(common)+".",""]
    return ("\n".join(lines).rstrip()+"\n").encode()


def rounded(x):
    if isinstance(x,dict):
        return {k:rounded(v) for k,v in x.items()}
    if isinstance(x,list):
        return [rounded(v) for v in x]
    return round(x,10) if isinstance(x,float) else x


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write",action="store_true",help="Emit the two generated files once")
    args = p.parse_args()
    data = {tag:result(tag) for tag in ("q8","q4")}
    files = {"summary.md":presentation(data),
             "pairs.json":(json.dumps(rounded(data),indent=2,allow_nan=False)+"\n").encode()}
    if args.write:
        need(not any((HERE/k).exists() for k in files),"Refusing to replace generated files")
        for k,raw in files.items():
            with (HERE/k).open("xb") as out:
                out.write(raw)
    need(all((HERE/k).read_bytes()==raw for k,raw in files.items()),"Different exploratory results")
    print("Recomputed all paired control and order comparisons from the primary reports.")


if __name__=="__main__":
    main()
