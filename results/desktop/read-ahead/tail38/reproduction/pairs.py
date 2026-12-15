"""Recompute the per-pair ratios from the four unfiltered execution reports."""
import csv
import json
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parent.parent


def elapsed(row):
    times = {"setup": row["setup_s"]}
    for phase in ("launch", "first", "repeat"):
        step = row[phase]
        times[phase + "_ttft"] = step["ttft_s"]
        times[phase + "_finish"] = step["wall_s"]
        if phase != "launch":
            times[phase + "_after"] = step["wall_s"] - step["ttft_s"]
    return times


def count(row):
    advised = sum(row["layer_hint_bytes"][:8])
    plane = row["next_plane"][:8]
    return dict(
        ordinary_mib=advised / 2**20,
        expert_advice_mib=advised / 2**20 + 2*sum(g["sent"] for g in plane),
        ready_windows=sum(g["ready"] for g in plane),
        process_read_mib=row["launch"]["read_bytes"] / 2**20,
        major_faults=row["launch"]["major_faults"],
    )


def pairs(folder):
    for name in ("tiny", "short", "code", "warm"):
        report = json.loads((folder / (name + ".json")).read_text())
        for i, group in enumerate(report["rounds"], 1):
            old, new = group["issue"], group["issue-tail"]
            a, b = elapsed(old), elapsed(new)
            c, d = count(old), count(new)
            order = "IT" if next(iter(group)) == "issue" else "TI"
            yield dict(study=name, pair=i, order=order,
                       **{key+"_ratio": a[key]/b[key] for key in a},
                       **{key+"_delta": d[key]-c[key] for key in c})


if __name__ == "__main__":
    records = list(pairs(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT))
    output = csv.DictWriter(sys.stdout, fieldnames=list(records[0]), lineterminator="\n")
    output.writeheader()
    output.writerows(records)
    for name in ("tiny", "short", "code", "cold", "warm"):
        group = [x for x in records if (x["study"]!="warm" if name=="cold" else x["study"]==name)]
        for key in records[0]:
            if key.endswith(("_ratio", "_delta")):
                values = [x[key] for x in group]
                wins = f" ({sum(v>1 for v in values)}/{len(values)})" if key.endswith("_ratio") else ""
                print(f"{name} {key} {median(values):.5f}{wins}", file=sys.stderr)
