"""Generate the tables from checked score and command records."""
from collections import defaultdict

NAMES={"strides62":"Stride pilot","gaprows62":"Rows pilot","gapsafe62":"Rows v3"}
ORDER={tag:i for i,tag in enumerate(NAMES)}


def table(index):
    def key(name):
        data=index[name]
        rank={"smoke":0,"full":1,"timing":2}
        return ORDER[data["tag"]],data["model"],rank[data["kind"]],data["avx2"],name
    clocks=[]
    scores=[]
    refs=defaultdict(set)
    for label in sorted(index,key=key):
        r=index[label]
        if r["kind"]=="timing":
            clocks.append((label,r))
        else:
            scores.append((label,r))
            refs[(r["model"],r["kind"],r["avx2"])].add(r["solo_digest"])
    out=["# Fragmented CPU slots",""]
    if clocks:
        out.extend(["## Paired HTTP results","",
                    "Each time covers one complete workload on an already running eight-slot server. "
                    "A ratio above one means the enabled arm finished sooner. Ratios use matched pairs. "
                    "The two times and graph counts use separate medians.","",
                    "| Build | Model | Queue | IDs | Default s | Gaps s | Ratio | Wins | Calls A / B | A first | B first |",
                    "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for label,r in clocks:
            tag=NAMES[r["tag"]]+(" AVX2" if r["avx2"] else "")
            for name in ("sparse","contiguous","refill"):
                k=r["intervals"][name]
                w=k["wall_s"]
                counts=k["calls"]
                out.append(f'| [{tag}](raw/{label}.json.gz) | {r["model"]} | {name} | {k["tokens"]} | '
                           f'{w["default"]:.3f} | {w["gaps"]:.3f} | {w["paired"]:.3f} | '
                           f'{w["wins"]}/{r["pairs"]} | {counts["default"]:g} / {counts["gaps"]:g} | '
                           f'{w["default_first"]:.3f} | {w["gaps_first"]:.3f} |')
        out.extend(["","### Request latency","",
                    "Each cell is default / gaps in milliseconds. The table shows the median across launches "
                    "of each launch’s request median or 95th percentile.","",
                    "| Build | Model | Queue | First ID | Complete | First ID p95 | Complete p95 |",
                    "|---|---|---|---:|---:|---:|---:|"])
        for label,r in clocks:
            tag=NAMES[r["tag"]]+(" AVX2" if r["avx2"] else "")
            for name in ("sparse","contiguous","refill"):
                k=r["intervals"][name]
                def pair(field):
                    metric=k[field]
                    return f'{metric["default"]:.1f} / {metric["gaps"]:.1f}'
                cells=" | ".join(pair(n) for n in ("first_ms","finish_ms","p95_first_ms","p95_finish_ms"))
                out.append(f'| {tag} | {r["model"]} | {name} | {cells} |')
        out.append("")
    out.extend(["## Full-vocabulary checks","",
                "Calls count executed graphs across the entire score trial, including reset probes. "
                "The three columns distinguish one slot, eight slots with the flag unset, and eight with it enabled. "
                "Gap widths count only graphs that actually used separated slot IDs. "
                "Graph counts alone cannot establish a speedup.","",
                "| Build | Model | Trial | ISA | FP32 values per arm | Solo | Default | Gaps | Gap widths | Verdict |",
                "|---|---|---|---|---:|---:|---:|---:|---|---|"])
    for label,r in scores:
        widths=", ".join(str(v) for v in sorted(map(int,r["gap_widths"])))
        calls=" | ".join(map(str,r["calls"]))
        isa="AVX2" if r["avx2"] else "default"
        out.append(f'| {NAMES[r["tag"]]} | {r["model"]} | [{r["kind"]}](raw/{label}.json.gz) | '
                   f'{isa} | {r["fp32"]:,} | {calls} | {widths} | {r["verdict"]} |')
    if any(len(keys)>1 for keys in refs.values()):
        out.extend(["","One-slot fingerprints differ across builds for at least one shared configuration. "
                    "Treat every score comparison as specific to its own build."])
    elif len(scores)>len(refs):
        out.extend(["","One-slot token IDs and score traces matched across builds for each shared model, trial and ISA setting."])
    out.extend(["","[Protocol and limitations](README.md) · [Capture records](captures.json)"])
    return ("\n".join(out)+"\n").encode()
