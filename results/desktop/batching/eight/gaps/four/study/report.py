"""Render verified four-slot evidence. All ratios divide default by indexed."""
import paired
import work as w


def render(index):
    lines=["# Four-slot CPU results","",
           "## Full-vocabulary checks","",
           "Each row compares one slot, the default four-slot scheduler and indexed grouping on "
           "identical requests, model, cache capacity and weight layout. All shown trials matched "
           "on the generated IDs and every pre-sampling FP32 logit row digest. The eight naturally "
           "stopping chats also matched on text digests, lengths and stop reasons.","",
           "The counts include isolated probes. EOS counts refer to the eight chats. "
           "Calls count graphs across the entire score run. They do not measure speed.","",
           "| Model | Weights | ISA | Cells | Prompt IDs | Output IDs | EOS | FP32 values per arm | Solo calls | Default | Indexed | Masks |",
           "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    proofs={k:v for k,v in sorted(index.items()) if v["kind"]=="scores"}
    for k,r in proofs.items():
        for ctx in w.CONTEXTS:
            s=r["stats"][str(ctx)]
            g=s["gaps"]
            masks=len(set(w.MASKS)&g["full"].keys())
            lines.append(f'| [{r["alias"]}](raw/{k}.json.gz) | {r["weights"]} | {r["isa"]} | {ctx} | '
                         f'{g["prompt"]:,} | {g["tokens"]} | {g["eos"]} | {g["fp32"]:,} | '
                         f'{s["solo"]["calls"]} | {s["default"]["calls"]} | {g["calls"]} | {masks}/15 |')
    lines.extend(["","## Crossing position 255","",
                  "In the 512-cell runs all eight boundary requests progressed from position 255 "
                  "to 256. Every observed row at position 256 or later ran alone. "
                  "The last column counts graphs on slots 0, 2 and 3 after slot 1 finished "
                  "a request beyond position 255. The previous slot's physical storage "
                  "is checked independently by the [native fixtures](../README.md).","",
                  "| Model | Weights | ISA | Requests indexed at 255 | Late singleton rows | Full 0/2/3 graphs |",
                  "|---|---|---|---:|---:|---:|"])
    for k,r in proofs.items():
        g=r["stats"]["512"]["gaps"]
        lines.append(f'| {r["alias"]} | {r["weights"]} | {r["isa"]} | {len(g["sparse255"])} | '
                     f'{sum(g["late"].values())} | {g["skipped_middle"]} |')
    lines.extend(["","### One-slot references","",
                  "The 256-cell and 512-cell references match on every shared input. "
                  "For each model and cache size, the following table counts distinct reference hashes "
                  "across the weight and ISA profiles shown above. Comparing different kernel or weight "
                  "layouts is separate from the scheduler comparison within each row.","",
                  "| Model | Cells | Profiles | Distinct response streams | Distinct FP32 streams |",
                  "|---|---:|---:|---:|---:|"])
    for model in sorted({r["alias"] for r in proofs.values()}):
        for ctx in w.CONTEXTS:
            refs=[r["solo"][str(ctx)] for r in proofs.values() if r["alias"]==model]
            lines.append(f'| {model} | {ctx} | {len(refs)} | {len({v["answers"] for v in refs})} | '
                         f'{len({v["scores"] for v in refs})} |')
    clocks={k:v for k,v in sorted(index.items()) if v["kind"]=="time"}
    if clocks:
        lines.extend(["","## Paired wall times","",
                      "Medians are across warm HTTP intervals in fresh servers. Each interval is "
                      "repeated with both launch orders. The paired ratio is the median of default "
                      "divided by indexed within each pair. Above 1 means a shorter interval for "
                      "indexed grouping. The two order columns split ratios by the first launch.","",
                      "| Model | Weights | ISA | Cells | Queue | Default ms | Indexed ms | Paired | Indexed wins | Default first | Indexed first |",
                      "|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|"])
        for k,r in clocks.items():
            for name in paired.GROUPS:
                t=r["stats"][name]["wall_s"]
                lines.append(f'| [{r["alias"]}](raw/{k}.json.gz) | {r["weights"]} | {r["isa"]} | {r["ctx"]} | '
                             f'{name} | {1000*t["default"]:.1f} | {1000*t["gaps"]:.1f} | {t["paired"]:.3f}× | '
                             f'{t["wins"]}/{r["pairs"]} | {t["default_first"]:.3f}× | {t["gaps_first"]:.3f}× |')
        lines.extend(["","## Work and request latency","",
                      "Each cell with two values shows default / indexed. Latencies are the median "
                      "of each launch's median and nearest-rank p95. See the [index](captures.json) "
                      "for every per-request ratio and paired timing totals.","",
                      "| Model | Weights | ISA | Cells | Queue | Requests | Output IDs | Calls | Requests/s | Median ms | p95 ms |",
                      "|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|"])
        for k,r in clocks.items():
            for name in paired.GROUPS:
                q=r["stats"][name]
                def both(key):
                    return " / ".join(f'{q[key][a]:.1f}' for a in ("default","gaps"))
                rates=" / ".join(f'{q["rates"][a]["requests_s"]:.2f}' for a in ("default","gaps"))
                lines.append(f'| {r["alias"]} | {r["weights"]} | {r["isa"]} | {r["ctx"]} | {name} | '
                             f'{q["requests"]} | {q["tokens"]} | {both("calls")} | {rates} | '
                             f'{both("latency_ms")} | {both("p95_latency_ms")} |')
    lines.extend(["","[Method and limitations](README.md) · [Capture index](captures.json)"])
    return ("\n".join(lines)+"\n").encode()
