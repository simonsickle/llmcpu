"""Compare warm operator profiles and estimate weight reuse from a separate routing trace."""
import argparse
import json
import math
from pathlib import Path
import statistics

from local import MODELS
from report_desktop import load_run


def load_pair(folder, model):
    name = f"{model}-cpu.json"
    base, trace = [json.loads((d / name).read_text(encoding="utf-8")) for d in (folder, folder / "matrices")]
    if ({k: v for k, v in base.items() if k != "phases"} !=
            {k: v for k, v in trace.items() if k != "phases"}):
        raise ValueError(f"The profile and weight trace differ for {model}")
    if (base["model"] != MODELS[model] or base["engine"] != "cpu" or
            base["phases"]["decode"]["graphs"] != base["output_tokens"]-1):
        raise ValueError(f"Invalid model or decode count for {model}")
    for phase in ("prompt", "decode"):
        a, b = base["phases"][phase], trace["phases"][phase]
        if (a["graphs"] != b["graphs"] or a["graphs"] < 1 or a["total_us"] <= 0 or
                a["total_us"] != sum(a["by_operator_us"].values()) or "matrices" in a):
            raise ValueError(f"Unexpected operator totals in {model} {phase}")
        m = b["matrices"]
        once = m["bytes_once_per_selected_projection_per_call"]
        if (not 0 < m["distinct_bytes"] <= once <= m["logical_bytes"] or
                not 0 <= m["routed_bytes_once_per_selected_projection_per_call"] <= m["routed_logical_bytes"] or
                any(n < 0 or n > once for n in m["simulated_weight_hit_bytes_by_mib"].values())):
            raise ValueError(f"Invalid weight accounting for {model} {phase}")
        if phase == "decode" and m["logical_bytes"] != a["logical_matmul_weight_bytes_per_token"]*a["graphs"]:
            raise ValueError(f"Trace byte count does not match the operator profile for {model}")
    return base, trace


def streamed_budget(weight_bytes, gb_s, reference_rate, factor):
    """An optimistic traffic budget for a single non-speculative stream."""
    if not all(math.isfinite(n) and n > 0 for n in (weight_bytes, gb_s, reference_rate, factor)):
        raise ValueError("Expected positive measured sizes, bandwidth, rate and target")
    seconds = 1 / (reference_rate*factor)
    allowed = gb_s*1e9*seconds
    return seconds, allowed, weight_bytes/allowed


def bandwidth_targets(root, pairs, factor=1000):
    data = json.loads((root/"cache"/"bandwidth-0xffff5555.json").read_text(encoding="utf-8"))
    bandwidth = data["linear"]["median_GB_s"]
    if (data["mask"] != "0xffff5555" or data["threads"] != 24 or data["bytes"] < 1 << 30
            or not data["linear"]["seconds"] or min(data["linear"]["seconds"]) <= 0
            or not math.isclose(data["bytes"]/statistics.median(data["linear"]["seconds"])/1e9,
                                bandwidth, rel_tol=1e-5)):
        raise ValueError("Invalid streaming read measurement")
    lines = ["", "## How much data fits in a decode step?", "",
             f"The [24-core linear read test](cache/bandwidth-0xffff5555.json) measured {bandwidth:.2f} GB/s. "
             f"At {factor:,} times the [RTX 4090 decode rate](latency.md) for 32 input and 256 output tokens, "
             "the reciprocal of the target rate gives the time per new token. Multiplying that interval by "
             "the measured read bandwidth gives the byte budget. The last column divides the logical weight "
             "bytes per graph from the trace above by this budget.", "",
             "| Model | RTX 4090 tokens/s | Target µs/token | Budget KiB/token | Logical bytes / budget |",
             "|---|---:|---:|---:|---:|"]
    for name, (base, _) in pairs.items():
        gpu, cells = load_run(root/"latency"/f"{name}-cuda.json")
        if gpu["model"] != base["model"] or gpu["engine"] != "cuda":
            raise ValueError(f"Incorrect CUDA reference for {name}")
        rate = cells["32",256]["median"]["predicted_per_second"]
        size = base["phases"]["decode"]["logical_matmul_weight_bytes_per_token"]
        seconds, allowed, ratio = streamed_budget(size, bandwidth, rate, factor)
        lines.append(f"| {name} | {rate:.2f} | {seconds*1e6:.2f} | {allowed/1024:,.1f} | {ratio:,.0f}× |")
    lines += ["", "This thought experiment assumes one read of each selected weight from RAM per generated "
              "token, no other traffic, and no computation or synchronization time. The trace and the GPU "
              "benchmark use different prompts. Logical weights can be served from cache, compressed or "
              "shared across verified proposals. This ratio describes the traffic challenge for that "
              "streaming strategy. The [whole-request comparison](latency.md) measures the actual gap "
              "including prompt processing and delivery."]
    return lines


def acceptance_floor(width, direct, grouped):
    """Solve sum(p**i, i=0..w-1) = w * grouped/direct for the equal-byte point."""
    if width < 2 or direct <= 0 or not grouped <= direct <= width*grouped:
        raise ValueError("Inconsistent window weight totals")
    if direct == width*grouped:
        return 0.
    if direct == grouped:
        return 1.
    lo, hi = 0., 1.
    for _ in range(54):
        p = (lo + hi) / 2
        if direct * sum(p**i for i in range(width)) < width*grouped:
            lo = p
        else:
            hi = p
    return hi


def verification_table(pairs):
    rows = []
    for model, (_, trace) in pairs.items():
        decode = trace["phases"]["decode"]
        windows = decode["matrices"].get("verification_windows", {})
        for raw, record in sorted(windows.items(), key=lambda pair: int(pair[0])):
            w, n = int(raw), record["windows"]
            direct, grouped = record["direct"], record["grouped"]
            routed, union = record["routed_direct"], record["routed_grouped"]
            if (n < 1 or n != decode["graphs"]-w+1 or not 0 <= union <= routed <= direct
                    or not routed <= w*union or not 0 <= grouped-union <= direct-routed
                    or direct-routed > w*(grouped-union)):
                raise ValueError("Inconsistent expert union trace")
            p = acceptance_floor(w, direct, grouped)
            share = f"{union/routed:.1%}" if routed else "—"
            rows.append(f"| {model} | {w} | {n} | {share} | {grouped/n/1e9:.3f} | "
                        f"{w*grouped/direct:.2f} | {p:.1%} |")
    if not rows:
        return []
    return ["", "## How much work could several guesses share?", "",
            "Each window covers consecutive single-token graphs from the actual answer. "
            "For each matrix call the direct calculation counts the selected weights once per graph. "
            "The grouped calculation counts each selected expert once across the window and each dense "
            "matrix once per visit. Visits to a shared layer stay separate. The expert share is the "
            "fraction of routed weight bytes remaining. Group GB includes the dense matrices too.", "",
            "With width w, one token is guaranteed. If each subsequent guess has conditional acceptance p, "
            "the expected tokens committed are 1 + p + … + p^(w−1). The last two columns give the mean "
            "tokens required and the corresponding p to match direct decoding on weight bytes. "
            "This [expert byte model](https://arxiv.org/abs/2610.34440) assumes equal bandwidth. "
            "It excludes drafting, rollback, computation, cache effects and the different routes a rejected "
            "guess might take. An actual speedup needs a [timed request](latency-budget.md).", "",
            "| Model | Width | Windows | Expert share | Group GB | Tokens needed | Acceptance needed |",
            "|---|---:|---:|---:|---:|---:|---:|", *rows]


def render(folder, models, measurements=None):
    pairs = {model: load_pair(folder, model) for model in models}
    lines = ["# Where inference time and cache space go", "",
             "Each model first processes the same prompt once to warm its mapped pages. Prompt caching is off. "
             "The [operator timings](profile/) and [matrix traces](profile/matrices/) are separate runs with "
             "the same token hashes and worker settings. The first generated token comes from prompt processing. "
             "Later ones each require one decode graph.", "",
             "## Weight reuse", "",
             "The trace records which experts each matrix call actually selected. The reuse factor divides "
             "logical expert weight bytes across all input vectors by the bytes needed if each selected "
             "projection were read once per call. It measures the opportunity to reuse weights within a batch. "
             "The adjacent column measures the share of routed bytes in a decode graph that also appeared "
             "in the immediately preceding decode graph. Dense layers are excluded from both figures.", "",
             "| Model | In → out | Prompt expert reuse | Adjacent expert overlap | Matrix GB per decode | Distinct GB over decode |",
             "|---|---|---:|---:|---:|---:|"]
    for model, (base, trace) in pairs.items():
        prompt = trace["phases"]["prompt"]["matrices"]
        decode = trace["phases"]["decode"]["matrices"]
        per_token = base["phases"]["decode"]["logical_matmul_weight_bytes_per_token"]
        unique = prompt["routed_bytes_once_per_selected_projection_per_call"]
        reuse = f"{prompt['routed_logical_bytes']/unique:.2f}×" if unique else "—"
        adj = decode.get("adjacent_routed_bytes", 0)
        same = f"{decode['repeated_adjacent_routed_bytes']/adj:.1%}" if adj else "—"
        lines.append(f"| {model} | {base['input_tokens']} → {base['output_tokens']} | {reuse} | {same} | "
                     f"{per_token/1e9:.3f} | {decode['distinct_bytes']/1e9:.3f} |")
    lines += verification_table(pairs)
    budgets = (36, 256, 1024, 2048, 4096, 8192, 16384, 32768)
    lines += ["", "## How far apart are repeat visits?", "",
              "This table is a simulation. It uses a fully associative least-recently-used cache of complete "
              "matrices or individual expert projections, initially empty and warmed by the measured prompt. "
              "Each selected expert contributes once per call, in ascending expert ID order. Each entry is "
              "the fraction of these decode weight bytes already present at the given capacity. An operand "
              "larger than the budget evicts the other entries and cannot remain resident.", "",
              "The simulation measures reuse between matrix visits. Actual CPU caches store lines and can "
              "reuse parts of a tensor inside a kernel. They also hold activations and contend with other "
              "processes. These percentages cannot measure hardware cache misses or SSD transfers. The "
              "[memory microbenchmarks](cache.md) measure the hardware directly.", "",
              "| Model | " + " | ".join(f"{n//1024} GiB" if n >= 1024 else f"{n} MiB" for n in budgets) + " |",
              "|---|" + "---:|"*len(budgets)]
    for model, (_, trace) in pairs.items():
        m = trace["phases"]["decode"]["matrices"]
        n = m["bytes_once_per_selected_projection_per_call"]
        hits = m["simulated_weight_hit_bytes_by_mib"]
        lines.append(f"| {model} | " + " | ".join(f"{hits[str(b)]/n:.1%}" for b in budgets) + " |")
    lines += ["", "## CPU time by operation", "",
              "Elapsed times include worker synchronization. Fused work is charged to the first operation. "
              "These diagnostic builds log per-graph totals, so use the [client latency measurements](latency.md) "
              "for elapsed time to the answer.", "",
              "| Model | Phase | Graphs | ms per graph | Five largest operations by time |",
              "|---|---|---:|---:|---|"]
    for model, (base, _) in pairs.items():
        for phase, counters in base["phases"].items():
            total = counters["total_us"]
            ops = sorted(counters["by_operator_us"].items(), key=lambda kv: -kv[1])[:5]
            labels = ", ".join(f"{op} {value/total:.1%}" for op, value in ops)
            lines.append(f"| {model} | {phase} | {counters['graphs']} | "
                         f"{total/1000/counters['graphs']:.2f} | {labels} |")
    if (folder / "zeros").is_dir():
        lines += ["", "## Could the CPU skip zeros?", "",
                  "A separate [activation trace](profile/zeros/) repeats the CPU input quantization for "
                  "single-token matrix products with FP32 inputs and Q8_K or Q8_0 dot operands. "
                  "A stripe counts only when every code in that aligned group is zero. Counts weight "
                  "each input by the number of output rows and expert routes that use it. The last "
                  "column counts complete 32-value groups where every signed code fits in four bits. "
                  "Small nonzero values remain intact. A high share of individual zeros need not imply "
                  "many operations can be omitted in a vector kernel.", "",
                  "Shared inputs feed each selected expert. Per-expert inputs can differ for each route. "
                  "Skipping weights would also require avoiding the cost of reading them, finding the "
                  "empty stripes and moving between active stripes.", "",
                  "| Model | Weight and input role | Zero values | Empty 4 | Empty 8 | Empty 32 | Fits signed 4-bit |",
                  "|---|---|---:|---:|---:|---:|---:|"]
        for model, (base, _) in pairs.items():
            trace = json.loads((folder / "zeros" / f"{model}-cpu.json").read_text(encoding="utf-8"))
            if (any(trace.get(k) != value for k, value in base.items() if k != "phases") or
                    trace["phases"]["decode"]["graphs"] != base["phases"]["decode"]["graphs"]):
                raise ValueError("Mismatched source, build settings or output in activation trace")
            groups = trace["phases"]["decode"]["stripes"]
            if not groups:
                raise ValueError("No activation measurements")
            for key, values in sorted(groups.items()):
                n, z, a, b, c, narrow = (values[k] for k in ("products","zero","zero4","zero8","zero32","signed4x32"))
                if n <= 0 or not n >= z >= a >= b >= c >= 0 or not c <= narrow <= n:
                    raise ValueError("Inconsistent empty stripe measurements")
                lines.append(f"| {model} | {key} | " + " | ".join(f"{v/n:.4%}" for v in (z,a,b,c,narrow)) + " |")
    if measurements:
        lines += bandwidth_targets(measurements, pairs)
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS))
    p.add_argument("--measurements", type=Path, help="Include a traffic budget using cache/ and latency/ data")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    report = render(args.folder, args.models, args.measurements)
    if args.out:
        args.out.write_text(report, encoding="utf-8")
    else:
        print(report, end="")
