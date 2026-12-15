"""Verify and summarize an isolated Q8_0 graph study from raw records."""
import json
import math
from pathlib import Path
from statistics import median
import sys


def require(value, reason):
    if not value:
        raise ValueError(reason)


def audit(path, rounds, reps, maxcols):
    require(2 <= rounds <= 120 and not rounds % 2, "rounds")
    require(2 <= reps <= 256 and not reps % 2, "reps")
    require(maxcols in (1, 2, 4), "columns")
    cols = [n for n in (1, 2, 4) if n <= maxcols]
    shapes = [(1024, 3072), (1024, 151936), (2880, 4096), (2880, 201088)]
    guard = "PASS guarded comparisons=360 FP32=91392 declines=840"
    require((path / "guard.log").read_text().strip() == guard, "guard results")
    trace = (path / "trace.log").read_text().splitlines()
    for marker in ("llmcpu Q8_0 GEMV AVX-512 VNNI", "llmcpu Q8_0 GEMV queue grain 128"):
        require(marker in trace, marker)
    rows = [json.loads(line) for line in (path / "raw.jsonl").read_text().splitlines()]
    require(len(rows) == len(shapes) * (1 + (4 + 2 * rounds) * len(cols)), "records")
    it = iter(rows)
    scores = 0
    summary = []
    binding = None
    for width, count in shapes:
        size = width // 32 * 34 * count
        s = next(it)
        require((s["kind"], s["width"], s["rows"], s["bytes"]) ==
                ("setup", width, count, size), "matrix setup")
        require(s["pack_cpus"] == [0, 2, 4], "pack worker CPUs")
        pack_ms = s["pack_ms"]
        require(math.isfinite(pack_ms) and pack_ms > 0, "packing")
        rss = s["rss_after_kib"] - s["rss_before_kib"]
        require(s["rss_before_kib"] > 0 and s["rss_after_kib"] > 0 and
                s["peak_kib"] > 0, "RSS")
        summary.append(f"{width} x {count}    {size/2**20:.2f} MiB panel    "
                       f"pack {pack_ms:.3f} ms    RSS {rss/1024:+.2f} MiB    "
                       f"peak {s['peak_kib']/1024:.2f} MiB    "
                       f"faults {s['minor_faults']} minor {s['major_faults']} major")
        for n in cols:
            for arm in ("raw", "x32"):
                for i in (0, 1):
                    check = next(it)
                    key = tuple(check[k] for k in ("kind", "width", "rows", "inputs",
                                                   "arm", "variant"))
                    require(key == ("affinity", width, count, n, arm, i), "preflight")
                    cpus = check["cpus"]
                    require(sorted(cpus) == [0, 2, 4], f"shared CPU {cpus}")
                    if binding is None:
                        binding = cpus
                    require(cpus == binding, "worker affinity changed")
            scores += 4 * n * count  # both input variants on both arms
            pairs = []
            for r in range(rounds):
                elapsed = {}
                for pos in range(2):
                    arm = ("raw", "x32")[(r + pos) % 2]
                    row = next(it)
                    key = tuple(row[k] for k in ("kind", "width", "rows", "inputs",
                                                  "round", "position", "arm"))
                    require(key == ("sample", width, count, n, r + 1, pos, arm),
                            f"unexpected trial {key}")
                    require(row["checked_fp32"] == count * n * (reps + 2), "FP32 coverage")
                    scores += row["checked_fp32"]
                    values = row["ms"]
                    require(len(values) == reps and all(math.isfinite(x) and x > 0
                                                        for x in values), "duration")
                    elapsed[arm] = median(values)
                pairs.append((elapsed["raw"], elapsed["x32"]))
            ratios = [a / b for a, b in pairs]
            gain = median(a - b for a, b in pairs)
            raw, x32 = (median(x) for x in zip(*pairs))
            breakeven = str(math.floor(pack_ms / gain) + 1) if gain > 0 else "none"
            summary.append(f"  n={n}    raw {raw:.4f} ms ({size/raw/1e6:.2f} GB/s)    "
                           f"x32 {x32:.4f} ms ({size/x32/1e6:.2f} GB/s)    "
                           f"paired {median(ratios):.4f}x [{min(ratios):.4f}, {max(ratios):.4f}]    "
                           f"wins {sum(x > 1 for x in ratios)}/{rounds}")
            amort = "    ".join(f"{c} calls {median(a/(b+pack_ms/c) for a,b in pairs):.4f}x"
                                for c in (32, 128, 512))
            summary.append(f"       estimated payback {breakeven} calls    {amort}")
    print(f"PASS verified {scores:,} graph FP32 values and 91,392 direct guarded FP32 values")
    print(f"PASS GGML worker CPUs {binding}, separate packer CPUs [0, 2, 4]")
    print("GB/s uses one logical matrix per call. Each payback estimate charges one full pack.")
    print("\n".join(summary))


if __name__ == "__main__":
    audit(Path(sys.argv[1]), *(int(v) for v in sys.argv[2:]))
