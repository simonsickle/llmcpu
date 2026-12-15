"""Verify the archived Q8_0 head study or render tables from two fresh corrected runs."""
import argparse
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
import math
from pathlib import Path
import re
from statistics import median

import audit
from audit import require

ROOT = Path(__file__).resolve().parent
SOURCE = ("head.S", "head.hpp", "check.hpp", "bench.cpp", "run.sh", "build.sh", "audit.py")
FILES = ("executable.sha256", "guard.log", "inputs.sha256", "raw.jsonl", "summary.txt", "trace.log")
CORRECTED = "77c35818095218025f5570fc6ee529bfa43d74e8fc05ae67462858542ecbfb95"
INVALID = "e5545d69cbe28c098b648eb626c8db14010e72320ea15a7a6918324a17d9f668"
FIELDS = {
    "setup": "bytes pack_cpus pack_ms rss_before_kib rss_after_kib peak_kib minor_faults major_faults",
    "affinity": "inputs arm variant cpus",
    "sample": "inputs arm round position checked_fp32 ms",
}


def sums(root, files):
    return "".join(f"{sha256((root/f).read_bytes()).hexdigest()}  {f}\n" for f in files)


def manifest():
    paths = ["README.md", "tables.md", "report.py", "test_report.py", "invalid/README.md"]
    for prefix in ("", "invalid/"):
        paths.extend(prefix + name for name in SOURCE)
    for run in ("pilot", "reuse", "invalid/pilot"):
        paths.extend(f"{run}/{name}" for name in FILES)
    return sums(ROOT, sorted(paths))


def inputs(path, source):
    require((path/"inputs.sha256").read_text() == sums(source, SOURCE), "Changed study inputs")
    binary = (path/"executable.sha256").read_text()
    require(re.fullmatch("[0-9a-f]{64}\n", binary), "Missing binary fingerprint")
    return binary.strip()


def unique(items):
    data = dict(items)
    require(len(data) == len(items), "Duplicate JSON key")
    return data


def records(path):
    return [json.loads(line, object_pairs_hook=unique) for line in (path/"raw.jsonl").read_text().splitlines()]


def check_record(row):
    kind = row.get("kind")
    require(kind in FIELDS and set(row) == set(FIELDS[kind].split()) | {"kind", "width", "rows"},
            "Unexpected record or missing worker data")
    for k in row.keys() - {"kind", "arm", "pack_ms", "cpus", "pack_cpus", "ms"}:
        require(type(row[k]) is int and row[k] >= 0, f"Invalid count {k}")
    if kind == "setup":
        require(row["pack_cpus"] == [0, 2, 4] and all(type(c) is int for c in row["pack_cpus"]),
                "Unexpected packer binding")
        durations = [row["pack_ms"]]
    elif kind == "affinity":
        require(row["cpus"] == [4, 0, 2] and all(type(c) is int for c in row["cpus"]),
                "Unexpected worker binding")
        return
    else:
        durations = row["ms"]
    require(isinstance(durations, list) and all(type(t) in (int, float) and math.isfinite(t) and t > 0
                                                for t in durations), "Invalid duration")


def study(path, max_inputs):
    """Replay the original auditor, then recover each paired round from the raw observations."""
    rows = records(path)
    for row in rows:
        check_record(row)
    text = StringIO()
    with redirect_stdout(text):
        # The original auditor enforces shape, input, variant, arm order, guard
        # checks, kernel dispatch, FP32 counts, rounds and calls per arm.
        audit.audit(path, 8, 6, max_inputs)
    require(text.getvalue() == (path/"summary.txt").read_text(), "Stored summary differs from raw data")
    trace = (path/"trace.log").read_text().splitlines()
    require("llmcpu Q8_0 rows AVX-512 VNNI" in trace, "Missing raw Q8_0 rows dispatch")

    setup, samples = {}, {}
    checked = 0
    for row in rows:
        key = row["width"], row["rows"]
        if row["kind"] == "setup":
            setup[key] = row
        elif row["kind"] == "affinity":
            checked += row["rows"] * row["inputs"]
        else:
            checked += row["checked_fp32"]
            case = (*key, row["inputs"])
            samples.setdefault(case, []).append((row["arm"], median(row["ms"])))
    return setup, samples, checked


def contrast(samples, setup_ms):
    pairs = [dict(samples[i:i+2]) for i in range(0, len(samples), 2)]
    raw, x32 = ([p[arm] for p in pairs] for arm in ("raw", "x32"))
    ratios = [a/b for a, b in zip(raw, x32)]
    saved = median(a-b for a, b in zip(raw, x32))
    return dict(raw=median(raw), x32=median(x32), paired=median(ratios),
                wins=sum(r > 1 for r in ratios), raw_first=median(ratios[::2]), x32_first=median(ratios[1::2]),
                charged=median(a/(b+setup_ms/128) for a, b in zip(raw, x32)),
                payback=math.floor(setup_ms/saved)+1 if saved > 0 else "none")


def tables(root):
    names = ("pilot", "reuse")
    binaries = [inputs(root/name, ROOT) for name in names]
    require(binaries[0] == binaries[1], "The two corrected runs used different executables")
    runs = {name:study(root/name, n) for name, n in zip(names, (1, 4))}
    lines = [
        "# Corrected graph measurements",
        "",
        "Each row has eight paired rounds. Raw and x32 are median milliseconds per graph after warmup. "
        "Take the median of six calls per arm and divide raw by x32 within each pair. "
        "The speedup column gives the median of those ratios. Higher than 1× favors x32. "
        "Order splits show the four raw-first and four x32-first ratios as separate medians.",
        "",
        "The 128-call estimate charges each x32 call one 128th of its matrix setup time. "
        "Payback is the first whole call count whose estimated savings exceed setup, using the median "
        "paired difference in milliseconds. It has no finite estimate when that difference is zero or negative.",
    ]
    for full, title in ((True, "Full output matrices"), (False, "Smaller warm matrices")):
        lines += [
            "", f"## {title}", "",
            "| Width × rows | Study | Inputs | Raw ms | x32 ms | Speedup | Wins | Raw first / x32 first | "
            "128 calls | Payback calls |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for name, (setup, cases, _) in runs.items():
            for (k, m, n), values in cases.items():
                if (m in (151936, 201088)) != full:
                    continue
                r = contrast(values, setup[k, m]["pack_ms"])
                lines.append(f"| {k:,} × {m:,} | {name} | {n} | {r['raw']:.4f} | {r['x32']:.4f} | "
                             f"{r['paired']:.4f}× | {r['wins']}/8 | {r['raw_first']:.4f}× / {r['x32_first']:.4f}× | "
                             f"{r['charged']:.4f}× | {r['payback']} |")
    lines += [
        "", "## Packing and first touch", "",
        "Each matrix incurs one additional copy before any graph timing. "
        "The Linux process RSS readings come from /proc/self/status. Peak RSS is the process high-water "
        "mark reported separately by getrusage, which can reflect an earlier matrix. The two counters "
        "can differ slightly. All memory figures use MiB.",
        "",
        "| Width × rows | Study | Copy | Setup ms | RSS before → after | RSS change | Peak RSS | Minor / major faults |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, (setup, _, _) in runs.items():
        for (k, m), row in setup.items():
            before, after = (row[f"rss_{stage}_kib"]/1024 for stage in ("before", "after"))
            lines.append(f"| {k:,} × {m:,} | {name} | {row['bytes']/2**20:.2f} | {row['pack_ms']:.3f} | "
                         f"{before:.2f} → {after:.2f} | {after-before:+.2f} | {row['peak_kib']/1024:.2f} | "
                         f"{row['minor_faults']:,} / {row['major_faults']:,} |")
    lines += ["", "## Checks", ""]
    for name, (_, _, checked) in runs.items():
        lines.append(f"- {name} checked {checked:,} graph FP32 values and 91,392 direct guarded FP32 values.")
    lines += ["", f"Both runs used executable SHA-256 `{binaries[0]}`.", ""]
    return "\n".join(lines)


def verify():
    require((ROOT/"SHA256SUMS").read_text() == manifest(), "Archive fingerprints changed")
    require(inputs(ROOT/"pilot", ROOT) == CORRECTED, "Wrong corrected executable")
    rejected = ROOT/"invalid"
    require(inputs(rejected/"pilot", rejected) == INVALID, "Wrong archived executable")
    require(all(r["kind"] != "affinity" and "pack_cpus" not in r for r in records(rejected/"pilot")),
            "The invalid pilot must remain separate")
    require((ROOT/"tables.md").read_text(encoding="utf-8") == tables(ROOT), "Generated tables changed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, help="Print fresh tables for DIR/pilot and DIR/reuse")
    options = parser.parse_args()
    if options.replay:
        print(tables(options.replay), end="")
    else:
        verify()
        print("PASS archive hashes, worker assignments, dispatch, FP32 counts, summaries and tables")
