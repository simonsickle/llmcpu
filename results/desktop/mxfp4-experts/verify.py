"""Verify the recorded MXFP4 graph trials and recompute their paired statistics."""
import argparse
from hashlib import sha256
from itertools import permutations
import json
from math import isfinite
from pathlib import Path
import re
from statistics import median

HERE = Path(__file__).resolve().parent
TRIALS = {"single": (12, 24), "dual": (12, 24), "confirm": (24, 48)}
ARMS = ("mapped", "packed", "candidate")
ORDERS = tuple(permutations(ARMS))
OUTPUTS = 4 * 2880
CHECKS = ("LLMCPU_AVX512=512", "LLMCPU_AVX512=256", "LLMCPU_STOCK=1",
          "LLMCPU_NO_MXFP4=1", "LLMCPU_NO_PAIRS=1")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def verify_hashes():
    files = sorted(p for name in ("src", "raw") for p in (HERE / name).rglob("*") if p.is_file())
    lines = [f"{sha256(p.read_bytes()).hexdigest()}  {p.relative_to(HERE).as_posix()}\n" for p in files]
    require(len(files) == 37 and "".join(lines) == (HERE / "SHA256SUMS").read_text(),
            "Source or record checksum mismatch")
    # Only the hashes of the measured executables are included.
    common = {"mapped8.S", "candidate.hpp", "bench.cpp", "check.cpp"}
    for dual in (False, True):
        root = HERE / "src" / ("dual" if dual else "")
        expected = ({"../" + k for k in common} | {"dual.S"}) if dual else common
        seen = set()
        for line in (root / "proof.sha256").read_text().splitlines():
            h, name = line.split("  ")
            require(re.fullmatch("[0-9a-f]{64}", h) and name not in seen, "Invalid build record")
            if name not in ("bench", "check"):
                require(name in expected and sha256((root / name).read_bytes()).hexdigest() == h,
                        f"Source differs from measured build: {name}")
            seen.add(name)
        require(seen == expected | {"bench", "check"}, "Incomplete build record")


def verify_controls(root):
    for i, key in enumerate(CHECKS):
        want = ("PASS enabled=1 reference=1540 mixed=420 vector=564 E8M0=256" if i == 0 else
                "PASS enabled=0 reference=2524 mixed=0 vector=0 E8M0=0")
        require((root / (key + ".log")).read_text().splitlines() == [want], f"Failed guard {key}")
    for banks in (1, 8):
        log = (root / f"banks{banks}.log").read_text().splitlines()
        for msg in ("llmcpu MXFP4 rows AVX-512 VNNI", "llmcpu MXFP4 GEMV AVX-512 VNNI"):
            require(log.count(msg) == 1, f"Missing or repeated marker {msg}")


def unique(items):
    obj = dict(items)
    require(len(obj) == len(items), "Duplicate JSON key")
    return obj


def sample(rows, banks, slots, rounds, repetitions):
    """Verify a shape, then return the per-round median times and layout control."""
    require(len(rows) == 3 * rounds, "Missing or extra arm")
    times = {arm: [] for arm in ARMS}
    delta = rows[0]["layout_delta"]
    require(type(delta) is int and 0 < delta <= OUTPUTS * banks, "Invalid layout control")
    for i in range(rounds):
        for pos, arm in enumerate(ORDERS[i % len(ORDERS)]):
            row = rows[i * 3 + pos]
            expected = dict(workers=3, banks=banks, slots=slots, round=i, position=pos, arm=arm,
                            reference="packed" if arm == "packed" else "mapped",
                            coverage=OUTPUTS * banks, checked_rows=OUTPUTS * (2 * banks + repetitions),
                            layout_delta=delta)
            require(set(row) == expected.keys() | {"ms"} and
                    all(type(row[k]) is type(v) and row[k] == v for k, v in expected.items()),
                    f"Dispatch, order or reference mismatch at {banks}/{slots}/{i}/{pos}")
            ms = row["ms"]
            require(type(ms) is list and len(ms) == repetitions and
                    all(type(v) is float and isfinite(v) and v > 0 for v in ms), "Invalid timings")
            times[arm].append(median(ms))
    return times, delta


def ratios(times, control="mapped"):
    return [a / b for a, b in zip(times[control], times["candidate"], strict=True)]


def weighted(shapes):
    return {arm: [2 * a + b for a, b in zip(shapes[1][arm], shapes[4][arm], strict=True)]
            for arm in ARMS}


def result(values):
    return f"{median(values):.4f}× ({sum(v > 1 for v in values)}/{len(values)})"


def raw_summary(banks, shapes, deltas):
    """Reconstruct the original console summary from the retained JSONL timings."""
    lines = []
    for slots, times in shapes.items():
        lines.append(f"banks={banks} slots={slots} differing packed FP32 rows={deltas[slots]}/{OUTPUTS*banks}")
        lines.append("  median ms " + " ".join(f"{arm}={median(times[arm]):.5f}" for arm in ARMS))
        for arm, note in (("mapped", "matched math"), ("packed", "timing only")):
            values = ratios(times, arm)
            lines.append(f"  {arm}/candidate ({note}) {median(values):.4f}x "
                         f"wins {sum(v > 1 for v in values)}/{len(values)} " +
                         " ".join(f"{v:.3f}" for v in values))
    values = ratios(weighted(shapes))
    lines.append(f"banks={banks} 2:1 weighted median {median(values):.4f}x "
                 f"wins {sum(v > 1 for v in values)}/{len(values)} (synthetic estimate)")
    return "\n".join(lines) + "\n"


def trial(root, rounds, repetitions, layout):
    verify_controls(root)
    cases = {}
    summary = ""
    for banks in (1, 8):
        lines = (root / f"banks{banks}.jsonl").read_text().splitlines()
        require(len(lines) == 6 * rounds, f"Incomplete graph records in {root.name}")
        shapes, deltas = {}, {}
        for i, slots in enumerate((1, 4)):
            rows = [json.loads(line, object_pairs_hook=unique)
                    for line in lines[3 * i * rounds:3 * (i + 1) * rounds]]
            times, delta = sample(rows, banks, slots, rounds, repetitions)
            require(layout.setdefault((banks, slots), delta) == delta, "Inputs or reference changed")
            shapes[slots], deltas[slots] = times, delta
        cases[banks] = shapes
        summary += raw_summary(banks, shapes, deltas)
    return cases, summary


def report(raw, archived=True):
    table = ["# MXFP4 expert graph timings", "",
             "Each row compares the candidate against its controls in the same run. "
             "Times are medians of within-round medians in milliseconds. "
             "Ratios are medians of paired control times divided by candidate times. "
             "Values above one favor the candidate. Parentheses show faster pairs. "
             "Only the mapped comparison has matching FP32 arithmetic.", "",
             "| Run | Banks | Inputs | Mapped ms | Packed ms | Candidate ms | vs mapped | vs packed |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    cost = ["## Estimated cost of two shared projections and one distinct projection", "",
            "Each arm contributes twice its one-input time plus its four-input time in a given round. "
            "The two rightmost columns split the mapped comparison by arm order. "
            "The experiment times each graph separately.", "",
            "| Run | Banks | vs mapped | Mapped before candidate | Candidate before mapped |",
            "|---|---:|---:|---:|---:|"]
    layout = {}
    for name, (rounds, repetitions) in TRIALS.items():
        directory = raw / name
        cases, summary = trial(directory, rounds, repetitions, layout)
        if archived:
            require((directory / "summary.txt").read_text() == summary, "Summary differs from raw records")
        for banks, shapes in cases.items():
            label = f"[{name}](raw/{name}/banks{banks}.jsonl)"
            for slots, times in shapes.items():
                ms = " | ".join(f"{median(times[arm]):.5f}" for arm in ARMS)
                table.append(f"| {label} | {banks} | {slots} | {ms} | "
                             f"{result(ratios(times))} | {result(ratios(times, 'packed'))} |")
            gains = ratios(weighted(shapes))
            first = [v for i, v in enumerate(gains)
                     if ORDERS[i % 6].index("mapped") < ORDERS[i % 6].index("candidate")]
            last = [v for i, v in enumerate(gains)
                    if ORDERS[i % 6].index("mapped") > ORDERS[i % 6].index("candidate")]
            cost.append(f"| {name} | {banks} | {result(gains)} | {result(first)} | {result(last)} |")
    changes = ["## Packed control", "",
               "Number of different FP32 outputs in one reference sweep using the same synthetic values. "
               "The counts agree across the separate runs. Repeated comparisons are excluded.", "",
               "| Banks | Inputs | Different output rows |", "|---:|---:|---:|"]
    for (banks, slots), n in layout.items():
        changes.append(f"| {banks} | {slots} | {n:,} / {OUTPUTS*banks:,} |")
    return "\n".join([*table, "", *cost, "", *changes]) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rerun", type=Path, help="Check new trial folders from run.sh")
    parser.add_argument("--tables", action="store_true", help="Print the recomputed Markdown tables")
    args = parser.parse_args()
    if not args.rerun:
        verify_hashes()
        rebuild = HERE / "rebuild"
        files = sorted(p for p in (rebuild / "raw").rglob("*") if p.is_file())
        hashes = [f"{sha256(p.read_bytes()).hexdigest()}  {p.relative_to(rebuild).as_posix()}\n" for p in files]
        require(len(files) == 27 and "".join(hashes) == (rebuild / "SHA256SUMS").read_text(),
                "Rebuild checksum mismatch")
        require(report(rebuild / "raw", archived=False) == (rebuild / "timings.md").read_text(),
                "Rebuild timing table differs from measurements")
    text = report((args.rerun or HERE) / "raw", archived=not args.rerun)
    if args.tables:
        print(text, end="")
    else:
        if not args.rerun:
            require(text == (HERE / "timings.md").read_text(), "Timing table differs from measurements")
        print("Verified three runs, six bank trials and all guard logs" if args.rerun else
              "Verified the original and rebuilt experiments, twelve bank trials and all guard logs")


if __name__ == "__main__":
    main()
