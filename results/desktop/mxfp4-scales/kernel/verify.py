"""Validate the pinned MXFP4 kernel experiment without loading the model."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
PINS = {
    "sources.sha256": "997fa23c71beaa6f27044e620314f4dea2876d99da03964534ed9f2818cd71dd",
    "guards.sha256": "b5152e32f56210a93ab59ac986f33afc6f715964258e67ee3799a42be2481092",
    "binary.sha256": "4ad56af592763d30da8a8eaa7e6493f2d3dde97599c6e534a240c39bfc4902e9",
    "build.log": "e60c4853a66d7c9bac2dd04c4bcb58b089105722d1d217d9272561e196a51240",
    "resident.jsonl": "ce608c62778a20441aa8e314ceaf457b31157285f9715852cf47b6436f1d2ace",
    "stream.jsonl": "a3f95f18f221a6af93887a6861e59fa576bb8d67038700ff956f1a45cbe7ddb8",
}
ORDER = "011010010110"


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def validate_archive():
    root = HERE / "raw"
    for file, expected in PINS.items():
        need(sha256((root / file).read_bytes()).hexdigest() == expected, file)
    for name, directory in (("sources", HERE), ("guards", root)):
        for line in (root / f"{name}.sha256").read_text().splitlines():
            expected, file = line.split("  ")
            need(sha256((directory / file).read_bytes()).hexdigest() == expected, file)
    guard = (root / "guards/normal.log").read_text().strip()
    need(guard == "PASS mxscale65 scores=74616 direct_hits=528 replay_tiles=8418 declines=20 "
                  "positive_zero=112 negative_zero=16 exponents=256 guard_ends=2", "guard totals")
    log = (root / "build.log").read_text().splitlines()
    need(guard in log and log.count("PASS mxscale65 disabled") == 7, "guard build")


def parse(path, banks):
    data = [json.loads(line) for line in path.read_text().splitlines()]
    rows = 2880 * banks
    tiles = rows // 4
    misses = sum((7 * t + 1152) % 2304 < 7 for t in range(tiles))
    need(len(data) == 30 and data[0] == dict(banks=banks, rows=rows, tiles=tiles,
         failures=misses, bytes_per_arm=2880*32*90*17), "workload")
    need(data[-1] == dict(scores_compared=30*rows, complete=True), "score count")
    sequence = [(-1, p, a) for p, a in enumerate((0, 1, 1, 0))]
    sequence += [(i, p, int(a) ^ p) for i, a in enumerate(ORDER) for p in (0, 1)]
    for record, expected in zip(data[1:-1], sequence, strict=True):
        need(set(record) == {"arm", "pair", "position", "wall_ns", "cpu_ns"} and
             all(type(v) is int for v in record.values()) and
             (record["pair"], record["position"], record["arm"]) == expected and
             min(record["wall_ns"], record["cpu_ns"]) > 0, "pair order or clock")
    pairs = [sorted(data[i:i+2], key=lambda r: r["arm"]) for i in range(5, 29, 2)]
    def ratios(key):
        return [a[key] / b[key] for a, b in pairs]
    wall = ratios("wall_ns")
    orders = [median(rate for a, rate in zip(ORDER, wall) if a == label) for label in "01"]
    times = [median(pair[arm]["wall_ns"] for pair in pairs) / 1e6 for arm in (0, 1)]
    row = (f"| [{banks}](raw/{path.name}) | {misses} / {tiles:,} | {times[0]:.3f} | "
           f"{times[1]:.3f} | {median(wall):.4f}× | {median(ratios('cpu_ns')):.4f}× | "
           f"{sum(r > 1 for r in wall)}/12 | {orders[0]:.4f}× | {orders[1]:.4f}× |")
    return row, data[-1]["scores_compared"]


def summary(directory):
    text = ["# One-input MXFP4 scale lookup", "",
            "[Protocol](README.md) · [Guard log](raw/guards/normal.log) · [Build](raw/build.log)", "",
            "Each trial processes 141,004,800 logical weight bytes on one CPU. Times are independent "
            "median wall milliseconds. Ratios divide current time by candidate time within a pair. "
            "A win requires a shorter candidate wall time.", "",
            "| Banks | Misses per sweep | Current ms | Candidate ms | Wall | CPU | Wins | Current first | Candidate first |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    count = 0
    for file, banks in (("resident.jsonl", 1), ("stream.jsonl", 32)):
        row, comparisons = parse(directory / file, banks)
        text.append(row)
        count += comparisons
    text += ["", f"The two synthetic runs compared {count:,} FP32 outputs with GGML across untimed "
             "coverage passes, warm-ups and timed trials. The one-bank trial checks the final output "
             "after 32 sweeps. A separate native guard checked 74,616 FP32 values.", ""]
    return "\n".join(text)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--fresh", type=Path, help="Check separate raw timing logs without historical pins")
    mode.add_argument("--write", action="store_true", help="Regenerate the archived summary")
    args = ap.parse_args()
    if args.fresh is not None:
        print(summary(args.fresh))
    else:
        validate_archive()
        result = summary(HERE / "raw")
        path = HERE / "summary.md"
        if args.write:
            path.write_text(result)
        need(result == path.read_text(), "summary drift")
        print("Verified linked sources, native guards, 24 pairs and summary.")
