"""Validate sampled aggregate counts and recreate the measured table offline."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import sample

ROOT = Path(__file__).resolve().parent
INSPECTOR = "9bc83dce5b1f7ad0763982950ebc8e8868139ae992fa5516011b274f8ca1b2b0"
HEADER = "e2c0bbc8349f9572fc7cb7b1035f3d61985a802ccb93c394f41b9a0b3399db07"
RUNS = {
    "pilot": (65, 4, 2, "4674486b59eb67886116abca4ff9117b887c56cd83767d326c41ec7b18eb373b"),
    "refine": (165, 32, 1, "484bda889282d25b410be0a8e5813b972af6a8c3b109f47c2946a0279a117dfa"),
}
WINDOWS = ((96, 127), (112, 127), (116, 131), (112, 143))


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def load(name):
    seed, experts, tiles, digest = RUNS[name]
    raw = (ROOT / "raw" / f"{name}.json").read_bytes()
    need(sha256(raw).hexdigest() == digest, f"{name} identity")
    result = json.loads(raw)
    nt = 72 * experts * tiles
    checks = dict(schema=1, model=sample.GGUF.name, expected_sha256=sample.EXPECTED_SHA,
                  full_hash_verified=False, size=sample.EXPECTED_SIZE, directory_bytes=13008288,
                  directory_sha256=HEADER, script_sha256=INSPECTOR, seed=seed,
                  experts_per_layer=experts, tiles_per_expert_projection=tiles,
                  bytes_requested=(16 << 20) + nt * 6120, row_bytes=nt * 6120)
    need(all(result[k] == v for k, v in checks.items()), f"{name} metadata")
    positions = set(sample.selections(seed, experts, tiles))
    need(len(positions) == nt and all(0 <= rows[0] <= rows[-1] < 2880 and
         rows[0] % 64 < 16 and rows == tuple(rows[0] + i * 16 for i in range(4))
         for _, _, _, rows in positions), f"{name} sampling geometry")
    total_hist, total_spans = Counter(), Counter()
    groups = result["measurements"]
    need(set(groups) == {"all", *sample.ROLES}, f"{name} projection roles")
    for role in (*sample.ROLES, "all"):
        record = groups[role]
        hist = Counter({int(k): v for k, v in record["histogram"].items()})
        spans = Counter({tuple(map(int, k.split("-"))): v for k, v in record["tile_ranges"].items()})
        need(all(0 <= k <= 255 and n > 0 for k, n in hist.items()), "Exponent histogram")
        need(all(0 <= a <= b <= 255 and n > 0 and a in hist and b in hist
                 for (a, b), n in spans.items()), "Tile endpoints")
        expected = nt if role == "all" else nt // 3
        need(sum(spans.values()) == expected and sum(hist.values()) == expected * 360, "Sample count")
        need(json.loads(json.dumps(sample.report(hist, spans))) == record, "Window search")
        if role == "all":
            need(total_hist == hist and total_spans == spans, "Combined sample")
        else:
            total_hist.update(hist)
            total_spans.update(spans)
    need(sum(result["misses_96_127_by_layer"].values()) == outside(groups["all"], 96, 127)[1],
         "Layer miss count")
    return groups, positions


def outside(group, lo, hi):
    misses = sum(n for code, n in group["histogram"].items() if not lo <= int(code) <= hi)
    failed = sum(n for span, n in group["tile_ranges"].items()
                 if any(not lo <= int(v) <= hi for v in span.split("-")))
    return misses, failed


def table():
    need(sha256((ROOT / "sample.py").read_bytes()).hexdigest() == INSPECTOR, "Inspector identity")
    docs = ["# MXFP4 scale coverage on GPT-OSS 20B", "",
            "[Method and replay](README.md) · [Pilot](raw/pilot.json) · [All experts](raw/refine.json)", "",
            "A failing tile contains at least one scale outside the inclusive interval. The break-even column "
            "assumes a complete provisional computation followed by an ordinary four-row replay on failure. "
            "These thresholds do not measure throughput.", "",
            "| Sample | Exponents | Failed scales | Failed tiles | Tile miss rate | Break-even |",
            "| --- | ---: | ---: | ---: | ---: | ---: |"]
    rows = []
    seen = set()
    for name in RUNS:
        groups, positions = load(name)
        need(not seen.intersection(positions), "Overlapping positions")
        seen.update(positions)
        g = groups["all"]
        for lo, hi in WINDOWS:
            scales, tiles = outside(g, lo, hi)
            n = g["tiles"]
            docs.append(f"| {name} | {lo}–{hi} | {scales:,} / {g['scales']:,} | {tiles:,} / {n:,} | "
                        f"{100 * tiles / n:.3f}% | {n / (n - tiles):.6f}× |")
        for role in sample.ROLES:
            group = groups[role]
            counts = [outside(group, *w)[1] for w in WINDOWS[1:]]
            rows.append(f"| {name} | {role} | {group['min']}–{group['max']} | {group['tiles']:,} | "
                        f"{counts[0]} | {counts[1]} | {counts[2]} |")
    docs += ["", "## Failed tiles by projection", "",
             "| Sample | Role | Observed range | Tiles | 112–127 | 116–131 | 112–143 |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: |", *rows, "",
             "The two schedules sampled distinct tiles. Each selected expert contributes one tile "
             "per projection in the larger sample. Frequencies can differ when the router chooses "
             "specific experts on real prompts.", ""]
    return "\n".join(docs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Regenerate summary.md")
    args = parser.parse_args()
    text = table()
    target = ROOT / "summary.md"
    if args.write:
        target.write_text(text)
    need(target.read_text() == text, "Stale summary")
    print("Verified both GGUF sampling schedules, raw reports and derived tables.")


if __name__ == "__main__":
    main()
