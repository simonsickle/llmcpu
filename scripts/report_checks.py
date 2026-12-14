"""Validate the CPU parity artifacts before publishing their timing summary."""
import argparse
import json
import math
from pathlib import Path
import re
from statistics import median

from check_desktop import CHUNKS
from local import MODELS


def matching(values, description):
    values = list(values)
    if not values or any(v != values[0] for v in values):
        raise ValueError(f"Mismatched {description}")
    return values[0]


def fingerprint(values, description):
    value = matching(values, description)
    if not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError(f"Invalid digest for {description}")
    return value


def validate(scores, vocab, greedy):
    model = matching([report["model"] for report in (scores, vocab, greedy)], "model names")
    runs = scores["runs"]
    positions, width = sum(CHUNKS), vocab["tokens"]
    if scores["chunks"] != CHUNKS or [r["engine"] for r in runs] != ["stock", "cpu", "tuned"]:
        raise ValueError("Incomplete score comparison")
    for key in ("input_sha256", "top_sha256", "logits_sha256"):
        fingerprint((r[key] for r in runs), key)
    for r in runs:
        if (r["positions"] != positions or r["width"] != width or r["logits"] != positions*width
                or r["different_top_positions"] or r["different_logit_rows"]):
            raise ValueError("The score comparison is incomplete or contains differences")
        trace = "\n".join(r["evidence"])
        if ("AVX-VNNI" in trace) != (r["engine"] != "stock") or (
                r["engine"] == "stock" and " stock" not in trace):
            raise ValueError("Missing CPU dispatch evidence")
    if runs[0]["threads"] != runs[1]["threads"] or runs[0]["batch_threads"] != runs[1]["batch_threads"]:
        raise ValueError("The fixed-worker comparison uses different worker counts")
    tables = vocab["runs"]
    if set(tables) != {"cpu", "stock"} or not tables["cpu"] or width <= 0 or vocab["merges"] <= 0:
        raise ValueError("Missing BPE comparison")
    trials = matching((len(ts) for ts in tables.values()), "vocabulary trial counts")
    fingerprint((t["sha256"] for ts in tables.values() for t in ts), "tokenizer tables")
    for engine, ts in tables.items():
        for t in ts:
            if not math.isfinite(t["load_ms"]) or t["load_ms"] <= 0:
                raise ValueError("Invalid vocabulary timing")
            if ("llmcpu parallel BPE vocabulary" in t["evidence"]) != (engine == "cpu"):
                raise ValueError("Missing tokenizer dispatch evidence")
        matching([median(t["load_ms"] for t in ts), vocab["median_ms"][engine]], "vocabulary median")

    samples = greedy["scan_then_chain_us"]
    if (not 0 < len(samples) == greedy["verified"] <= greedy["steps"]
            or any(len(t) != 2 or any(type(v) is not int or v < 0 for v in t) for t in samples)):
        raise ValueError("Invalid greedy comparison")
    matching([list(map(median, zip(*samples))), [greedy["scan_median_us"], greedy["chain_median_us"]]],
             "greedy medians")
    return dict(model=model, positions=positions, tokens=width, scores=width*positions,
                merges=vocab["merges"], trials=trials, times=vocab["median_ms"],
                verified=greedy["verified"], steps=greedy["steps"],
                scan=greedy["scan_median_us"], chain=greedy["chain_median_us"])


def report(root, models):
    rows = {}
    for name in models:
        def load(suffix):
            return json.loads((root / f"{name}{suffix}.json").read_text(encoding="utf-8"))
        row = validate(load(""), load("-vocab"), load("-greedy"))
        if row["model"] != MODELS[name] or name in rows:
            raise ValueError(f"Wrong or duplicated model {name}")
        rows[name] = row

    lines = ["# CPU numerical checks", "",
             f"All {sum(r['scores'] for r in rows.values()):,} reference scores matched bit for bit in both "
             "optimized runs. The first uses the same worker counts as the reference. The second uses the "
             "launcher's prompt worker counts and expert scheduling.", "",
             "Each run compares every float32 vocabulary score at each position. The checker verifies identical "
             "input IDs and compares SHA-256 digests for both the full stream and individual rows. "
             f"The consecutive input chunks contain {', '.join(map(str, CHUNKS))} tokens.", "",
             "| Model | Positions | Vocabulary | Scores per run | Changed rows | Changed winners |",
             "|---|---:|---:|---:|---:|---:|"]
    for name, r in rows.items():
        lines.append(f"| {name} | {r['positions']} | {r['tokens']:,} | {r['scores']:,} | 0 | 0 |")
    lines += ["", "## Tokenizer loading", "",
              "All token strings, decoded pieces, attributes, scores and ranked byte-pair merges matched. "
              "Times are medians from independent vocabulary-only loads. The test alternates launch order.", "",
              "| Model | Merges | Trials per build | Stock (ms) | Optimized (ms) |",
              "|---|---:|---:|---:|---:|"]
    for name, r in rows.items():
        lines.append(f"| {name} | {r['merges']:,} | {r['trials']} | {r['times']['stock']:.1f} | "
                     f"{r['times']['cpu']:.1f} |")
    lines += ["", "## Greedy token selection", "",
              "The checker runs the AVX2 scan and then the full sampling chain on the same scores. It aborts "
              "if their choices differ. Ineligible selections use the full chain and do not count as verified. "
              "The timings cover selection alone. Running the scan first can warm the cache for the full chain.", "",
              "| Model | Verified / generated | Median scan (µs) | Median full chain (µs) |",
              "|---|---:|---:|---:|"]
    for name, r in rows.items():
        lines.append(f"| {name} | {r['verified']} / {r['steps']} | {r['scan']:g} | {r['chain']:g} |")
    lines += ["", "These comparisons cover the listed CPU runs and input sequences. They do not establish "
              "identity across different prompt chunking, speculative decoding, GPU arithmetic or other models.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--models", nargs="+", choices=list(MODELS), default=["qwen4", "inkling2", "qwen38"])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = report(args.directory, args.models)
    if args.out:
        args.out.write_text(result, encoding="utf-8")
    else:
        print(result, end="")
