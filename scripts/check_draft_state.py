"""Compare greedy MTP windows after different uncached requests in the same slot."""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
from unittest.mock import patch

import bench_desktop as bench
import local

# The long prompt is observed first, immediately after the short one,
# and again after itself. The same pair of lengths caught a stale row.
ORDER = (256, 32, 256, 256, 32)
MARKER = "llmcpu MTP fresh predecessor"


def split_windows(lines, requests):
    groups = []
    for line in lines:
        if line == MARKER:
            groups.append([])
        if line.startswith("llmcpu window "):
            match = re.fullmatch(r"llmcpu window (\d+) (\d+) (0\.\d{6}|1\.000000) \d+ \d+", line)
            if not groups or not match or int(match[2]) > int(match[1]) or not int(match[1]):
                raise ValueError("Incomplete MTP window trace")
            groups[-1].append((int(match[1]), int(match[2]), match[3]))
    if len(groups) != len(requests) or not all(groups):
        raise ValueError("Expected a new predecessor and verification windows on every fresh request")
    return groups


def validate(record):
    if record["model"] not in ("qwen4", "qwen38") or record["limit"] not in (1, 3):
        raise ValueError("Unexpected model or MTP settings")
    if record["steps"] < 8 or record["scope"] not in ("recent", "full"):
        raise ValueError("Invalid measurement settings")
    samples = record["requests"]
    if tuple(item["inputs"] for item in samples) != ORDER:
        raise ValueError("Missing prompt transition")
    groups = split_windows(record["trace"], samples)
    observed = defaultdict(set)
    for x, ws in zip(samples, groups, strict=True):
        if (x["cache_n"] != 0 or x["outputs"] != record["steps"] or
                not all(re.fullmatch("[0-9a-f]{64}", x[k]) for k in ("prompt_sha256", "output_sha256")) or
                any(n > record["limit"] for n, _, _ in ws)):
            raise ValueError("Incorrect prompt, cache, output length or window width")
        seen = sum(n for n, _, _ in ws)
        kept = sum(k for _, k, _ in ws)
        if not (seen == x["offered"] and kept == x["accepted"] and 0 <= kept < x["outputs"]):
            raise ValueError(f"Inconsistent MTP trace counts: {seen}, {kept} vs {x['offered']}, {x['accepted']}")
        observed[x["inputs"]].add((x["prompt_sha256"], x["output_sha256"], tuple(ws)))
    if any(len(events) != 1 for events in observed.values()):
        raise ValueError("The preceding request affected the answer, window counts or confidence")
    return groups


def run(name, limit, scope, steps):
    model = local.resolve_model(name)
    th, mask = local.cpu_options(model, None, None)
    with patch.dict(os.environ, {"LLMCPU_TRACE_DRAFT": "1"}), local.running(
            model, "cpu", th, 4096, mask=mask, bench=True, draft="mtp", draft_tokens=limit,
            draft_recent=scope=="recent", extra=["-lv", "4"]) as client:
        prompts = {k: bench.workload(client, k) for k in set(ORDER)}
        items = []
        for k in ORDER:
            text, ids = prompts[k]
            out = local.measure(client, text, steps, expected=k)
            tm = out["timings"]
            items.append(dict(inputs=k, outputs=tm["predicted_n"], cache_n=tm.get("cache_n", 0),
                              prompt_sha256=bench.digest(ids), output_sha256=bench.digest(out["tokens"]),
                              offered=tm["draft_n"], accepted=tm["draft_n_accepted"]))
            print(name, limit, scope, k, tm["draft_n"], tm["draft_n_accepted"],
                  items[-1]["output_sha256"][:12], flush=True)
    bench.evidence("cpu", client.evidence)
    if ("llmcpu recent target logits AVX2" in client.evidence) != (scope=="recent"):
        raise ValueError("Unexpected vocabulary method")
    trace = [s for s in client.evidence if s == MARKER or s.startswith("llmcpu window ")]
    return dict(model=name, gguf=model.name, limit=limit, scope=scope, steps=steps,
                binary_sha256=hashlib.sha256(client.binary.read_bytes()).hexdigest(),
                threads=th, mask=mask, requests=items, trace=trace)


def report(records):
    lines = ["# Checking the first draft state", "",
             "Each row starts one local CPU server with a fixed greedy MTP limit. In the same slot it "
             "receives 256, 32, 256, 256 and 32 input tokens in that order, with no reused prompt. "
             "For each prompt the test compares the output token hash, every verification window’s "
             "proposal and acceptance counts, and the product of draft confidences rounded to six "
             "decimals. Wall times in the diagnostic trace are ignored.", "",
             "| Model | Vocabulary | Limit | Output per request | Requests | Windows | Accepted / proposed |",
             "|---|---|---:|---:|---:|---:|---:|"]
    seen = set()
    for r in records:
        key = (r["model"], r["scope"], r["limit"])
        if key in seen:
            raise ValueError("Duplicate test")
        seen.add(key)
        groups = validate(r)
        n = sum(map(len, groups))
        hits = sum(x["accepted"] for x in r["requests"])
        total = sum(x["offered"] for x in r["requests"])
        lines.append(f"| {key[0]} | {key[1]} | {key[2]} | {r['steps']} | {len(groups)} | {n} | {hits} / {total} |")
    if not seen:
        raise ValueError("No checked transitions")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", nargs="+", choices=("qwen4", "qwen38"))
    p.add_argument("--limits", nargs="+", type=int, choices=(1, 3), default=[1, 3])
    p.add_argument("--scope", nargs="+", choices=("full", "recent"), default=["recent", "full"])
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    if not 8 <= args.steps <= 2048:
        p.error("Use 8 to 2048 output tokens")
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in args.models:
        for limit in args.limits:
            for scope in args.scope:
                path = args.out / f"{name}-{scope}-{limit}.json"
                result = run(name, limit, scope, args.steps)
                path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
                validate(result)
                rows.append(result)
    if args.report:
        args.report.write_text(report(rows), encoding="utf-8", newline="\n")
