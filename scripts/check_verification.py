"""Compare batched target verification with one-token decoding on the same fixed IDs."""
import argparse
import json
import os
from pathlib import Path
import re
import time
from unittest.mock import patch

import check_desktop
import local


def paired_dispatch(name, lines, active):
    mapped = any(re.match(r"llmcpu mapped dense Q8D [1-9]\d* matrices", line) for line in lines)
    panel = "llmcpu paired Q8_0 prompt AVX-VNNI" in lines
    if mapped != active or panel != active or (active and name != "qwen4"):
        raise ValueError("Missing or unexpected paired Q8_0 verification path")


def compare(name, prefix, widths, masks, grouped_kv=False, paired=False):
    model = local.resolve_model(name)
    runs = []
    reference = []
    for width, mask in [(1, 0), *((w, m) for w in widths for m in masks)]:
        options = {"LLMCPU_STABLE": str(mask)}
        if grouped_kv:
            options.update(LLMCPU_GROUPED_KV="1" if width > 1 else "0",
                           LLMCPU_VERIFY_BATCH="2", LLMCPU_PRIVATE_KV="2")
        with patch.dict(os.environ, options):
            record, rows = check_desktop.compute(model, "tuned", width, prefix,
                                                 dense="q8d" if paired and width>1 else None)
        paired_dispatch(name,record["evidence"],paired and width>1)
        if mask and f"llmcpu verification order {mask}" not in record["evidence"]:
            raise ValueError("Requested verification order was never selected")
        if grouped_kv and (("llmcpu grouped KV F16C" in record["evidence"]) != (width>1)):
            raise ValueError("Unexpected grouped attention dispatch")
        if not reference:
            reference = rows
        elif any(record[k] != runs[0][k] for k in ("prefix_sha256", "input_sha256", "width", "threads")):
            raise ValueError("Unequal inputs or execution settings")
        tops = [prefix+i for i, (a, b) in enumerate(zip(reference, rows, strict=True)) if a[0] != b[0]]
        logits = [prefix+i for i, (a, b) in enumerate(zip(reference, rows, strict=True)) if a[1] != b[1]]
        print(f"{name} prefix {prefix} group {width} mode {mask} "
              f"changed rows {len(logits)}/64, top IDs {len(tops)}/64", flush=True)
        runs.append(dict(group=width, order=mask, different_top_positions=tops, different_logit_rows=logits,
                         **record))
    return dict(name=name, model=model.name, prefix=prefix, runs=runs, grouped_kv=grouped_kv, paired=paired)


def report(folder):
    lines = ["# Verifying several proposed tokens together", "",
             "Each comparison feeds the target the same prompt followed by 64 predetermined input tokens. "
             "The single-token reference and each verification width see the same history, even after a mismatch. "
             "The checker compares the SHA-256 of every complete FP32 vocabulary vector and its top token. "
             "The prefix length counts the prompt only. Indices in the raw files start at zero.", "",
             "Ordinary verification can sum floating-point values in a different order. The ordered mode "
             "shares weight loads while matching the decoding order for small matrix products and attention. "
             "Both use the full target. This test covers the listed histories and batch sizes. "
             "It cannot prove that every possible generation will be identical.", "",
             "| Model | Prefix | Group width | Order | Scores compared | Changed vectors | Changed top IDs |",
             "|---|---:|---:|---|---:|---:|---:|"]
    grouped = paired = None
    for path in sorted(folder.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        name, prefix, runs = data["name"], data["prefix"], data["runs"]
        if grouped is None:
            grouped = data.get("grouped_kv",False)
            paired = data.get("paired",False)
            if paired:
                lines[2:2] = ["Verification reads the paired Q8_0 panels from disk. The direct "
                              "reference reads the original GGUF. A one-token prefix forces the "
                              "multi-token kernel to run on the continuation itself.", ""]
            if grouped:
                lines[2:2] = ["The direct reference uses individual attention heads. Verification "
                              "shares each FP16 key and value across two or three FP32 query heads. "
                              "Eligible multi-token runs use the larger worker pool and private "
                              "reduction with the reference partition boundaries.", ""]
        if paired != data.get("paired",False):
            raise ValueError("Cannot combine paired and ordinary Q8_0 checks")
        if grouped != data.get("grouped_kv",False):
            raise ValueError("Cannot combine grouped and ordinary attention checks")
        if local.MODELS[name] != data["model"] or not runs or runs[0]["group"] != 1:
            raise ValueError(f"Invalid reference in {path}")
        seen = set()
        for r in runs:
            key = (r["group"], r["order"])
            if (key in seen or r["prefix"] != prefix or r["positions"] != 64 or r["logits"] != 64*r["width"]
                    or any(r[k] != runs[0][k] for k in ("input_sha256", "prefix_sha256", "width", "threads"))):
                raise ValueError(f"Invalid measurements in {path}")
            seen.add(key)
            paired_dispatch(name,r["evidence"],paired and r["group"]>1)
            if paired and r["group"]>1 and r["order"]!=15:
                raise ValueError("Paired verification requires ordered reduction")
            if grouped and (("llmcpu grouped KV F16C" in r["evidence"]) != (r["group"]>1) or
                    (r["group"]>1 and r["order"]!=15)):
                raise ValueError("Missing or unexpected grouped attention implementation")
            if r["order"] and f"llmcpu verification order {r['order']}" not in r["evidence"]:
                raise ValueError("Missing dispatch evidence")
            for field, changed in (("logits_sha256", "different_logit_rows"), ("top_sha256", "different_top_positions")):
                delta = r[changed]
                if (not re.fullmatch("[0-9a-f]{64}", r[field]) or (r[field] != runs[0][field]) != bool(delta)
                        or sorted(set(delta)) != delta or any(not prefix <= x < prefix+64 for x in delta)):
                    raise ValueError(f"Invalid differences in {path}")
            if not set(r["different_top_positions"]).issubset(r["different_logit_rows"]):
                raise ValueError("Changed top ID without a logit difference")
            if r["group"] > 1:
                order = {0: "ordinary", 15: "ordered"}.get(r["order"], f"mask {r['order']}")
                lines.append(f"| {name} | {prefix} | {r['group']} | {order} | {r['logits']:,} | "
                             f"{len(r['different_logit_rows'])} | {len(r['different_top_positions'])} |")
    if not any(folder.glob("*.json")):
        raise ValueError("No verification runs")
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", nargs="+", choices=["inkling2", "qwen4", "qwen38"])
    p.add_argument("--prefixes", type=int, nargs="+", default=[32, 248, 509])
    p.add_argument("--widths", type=int, nargs="+", default=[4, 8, 32])
    p.add_argument("--masks", type=int, nargs="+", default=[0, 15])
    p.add_argument("--paired", action="store_true", help="Verify offline paired Q8_0 panels against original Qwen4 weights")
    p.add_argument("--grouped-kv", action="store_true", help="Verify ordered groups against individual query heads")
    p.add_argument("--out", type=Path, default=local.ROOT / "local-runs" / time.strftime("verification-%Y%m%d-%H%M%S"))
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    if args.report:
        args.report.write_text(report(args.out), encoding="utf-8")
    else:
        if args.grouped_kv or args.paired:
            args.masks = [15]
        if args.paired and args.models != ["qwen4"]:
            p.error("Paired Q8_0 panels require Qwen4 alone")
        if args.grouped_kv:
            if min(args.prefixes)+64 <= 256:
                p.error("Choose prefixes that reach the second KV page for grouped attention")
        for values, lo, hi in ((args.prefixes, 1, 960), (args.widths, 2, 64), (args.masks, 0, 15)):
            if len(set(values)) != len(values) or any(not lo <= n <= hi for n in values):
                p.error(f"Expected unique integers between {lo} and {hi}.")
        args.out.mkdir(parents=True, exist_ok=True)
        for model in args.models:
            for prefix in args.prefixes:
                file = args.out / f"{model}-p{prefix:03d}.json"
                if file.exists():
                    raise FileExistsError(file)
                result = compare(model, prefix, args.widths, args.masks, args.grouped_kv, args.paired)
                file.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
