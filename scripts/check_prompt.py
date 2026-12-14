"""Compare next-token distributions after regrouped prompt products on identical token histories."""
import argparse
import json
import math
import os
from pathlib import Path
from statistics import fmean
import time
from unittest.mock import patch

import check_desktop
import local


def compare_scores(original, regrouped):
    import numpy as np

    a = np.asarray(original, dtype=np.float64)
    b = np.asarray(regrouped, dtype=np.float64)
    if a.ndim != 1 or a.shape != b.shape or not a.size or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("Expected equal, finite logit vectors.")
    diff = b-a
    la, lb = a-a.max(), b-b.max()
    pa, pb = np.exp(la), np.exp(lb)
    za, zb = pa.sum(), pb.sum()
    # FP64 and log-softmax avoid underflow in the tails. Tiny negative
    # results can be caused by FP64 summation at effectively zero KL.
    kl = float(np.sum(pa/za * (la-lb)) + np.log(zb/za))
    if not math.isfinite(kl) or kl < -1e-10:
        raise ValueError("Invalid divergence")
    return dict(max_abs=float(np.max(np.abs(diff))), rms=float(np.sqrt(np.mean(diff*diff))),
                kl=max(0., kl), tv=float(np.abs(pa/za - pb/zb).sum()*.5),
                changed=bool(np.argmax(a) != np.argmax(b)))


def run(name, prefix, mask):
    import numpy as np

    model = local.resolve_model(name)
    original, errors = [], []

    def collect(token, best, buf):
        original.append((token, best, buf))

    def compare(token, best, buf):
        old_token, old_top, old = original[len(errors)]
        if token != old_token:
            raise ValueError("Different input IDs.")
        measures = compare_scores(np.frombuffer(old, dtype="<f4"), np.frombuffer(buf, dtype="<f4"))
        if (best != old_top) != measures["changed"]:
            raise ValueError("Inconsistent highest scores.")
        errors.append(measures)

    runs = []
    for mode, callback in ((0, collect), (mask, compare)):
        with patch.dict(os.environ, LLMCPU_BLOCK_SUM=str(mode), LLMCPU_STABLE="15"):
            record, _ = check_desktop.compute(model, "tuned", 1, prefix, on_row=callback)
        runs.append(record)
    data = dict(name=name, prefix=prefix, mask=mask, reference=runs[0], fast=runs[1], errors=errors)
    stats = validate(data)
    print(f"{name} prefix {prefix} mode {mask}, {stats['changed']} of 64 changed choices, "
          f"mean KL {stats['kl']:.3g}, mean total variation {stats['tv']:.3g}, "
          f"max absolute change {stats['max_abs']:.4g}, {stats['kernels']}", flush=True)
    return data


def validate(data):
    a, b = data["reference"], data["fast"]
    if (a["positions"] != 64 or a["prefix"] != data["prefix"] or
            any(a[k] != b[k] for k in ("width", "positions", "prefix", "input_sha256", "prefix_sha256", "threads"))):
        raise ValueError("Unequal token histories or settings.")
    errors = data["errors"]
    if len(errors) != 64 or any(
            not 0 <= r["tv"] <= 1.000000001 or any(not math.isfinite(r[k]) or r[k] < 0 for k in
                                                    ("kl", "max_abs", "rms")) for r in errors):
        raise ValueError("Invalid position count or error value.")
    kernels = [line for line in b["evidence"] if line.endswith("block sums")]
    if any(line.endswith("block sums") for line in a["evidence"]):
        raise ValueError("Regrouping leaked into the reference.")
    changed = sum(x["changed"] for x in errors)
    if bool(changed) != (a["top_sha256"] != b["top_sha256"]):
        raise ValueError("Inconsistent top-ID checks.")
    if not kernels and a["logits_sha256"] != b["logits_sha256"]:
        raise ValueError("Untouched graph produced different scores.")
    return dict(kernels=kernels, changed=changed, max_abs=max(r["max_abs"] for r in errors),
                kl=fmean(r["kl"] for r in errors), tv=fmean(r["tv"] for r in errors),
                max_tv=max(r["tv"] for r in errors))


def report(folder):
    lines = ["# Prompt reduction order", "",
             "Each run consumes the same prompt tokens. It then feeds the same 64 continuation tokens "
             "one by one to both CPU configurations. Both compute the whole vocabulary and use the same "
             "quantized model. The experimental path finishes the integer sum within each block of 32 "
             "before applying its scales. This changes FP32 rounding, which can change routing and choices.",
             "", "KL is the mean relative entropy in nats from the original softmax to the regrouped one. "
             "Total variation is half the sum of absolute probability differences. Each position uses "
             "the same history even after different predictions. These figures describe one fixed text "
             "at several lengths. The paired answer tests measure a separate consequence of rounding.", "",
             "| Model | Prefix | Active kernels | Top IDs changed | Mean KL | Mean total variation | Max total variation | Max score shift |",
             "|---|---:|---|---:|---:|---:|---:|---:|"]
    for path in sorted(folder.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        stats = validate(data)
        kinds = ", ".join(x[7:-11].strip() for x in stats["kernels"]) or "fallback"
        lines.append(f"| {data['name']} | {data['prefix']} | {kinds} | {stats['changed']}/64 | "
                     f"{stats['kl']:.3g} | {stats['tv']:.3%} | {stats['max_tv']:.3%} | {stats['max_abs']:.4g} |")
    if not any(folder.glob("*.json")):
        raise ValueError("No prompt comparisons.")
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", nargs="+", choices=["qwen4", "inkling2"])
    p.add_argument("--prefixes", type=int, nargs="+", default=[32, 128, 256, 509, 960])
    p.add_argument("--mask", type=int, choices=range(1, 8), default=7)
    p.add_argument("--out", type=Path, default=local.ROOT / "local-runs" / time.strftime("prompt-%Y%m%d-%H%M%S"))
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    if args.report:
        args.report.write_text(report(args.out), encoding="utf-8")
    else:
        if not all(1 <= n <= 960 for n in args.prefixes):
            p.error("Use prompt lengths of 1 to 960.")
        args.out.mkdir(parents=True, exist_ok=True)
        for model in args.models:
            for prefix in args.prefixes:
                path = args.out / f"{model}-{prefix:03}-{args.mask}.json"
                if path.exists():
                    raise FileExistsError(path)
                path.write_text(json.dumps(run(model, prefix, args.mask), indent=2)+"\n", encoding="utf-8")
