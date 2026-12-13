"""Compare next-token distributions on identical prefixes, including every logit."""
from pathlib import Path
import argparse
import hashlib
import json
import math
import subprocess
import tempfile

import numpy as np


def measure(model, threads, target, grouped):
    vocab = 32000 if model == "tiny" else 151936
    inputs = "tests/tiny/validation.ids" if model == "tiny" else "tests/qwen/validation.ids"
    target.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        dumps = {}
        summary = {}
        outputs = {}
        for name, exe, options in [
            ("raw", "qwen", ["--raw"] + ([] if grouped else ["--serial"])),
            ("packed", "qwen", []),
            ("llama", "llama-reference", [] if grouped else ["--serial"]),
        ]:
            dump = Path(tmp, name)
            cmd = [f"build/{exe}", f"models/{model}/bf16.gguf", "--threads", str(threads),
                   "--input", inputs, "--score", "--dump", str(dump), *options]
            if grouped:
                cmd.extend(["--batch-math", "--group", "48"])
            run = subprocess.run(cmd, capture_output=True, text=True)
            if run.returncode:
                raise RuntimeError(run.stderr)
            rows = [json.loads(line) for line in run.stdout.splitlines()]
            outputs[name] = rows
            n = sum(r["positions"] for r in rows)
            loss = sum(r["nll"] for r in rows) / n
            with dump.open("rb") as f:
                digest = hashlib.file_digest(f, "sha256").hexdigest()
            assert dump.stat().st_size == n*vocab*4
            summary[name] = {"n": n, "mean_nll": loss, "perplexity": math.exp(loss),
                             "correct": sum(r["correct"] for r in rows), "logit_sha256": digest}
            dumps[name] = np.memmap(dump, dtype="<f4", mode="r", shape=(n, vocab))
            print(model, name, summary[name], flush=True)
        assert all(x["n"] == n for x in summary.values())
        kl = tv = max_diff = matches = 0
        for a, b in zip(dumps["llama"], dumps["packed"]):
            if not np.isfinite(a).all() or not np.isfinite(b).all():
                raise ValueError("Nonfinite logits")
            matches += int(a.argmax() == b.argmax())
            max_diff = max(max_diff, float(np.abs(a-b).max()))
            a, b = (x.astype(np.float64) - x.max() for x in (a,b))
            a -= np.log(np.exp(a).sum())
            b -= np.log(np.exp(b).sum())
            kl += np.sum(np.exp(a)*(a-b))
            tv += 0.5 * np.abs(np.exp(a)-np.exp(b)).sum()
        summary["packed_vs_llama"] = {"top1_matches": matches, "mean_kl_reference_to_packed": kl/n,
                                       "mean_tv": tv/n, "max_logit_error": max_diff}
        print(summary["packed_vs_llama"], flush=True)
        target.write_text(json.dumps({"summary": summary, "samples": outputs}, indent=2)+"\n")
        if summary["raw"] != summary["packed"]:
            raise AssertionError("Packing or batching changed a logit")
        if summary["llama"] != summary["packed"]:
            raise AssertionError("Logits differ from llama.cpp")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", nargs="*", default=["q05", "q15"])
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--grouped", action="store_true", help="Check native multi-token GEMM reductions")
    args = p.parse_args()
    for model in args.models:
        suffix = "grouped" if args.grouped else "quality"
        measure(model, args.threads, Path(f"results/bf16/{model}-{suffix}.json"), args.grouped)
