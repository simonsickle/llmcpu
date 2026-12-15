"""Compare fresh CPU server starts with and without the rollback probe.

Use a fixed uncached completion. Hashing the model before launching warms
the file cache. Timings include process creation and exclude shutdown.
"""
import argparse
import json
import os
from pathlib import Path
from statistics import median
import time
from unittest.mock import patch

from bench_desktop import digest
import local
import weight_cache


PROMPT = "The"
PHASES = ("ready_s", "first_s", "finished_s")


def launch(args, probe):
    env = {k: v for k, v in os.environ.items() if not k.startswith("LLMCPU_")}
    env["LLMCPU_STARTUP_PROBE"] = "1" if probe else "0"
    with patch.dict(os.environ, env, clear=True), local.running(
            args.model, "cpu", args.threads, args.ctx, mask=args.mask, batch_threads=args.threads,
            batch_mask=args.mask, bench=True, one_shot=True, weights=args.weights) as c:
        ids = c.json("/tokenize", dict(content=PROMPT, add_special=True))["tokens"]
        r = local.measure(c, PROMPT, args.steps, expected=len(ids))
        end = time.perf_counter()-c.started
        first = end-r["wall_s"]+r["ttft_s"]
    skipped = [s for s in c.evidence if s.startswith("llmcpu ") and s.endswith(" rollback, no probe")]
    if len(skipped) != int(not probe) or not c.checkpoints_disabled or c.weights != args.weights:
        raise ValueError("Expected the selected weight layout and rollback behavior on an uncached request")
    if not 0 < c.setup <= first <= end:
        raise ValueError("Invalid launch timings")
    return dict(ready_s=c.setup, first_s=first, finished_s=end, input_sha256=digest(ids),
                output_sha256=digest(r["tokens"]), skip_trace=skipped)


def run(args):
    server = local.runtime("cpu", None, {})
    sources = weight_cache.sources(args.model)
    identity = weight_cache.identity(server)
    hashes = [weight_cache.sha256(p) for p in weight_cache.shards(args.model)]
    trials = []
    for i in range(args.rounds):
        order = ("probe", "skip") if i%2 == 0 else ("skip", "probe")
        pair = {mode: launch(args, mode == "probe") for mode in order}
        trials.append(pair)
        if any(row[k] != trials[0]["probe"][k] for row in pair.values()
               for k in ("input_sha256", "output_sha256")):
            raise ValueError("Token IDs changed during the rollback comparison")
        print(i+1, *[f'{mode} {r["finished_s"]:.3f}s' for mode, r in pair.items()], flush=True)
    if weight_cache.sources(args.model) != sources or weight_cache.identity(server) != identity:
        raise ValueError("The GGUF or server changed during the test")
    return dict(model_sha256=hashes, server_sha256=weight_cache.sha256(server), weights=args.weights,
                threads=args.threads, mask=args.mask, ctx=args.ctx, prompt=PROMPT, steps=args.steps,
                median_s={m: {k: median(t[m][k] for t in trials) for k in PHASES} for m in ("probe", "skip")},
                median_paired_speedup={k: median(t["probe"][k]/t["skip"][k] for t in trials) for k in PHASES},
                trials=trials)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=local.resolve_model)
    p.add_argument("--weights", choices=["mapped", "repack", "packed", "stream"], default="repack")
    p.add_argument("--threads", type=int)
    p.add_argument("--mask")
    p.add_argument("--ctx", type=int, default=1024)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--rounds", type=int, default=8)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.threads, args.mask = local.cpu_options(args.model, args.threads, args.mask)
    if args.rounds < 1 or not 1 <= args.threads <= 256 or not 1 <= args.steps < args.ctx-4 or args.out.exists():
        p.error("Choose a new output path and positive rounds and steps that fit the context")
    data = run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(data["median_paired_speedup"], indent=2))


if __name__ == "__main__":
    main()
