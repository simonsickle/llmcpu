"""Check expert working-set sizes against fixed, uncached real model requests."""
import argparse
import json
from pathlib import Path
import statistics
import time

from bench_desktop import workload, digest, summary
from local import ROOT, cpu_options, measure, resolve_model, running


def probe(name, strip, args, expected, *, pool=None, reverse=False):
    model = resolve_model(name)
    threads, mask = cpu_options(model, args.threads, None)
    with running(model, "cpu", threads, args.ctx, mask=mask, bench=True, expert_rows=args.expert_rows,
                 matrix_rows=args.matrix_rows, expert_strip=strip,
                 batch_min=None if not pool else 65536 if pool == "decode" else 2) as c:
        if pool and c.batch["threads"] <= threads:
            raise ValueError("The worker comparison requires the tuned hybrid desktop preset.")
        inputs = [(size, *workload(c, size)) for size in args.inputs]
        if reverse:
            inputs.reverse()
        # Touch all of the experts reached by the long prompt before timing.
        size, text, ids = max(inputs, key=lambda x: x[0])
        measure(c, text, 3, expected=size)
        cells = []
        for size, text, ids in inputs:
            trials = []
            for _ in range(args.trials):
                r = measure(c, text, args.outputs, expected=size)
                r["output_sha256"] = digest(r.pop("tokens"))
                del r["text"]
                signature = (digest(ids), r["output_sha256"])
                if expected.setdefault(size, signature) != signature:
                    raise ValueError(f"Output tokens differ at {name} {strip} {size}")
                trials.append(r)
            med = summary(trials)
            cells.append(dict(input_tokens=size, input_sha256=digest(ids), output_tokens=args.outputs,
                              median=med, trials=trials))
            label = f"{pool} pool" if pool else f"strip {strip} rows"
            print(f"{name} {label}, {size} in, {args.outputs} out, "
                  f"first {med['ttft_s']:.4f}s end {med['wall_s']:.4f}s", flush=True)
    if "llmcpu Q4_K_expert_pair AVX-VNNI" not in c.evidence:
        raise RuntimeError("The requested paired expert path was not active")
    return dict(model=model.name, threads=threads, mask=mask, ctx=args.ctx, batch=c.batch,
                checkpoints_disabled=c.checkpoints_disabled,
                weights=c.weights, expert_strip=c.batch["expert_strip"], pool=pool, cells=cells, evidence=c.evidence)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", nargs="+", choices=["qwen4", "inkling2"])
    p.add_argument("--inputs", type=int, nargs="+", default=[256, 1024])
    p.add_argument("--outputs", type=int, default=8)
    p.add_argument("--strips", type=int, nargs="+", default=[0, 8, 16, 32, 0])
    p.add_argument("--pools", action="store_true", help="Compare the decode and batch pools instead of strip sizes")
    p.add_argument("--threads", type=int)
    p.add_argument("--expert-rows", type=int)
    p.add_argument("--matrix-rows", type=int)
    p.add_argument("--ctx", type=int, default=4096)
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--out", type=Path, default=ROOT / "local-runs" / time.strftime("strips-%Y%m%d-%H%M%S.jsonl"))
    args = p.parse_args()
    if (args.trials < 1 or args.outputs < 2 or min(args.inputs) < 1 or
            max(args.inputs)+max(args.outputs, 3) > args.ctx):
        p.error("Check the trial count, prompt and output lengths and available context.")
    if any(n < 0 or n > 256 or n % 8 for n in args.strips):
        p.error("Expert strip sizes must be multiples of eight between 0 and 256.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as file:
        for name in args.models:
            seen = {}
            times = {}
            settings = ["decode", "batch", "batch", "decode"] if args.pools else args.strips
            for iteration, setting in enumerate(settings):
                data = probe(name, None if args.pools else setting, args, seen,
                             pool=setting if args.pools else None, reverse=args.pools and iteration >= 2)
                print(json.dumps(data), file=file, flush=True)
                for cell in data["cells"]:
                    key = (setting, cell["input_tokens"])
                    times.setdefault(key, []).extend(t["wall_s"] for t in cell["trials"])
            for (setting, size), samples in times.items():
                label = f"{setting} pool" if args.pools else f"strip {setting} rows"
                print(f"{name} {label}, {size} in, {len(samples)} trials, "
                      f"median end {statistics.median(samples):.4f}s", flush=True)


if __name__ == "__main__":
    main()
