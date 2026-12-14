"""Measure the cost of reusing one reference document in independent processes."""
import argparse
import json
from pathlib import Path
import statistics
import tempfile
import time

from bench_answers import normalized
from local import ROOT, chat, cpu_options, prepare_document, resolve_model, running, user_turn


def workload(rows, trial):
    doc = "\n".join(f"Badge {i} is assigned to bin {(17*i+31) % 97} and has serial {13*i+7}."
                    for i in range(100, 100+rows))
    badge = 100 + (27+trial*13) % rows
    return doc, f"What is the serial on badge {badge}? Reply only with the number.", str(13*badge+7)


def benchmark(name, backend, args):
    model = resolve_model(name)
    threads, mask = (8, None) if backend == "cuda" else cpu_options(model, None, None)
    records = []
    # The snapshots contain only this synthetic reference. The temporary
    # folder is removed even after a failed request.
    with tempfile.TemporaryDirectory(dir=args.out, prefix="doc-") as folder:
        def launch():
            # Use the same binary, flags and slot configuration for both paths.
            flags = ["-lv", "4"]
            if backend != "cpu":
                flags.append("--no-warmup")
            return running(model, backend, threads, args.ctx, mask=mask, extra=flags, prefix_dir=folder)
        with launch() as c:
            doc, _, _ = workload(args.rows, 0)
            prepared = prepare_document(c, model, doc, display=False)
            prepared["start_to_finish_s"] = time.perf_counter() - c.started
        if prepared["restored"]:
            raise RuntimeError("Expected a new document checkpoint")
        print(f"{name} {backend} prepared {prepared['tokens']} tokens in "
              f"{prepared['start_to_finish_s']:.3f}s including launch", flush=True)
        for trial in range(args.trials):
            doc, question, expected = workload(args.rows, trial)
            for reuse in ([False, True] if trial % 2 == 0 else [True, False]):
                with launch() as c:
                    checkpoint = prepare_document(c, model, doc, display=False) if reuse else None
                    if reuse and not checkpoint["restored"]:
                        raise RuntimeError("Document checkpoint was not reused")
                    result = chat(c, user_turn([], question, doc), args.steps, display=False, cache=reuse)
                    end = time.perf_counter()-c.started
                times = result["timings"]
                cached = times.get("cache_n", 0)
                if (not reuse and cached) or (reuse and not 0 < cached <= prepared["tokens"]):
                    raise RuntimeError(f"Unexpected prefix reuse count: {cached}")
                passed = result["finish"] == "stop" and normalized(result["text"]) == normalized(expected)
                row = dict(trial=trial+1, question=question, expected=expected, passed=passed, reuse=reuse,
                           checkpoint=checkpoint, ready_s=c.setup, start_to_finish_s=end,
                           start_to_visible_s=end-result["wall_s"]+result["visible_s"],
                           start_to_first_s=end-result["wall_s"]+result["ttft_s"],
                           inputs=cached+times["prompt_n"], result=result, evidence=c.evidence)
                records.append(row)
                print(f"{name} {backend} {'restore' if reuse else 'direct'} {cached}/{row['inputs']} reused, "
                      f"visible {row['start_to_visible_s']:.3f}s finished {end:.3f}s "
                      f"{'pass' if passed else 'FAIL'}", flush=True)
            if records[-1]["inputs"] != records[-2]["inputs"]:
                raise RuntimeError("Prompt lengths differ between fresh and restored runs")
        totals = [statistics.median(r["start_to_finish_s"] for r in records if r["reuse"] == reuse)
                  for reuse in (False, True)]
        print(f"{name} {backend} median launch through answer {totals[0]:.3f}s to {totals[1]:.3f}s", flush=True)
    return dict(model=model.name, engine=backend, ctx=args.ctx, rows=args.rows, threads=threads, mask=mask,
                batch=c.batch, weights=c.weights, steps=args.steps, preparation=prepared, trials=records)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", nargs="+", choices=["qwen4", "inkling2", "qwen38"])
    p.add_argument("--engines", nargs="+", choices=["cpu", "cuda", "stock"], default=["cpu", "cuda"])
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--ctx", type=int, default=4096)
    p.add_argument("--steps", type=int, default=512)
    p.add_argument("--rows", type=int, default=64)
    p.add_argument("--out", type=Path, default=ROOT / "local-runs" / time.strftime("docs-%Y%m%d-%H%M%S"))
    args = p.parse_args()
    if args.rows < 1 or args.trials < 1 or not 0 < args.steps < args.ctx:
        p.error("Use positive rows, trials, and a token limit below the context size.")
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.models:
        for engine in args.engines:
            path = args.out / f"{name}-{engine}.json"
            if path.exists():
                raise FileExistsError(path)
            record = benchmark(name, engine, args)
            path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
