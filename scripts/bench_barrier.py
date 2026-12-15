"""Compare default, spinning and sleeping Linux CPU workers on one affinity set.

Use taskset to constrain the whole test. With more workers than available
CPUs, the original spinning control can take seconds per token.
"""
import argparse
import json
import math
import os
from pathlib import Path
from statistics import median
import sys
from unittest.mock import patch

import bench_desktop as bench
import local
import weight_cache


def settings(mode):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LLMCPU_", "GGML_", "LLAMA_ARG_"))}
    if mode == "spin":
        env["LLMCPU_SYNC"] = "0"
    elif mode == "park":
        env.update(LLMCPU_SYNC="4", LLMCPU_SYNC_SPINS="0")
    elif mode != "auto":
        raise ValueError("Unknown worker mode")
    return env


def dispatch(lines, mode, threads, capacity, clipped=False):
    markers = {s for s in lines if s.startswith("llmcpu thread sync ")}
    automatic = mode == "auto" and threads > capacity
    expected = set()
    if automatic or mode == "park":
        expected = {"llmcpu thread sync mode 4", "llmcpu thread sync spins 0"}
    if automatic:
        expected.add(f"llmcpu thread sync automatic {threads} workers {capacity} CPUs")
    if mode == "auto" and clipped:
        expected.add(f"llmcpu thread sync bound {threads} workers {capacity} CPUs")
    if markers != expected:
        raise ValueError(f"Wrong worker dispatch for {mode}, got {sorted(markers)}")
    return sorted(markers)


def cpu_ticks(pid):
    # Fields 14 and 15 count user and kernel CPU time across all threads.
    fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    return sum(map(int, fields[11:13]))


def requested_mask(cpus, inherit, clipped):
    if inherit:
        return None
    if max(cpus) >= 512:
        raise ValueError("Use --inherit when the CPU set exceeds the ggml mask")
    bits = sum(1 << c for c in cpus)
    if clipped:
        # A taskset alone is not an upper bound. Never add a real CPU
        # outside the benchmark set, which could widen the worker mask.
        possible = Path("/sys/devices/system/cpu/possible").read_text().strip()
        extra = max(map(int, possible.replace("-", ",").split(","))) + 1
        if not max(cpus) < extra < 512:
            raise ValueError("No safe extra CPU beyond the kernel's possible set")
        bits |= 1 << extra
    return hex(bits)


def check_affinity(pid, cpus, threads):
    same = 0
    for task in (Path("/proc") / str(pid) / "task").iterdir():
        try:
            mask = os.sched_getaffinity(int(task.name))
        except ProcessLookupError:
            continue
        if sorted(mask) != cpus:
            raise ValueError("A server thread used a different CPU set")
        same += 1
    if same < threads or sorted(os.sched_getaffinity(pid)) != cpus:
        raise ValueError("Could not confirm server affinity")


def launch(args, cpus, mode, mask):
    with patch.dict(os.environ, settings(mode), clear=True), local.running(
            args.model, "cpu", args.threads, 2048, bench=True, record_ids=True, weights=args.weights,
            mask=mask, batch_threads=args.threads, batch_mask=mask) as c:
        if (not c.checkpoints_disabled or c.batch["threads"] != args.threads or c.weights != args.weights
                or c.batch["mask"] != mask or c.batch["strict"]):
            raise ValueError("Wrong CPU settings, layout or cache reuse")
        # Use IDs so a tokenizer that prepends BOS on text requests cannot
        # silently add a position to the selected suffix.
        text = (bench.ENDING + "\n") * (1 + args.inputs // 8)
        ids = c.json("/tokenize", dict(content=text, add_special=False))["tokens"][-args.inputs:]
        if len(ids) != args.inputs:
            raise ValueError("Insufficient source tokens")
        warm = local.measure(c, ids, 3, expected=len(ids))
        start = cpu_ticks(c.pid)
        row = local.measure(c, ids, args.steps, expected=len(ids))
        ticks = cpu_ticks(c.pid) - start
        check_affinity(c.pid, cpus, args.threads)
    markers = dispatch(c.evidence, mode, args.threads, len(cpus), args.clipped)
    warm["case"], row["case"] = "warm", "measured"
    bench.delivered(dict(trials=[warm, row]), c.evidence, 0)
    if (any(item["output_sha256"] != bench.digest(item["tokens"]) for item in (warm, row))
            or warm["tokens"] != row["tokens"][:3] or ticks < 0
            or not 0 < row["ttft_s"] <= row["wall_s"] < math.inf):
        raise ValueError("Inconsistent timing, delivery or token prefix")
    return dict(evidence=markers, input_sha256=bench.digest(ids), output_sha256=row["output_sha256"],
                ttft_s=row["ttft_s"], wall_s=row["wall_s"], cpu_ticks=ticks)


def run(args):
    cpus = sorted(os.sched_getaffinity(0))
    mask = requested_mask(cpus, args.inherit, args.clipped)
    files = [local.runtime("cpu", None, {}), *weight_cache.shards(args.model)]
    before = [weight_cache.identity(p) for p in files]
    hashes = [weight_cache.sha256(p) for p in files]
    rounds, order = [], ["auto", "spin", "park"]
    expected = None
    for i in range(args.rounds):
        group = {}
        for mode in order:
            row = group[mode] = launch(args, cpus, mode, mask)
            ids = (row["input_sha256"], row["output_sha256"])
            if expected is None:
                expected = ids
            if ids != expected or sorted(os.sched_getaffinity(0)) != cpus:
                raise ValueError("Token stream or CPU set changed")
            print(i+1, mode, round(row["wall_s"], 4), "s", flush=True)
        rounds.append(group)
        order = order[1:] + order[:1]
    if files != [local.runtime("cpu", None, {}), *weight_cache.shards(args.model)] or before != [
            weight_cache.identity(p) for p in files]:
        raise ValueError("Model or server changed during comparison")
    hz = os.sysconf("SC_CLK_TCK")
    summary = {}
    for mode in order:
        ratios = [r["spin"]["wall_s"] / r[mode]["wall_s"] for r in rounds]
        summary[mode] = dict(wall_s=median(r[mode]["wall_s"] for r in rounds),
                             cpu_s=median(r[mode]["cpu_ticks"] / hz for r in rounds),
                             paired_vs_spin=median(ratios), wins=sum(g > 1 for g in ratios))
    return dict(server_sha256=hashes[0], shards_sha256=hashes[1:], weights=args.weights, cpus=cpus,
                inherit=args.inherit, mask=mask, threads=args.threads, inputs=args.inputs, steps=args.steps,
                ticks_per_second=hz, summary=summary, rounds=rounds)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=local.resolve_model)
    p.add_argument("--threads", type=int, required=True)
    affinity = p.add_mutually_exclusive_group()
    affinity.add_argument("--inherit", action="store_true", help="Use taskset alone, without also setting ggml masks")
    affinity.add_argument("--clipped", action="store_true", help="Add a nonexistent CPU to the requested mask")
    p.add_argument("--weights", choices=("mapped", "repack"), default="repack")
    p.add_argument("--inputs", type=int, default=8)
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if sys.platform != "linux" or not 2 <= args.threads <= 256 or args.rounds < 1:
        p.error("Use Linux, 2 to 256 workers and positive rounds")
    if min(args.inputs, args.steps) < 3 or args.inputs + args.steps > 2048 or args.out.exists():
        p.error("Use at least three tokens per phase, a total of at most 2048 and a fresh output path")
    result = run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
