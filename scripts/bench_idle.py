"""Time warm Linux CPU requests, alone and alternating between two resident servers.

Use taskset to give the client and both servers the same CPUs. All three
arms run one binary, one model and identical fixed-length greedy turns.
"""
import argparse
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
from statistics import median
import sys
import time
from unittest.mock import patch

import bench_barrier as workers
import bench_desktop as bench
import local
import weight_cache


MODES = ("default", "idle", "off")
MARKER = "llmcpu idle handoff"


def policy(mode):
    if mode not in MODES:
        raise ValueError("Unknown poll policy")
    env = workers.settings("auto")
    env.update(LLMCPU_IDLE_PARK="1" if mode == "idle" else "0", LLMCPU_TRACE_IDLE="1")
    extra = ("--poll", "0", "--poll-batch", "0") if mode == "off" else ()
    return env, extra


def check_log(client, rows, mode, steps):
    # Match every stream with its own server delivery log, including warmups.
    bench.delivered(dict(trials=rows), client.evidence, 0)
    if any(r["output_sha256"] != bench.digest(r["tokens"]) for r in rows):
        raise ValueError("Stream and server IDs differ")
    count, edges = 0, set()
    for line in client.evidence:
        if line.startswith("llmcpu delivered "):
            count += 1
        elif line.startswith("llmcpu idle "):
            if line != MARKER or mode != "idle" or count % steps:
                raise ValueError("Unexpected idle transition")
            if count:
                edges.add(count // steps)
    # The next turn on the other server leaves time to reach all-idle.
    # Closing the final process can race its last transition.
    required = {i+1 for i, r in enumerate(rows[:-1]) if r["case"] == "alternating"}
    if mode == "idle" and (not required or not required.issubset(edges)):
        raise ValueError("Missing between-request handoff. Check server build and CPU backend.")
    return len(edges)


def launch(args, cpus, mask, mode, binary):
    env, extra = policy(mode)
    logs = [[], []]
    clients, solo, alternating = [], [], []
    with patch.dict(os.environ, env, clear=True), patch.object(local, "runtime", return_value=binary), ExitStack() as stack:
        def start():
            c = stack.enter_context(local.running(
                args.model, "cpu", args.threads, 2048, extra=extra, bench=True, record_ids=True,
                weights=args.weights, mask=mask, batch_threads=args.batch_threads, batch_mask=mask))
            if (not c.checkpoints_disabled or c.weights != args.weights or c.batch["mask"] != mask
                    or c.batch["threads"] != args.batch_threads or c.batch["strict"]):
                raise ValueError("Wrong scheduling, weights or caching settings")
            clients.append(c)
            return c

        def turn(i, case):
            other = clients[1-i] if case == "alternating" else None
            before = workers.cpu_ticks(other.pid) if other else 0
            r = local.measure(clients[i], ids, args.steps, expected=len(ids))
            ticks = workers.cpu_ticks(other.pid) - before if other else 0
            if ticks < 0 or not 0 < r["ttft_s"] <= r["wall_s"] < math.inf:
                raise ValueError("Invalid CPU usage or latency")
            r["case"] = case
            logs[i].append(r)
            return dict(server=i, wall_s=r["wall_s"], ttft_s=r["ttft_s"], max_gap_ms=r["itl_max_ms"],
                        inactive_ticks=ticks)

        first = start()
        text = (bench.ENDING + "\n") * (1 + args.inputs // 8)
        ids = first.json("/tokenize", dict(content=text, add_special=False))["tokens"][-args.inputs:]
        if len(ids) != args.inputs:
            raise ValueError("Insufficient source tokens")
        turn(0, "warm")
        before = workers.cpu_ticks(first.pid)
        start_idle = time.monotonic()
        time.sleep(.25)
        idle_s = time.monotonic() - start_idle
        idle_ticks = workers.cpu_ticks(first.pid) - before
        if idle_ticks < 0:
            raise ValueError("Invalid idle CPU accounting")
        for _ in range(args.turns):
            solo.append(turn(0, "solo"))

        start()
        turn(1, "warm")
        turn(0, "prime")
        for i in range(args.turns):
            alternating.append(turn(1 - i % 2, "alternating"))
        for c in clients:
            workers.check_affinity(c.pid, cpus, max(args.threads, args.batch_threads))

    edges = [check_log(c, log, mode, args.steps) for c, log in zip(clients, logs)]
    for c in clients:
        workers.dispatch(c.evidence, "auto", args.threads, len(cpus))
    outputs = {row["output_sha256"] for log in logs for row in log}
    if len(outputs) != 1:
        raise ValueError("Output IDs changed between servers or turns")
    return dict(input_sha256=bench.digest(ids), output_sha256=outputs.pop(), handoffs=edges,
                idle_s=idle_s, idle_ticks=idle_ticks, solo=solo, alternating=alternating)


def summarize(rounds, hz, steps):
    summary = {}
    for mode in MODES:
        row = summary[mode] = dict(idle_cpu_ms=median(r[mode]["idle_ticks"] for r in rounds)*1000/hz)
        for case in ("solo", "alternating"):
            def elapsed(group, key):
                return sum(t["wall_s"] for t in group[key][case])
            runs = [t for r in rounds for t in r[mode][case]]
            ratios = [elapsed(r, "default") / elapsed(r, mode) for r in rounds]
            times = sorted(t["wall_s"] for t in runs)
            row[case] = dict(n=len(times), median_ms=1000*median(times),
                p95_ms=1000*times[math.ceil(.95*len(times))-1],
                median_first_ms=1000*median(t["ttft_s"] for t in runs),
                stream_tokens_s=steps*len(times)/sum(times),
                paired_vs_default=median(ratios), wins=sum(r > 1 for r in ratios))
            if case == "alternating":
                row[case]["mean_inactive_cpu_ms"] = 1000*sum(t["inactive_ticks"] for t in runs)/hz/len(runs)
    return summary


def run(args):
    cpus = sorted(os.sched_getaffinity(0))
    mask = workers.requested_mask(cpus, False, False)
    if not 2 <= min(args.threads, args.batch_threads) <= max(args.threads, args.batch_threads) <= min(256, len(cpus)):
        raise ValueError("Use at least two workers per pool and no more than the available CPUs")
    binary = args.binary.resolve(strict=True) if args.binary else local.runtime("cpu", None, {})
    files = [binary, *weight_cache.shards(args.model)]
    before = [weight_cache.identity(p) for p in files]
    hashes = [weight_cache.sha256(p) for p in files]
    rounds, order = [], MODES
    ids = set()
    for i in range(args.rounds):
        group = {}
        for mode in order:
            row = group[mode] = launch(args, cpus, mask, mode, binary)
            ids.add((row["input_sha256"], row["output_sha256"]))
            if len(ids) != 1 or sorted(os.sched_getaffinity(0)) != cpus:
                raise ValueError("IDs or CPU set changed")
            print(i+1, mode, "idle ticks", row["idle_ticks"], "alternating ms",
                  round(1000*median(t["wall_s"] for t in row["alternating"]), 2), flush=True)
        rounds.append(group)
        order = order[1:] + order[:1]
    if (files != [binary, *weight_cache.shards(args.model)]
            or before != [weight_cache.identity(p) for p in files]):
        raise ValueError("Model or executable changed")
    hz = os.sysconf("SC_CLK_TCK")
    return dict(server_sha256=hashes[0], shards_sha256=hashes[1:], cpus=cpus, mask=mask, weights=args.weights,
                threads=args.threads, batch_threads=args.batch_threads, inputs=args.inputs, steps=args.steps,
                turns=args.turns, ticks_per_s=hz, summary=summarize(rounds, hz, args.steps), rounds=rounds)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=local.resolve_model)
    p.add_argument("--binary", type=Path, help="Custom llmcpu build of llama-server")
    p.add_argument("--threads", type=int, required=True)
    p.add_argument("--batch-threads", type=int)
    p.add_argument("--inputs", type=int, default=8)
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--weights", choices=("repack", "mapped"), default="repack")
    p.add_argument("--turns", type=int, default=6)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.batch_threads is None:
        args.batch_threads = args.threads
    if sys.platform != "linux" or args.rounds < 1 or args.turns < 4 or args.turns % 2:
        p.error("Use Linux, positive rounds and an even number of turns of at least four")
    if min(args.inputs, args.steps) < 2 or args.inputs + args.steps > 2048 or args.out.exists():
        p.error("Use at least two tokens per phase, up to 2048 total and a fresh output path")
    result = run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
