"""Find CPU worker settings on this machine using the bundled offline server.

Print flags for local.py. Nothing is installed. Run on an idle computer and
repeat after changing the model, weight layout, CPU availability or binary.
"""
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
from statistics import median
import sys
from unittest.mock import patch

import bench_desktop as bench
import cpu_cache
import local
import weight_cache


LENGTHS = (32, 248, 509)
CTX = 1024


def available():
    if sys.platform == "linux":
        try:
            return sorted(os.sched_getaffinity(0))
        except (AttributeError, OSError):
            return []
    if sys.platform == "win32":
        bits = cpu_cache.windows_affinity() or 0
        return [i for i in range(64) if bits & (1 << i)]
    return []


def representatives(allowed):
    """Take one allowed sibling per visible core, spreading early choices over L2 caches."""
    records = cpu_cache.topology()

    def group(cpu, level):
        masks = {bits for depth, _, _, _, bits in records if depth == level and bits & (1 << cpu)}
        if len(masks) != 1:
            raise ValueError("Unknown cache sharing")
        return masks.pop()

    first, domains, order = set(), Counter(), []
    for cpu in allowed:
        if sys.platform == "linux":
            siblings = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings")
            core = int(siblings.read_text(encoding="ascii").replace(",", ""), 16)
            if core <= 0 or not core & (1 << cpu):
                raise ValueError("Unknown core sharing")
        else:
            core = group(cpu, 1)  # L1 data sharing is a heuristic for the optional trial
        if core in first:
            continue
        if any(core & other for other in first):
            raise ValueError("Conflicting core masks")
        first.add(core)
        domain = group(cpu, 2)
        order.append((domains[domain], cpu))
        domains[domain] += 1
    return [cpu for _, cpu in sorted(order)]


def plans(model):
    threads, mask = local.cpu_options(model, None, None)
    choices = {"default": dict(threads=threads, mask=mask)}
    allowed = available()
    if local.tuned_host() or not allowed:
        return choices, allowed
    try:
        cores = representatives(allowed)
    except (OSError, ValueError):
        cores = []
    # Test a wider pool only when both the CPU set and topology are known.
    ceiling = min(24, len(cores)) if cores else threads
    if sys.platform == "linux":
        ceiling = cpu_cache.linux_worker_limit(ceiling)
    three_quarters = max(1, 3*ceiling//4)
    low = min(threads, three_quarters)

    # A ggml mask restricts a pool as a whole. Windows has no failure
    # trace for its SetThreadAffinityMask call, so vary counts alone.
    masks = bool(cores) and sys.platform == "linux" and max(cores[:ceiling]) < 512

    def pool(n):
        return dict(threads=n, mask=hex(sum(1 << cpu for cpu in cores[:n])) if masks else None)

    other = ceiling if ceiling != threads else low
    if other != threads:
        choices["one_pool"] = pool(other)
    # Keep the direct ceiling comparison. A launcher capped at eight
    # workers can also test twelve of sixteen visible cores, for example.
    if three_quarters not in (threads, other):
        choices["three_quarters"] = pool(three_quarters)
    # On Linux with visible SMT, compare the launcher's count against
    # the same count restricted to one allowed sibling per core. Leave
    # room for a separate prompt pool when there are fewer direct tests.
    if masks and len(cores) < len(allowed) and 1 < ceiling and threads <= ceiling:
        pinned = pool(threads)
        if pinned != choices["default"]:
            choices["pinned"] = pinned
    if low < ceiling and len(choices) < 4:
        choices["split"] = dict(**pool(low), batch_threads=ceiling, batch_mask=pool(ceiling)["mask"],
                                batch_min=128)
    return choices, allowed


def workload(count):
    # Keep a four-pool rotation to four rounds instead of lcm(4, 3) = 12.
    return (32, 64, 248, 509) if count == 4 else LENGTHS


def cycle(count):
    return math.lcm(count, len(workload(count)))


def rotation(items, i):
    # The four-way Williams order balances every position and every
    # consecutive pair once. Keep the original shorter cyclic rotations.
    offsets = (0, 1, -1, 2) if len(items) == 4 else range(len(items))
    return [items[(i+j) % len(items)] for j in offsets]


def check_masks(pid, options):
    if sys.platform != "linux" or not options["mask"]:
        return
    # The last request ends on the decode pool. Its coordinator is shared
    # with the paused batch pool, so count only secondary workers there.
    decode = int(options["mask"], 16)
    required = Counter({decode: options["threads"]})
    if options.get("batch_mask"):
        required[int(options["batch_mask"], 16)] += options["batch_threads"] - 1
    seen = Counter()
    for task in (Path("/proc") / str(pid) / "task").iterdir():
        try:
            ids = os.sched_getaffinity(int(task.name))
        except ProcessLookupError:
            continue
        seen[sum(1 << i for i in ids)] += 1
    # HTTP threads can share a worker mask. Check the actual coordinator too.
    if required - seen or sum(1 << i for i in os.sched_getaffinity(pid)) != decode:
        raise ValueError("Could not confirm the Linux worker masks")


def sample(args, options, lengths):
    data = {}
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LLMCPU_", "GGML_", "LLAMA_ARG_"))}
    collect = local.trace_evidence

    def checked_trace(raw):
        log = raw.lower()
        if any(s in log for s in (b"failed to set affinity", b"threadpool create failed", b"not enough set bits")):
            raise ValueError("Server rejected the requested pool")
        return collect(raw)

    with (patch.dict(os.environ, env, clear=True), patch.object(local, "trace_evidence", checked_trace),
          local.running(args.model, "cpu", ctx=CTX, bench=True, record_ids=True,
                        weights=args.weights, **options) as client):
        if not client.checkpoints_disabled:
            raise ValueError("Expected an uncached single-client run")
        expected = (options.get("batch_threads", options["threads"]),
                    options.get("batch_mask", options.get("mask")), options.get("batch_min", 2), False)
        if tuple(client.batch[k] for k in ("threads", "mask", "min_tokens", "strict")) != expected:
            raise ValueError("Launcher changed the requested prompt pool")
        if args.weights != "auto" and client.weights != args.weights:
            raise ValueError("Launcher changed the requested weights")
        # Direct token IDs make identical lengths possible across tokenizers.
        records = "".join(f"Query {i} read {17*i+9} rows from shard {i%11}.\n" for i in range(80))
        source = client.json("/tokenize", dict(content=records+bench.ENDING, add_special=False))["tokens"]
        if len(source) < max(lengths):
            raise ValueError("Insufficient input tokens")
        for case, n, steps in [("warm", 32, 4), *((str(k), k, args.steps) for k in lengths), ("reset", 32, 4)]:
            ids = source[-n:]
            result = local.measure(client, ids, steps, expected=n)
            times = result["timings"]
            if len(result["tokens"]) != steps or times["predicted_n"] != steps:
                raise ValueError("Unexpected token count")
            if (times.get("draft_n") or times.get("cache_n") or not 0 < result["ttft_s"] <= result["wall_s"] < math.inf
                    or not all(0 < times[k] < math.inf for k in ("prompt_ms", "predicted_ms"))):
                raise ValueError("Unexpected speculative, cached or untimed request")
            data[case] = dict(case=case, input_sha256=bench.digest(ids), stream=bench.digest(result["tokens"]),
                              timings={k: times[k] for k in ("predicted_n", "prompt_ms", "predicted_ms")},
                              wall_s=result["wall_s"], ttft_s=result["ttft_s"])
        check_masks(client.pid, options)
    bench.delivered(dict(trials=list(data.values())), client.evidence, 0)
    for row in data.values():
        if row["output_sha256"] != row.pop("stream"):
            raise ValueError("Stream IDs and delivery trace differ")
    return dict(weights=client.weights, setup_s=client.setup, batch=client.batch, requests=data)


def summarize(rounds):
    reference = rounds[0]["default"]
    expected = reference["requests"]
    lengths = workload(len(rounds[0]))
    complete = len(rounds) % cycle(len(rounds[0])) == 0
    cases = {"warm", "reset", *map(str, lengths)}
    stats = {}

    def evidence(ratios):
        mid = median(ratios)
        mad = median(abs(x-mid) for x in ratios)
        wins = sum(x > 1 for x in ratios)
        return wins, mad, 3*wins >= 2*len(ratios) and mid > 1+max(.03, mad)

    def total(sample, phase):
        rows = (sample["requests"][str(k)] for k in lengths)
        return sum(r["wall_s"] if phase == "wall" else r["timings"][phase] for r in rows)

    for mode in rounds[0]:
        changed = set()
        for trial in rounds:
            row = trial[mode]
            if set(row["requests"]) != cases:
                raise ValueError("Incomplete request coverage")
            if row["weights"] != reference["weights"]:
                raise ValueError("Weight layout changed")
            for case, r in row["requests"].items():
                ref = expected["warm" if case == "reset" else case]
                if r["input_sha256"] != ref["input_sha256"]:
                    raise ValueError("Input IDs changed")
                if r["output_sha256"] != ref["output_sha256"]:
                    changed.add(case)
        if changed and mode == "default":
            raise ValueError("Default output changed between requests")
        gain = {k: [total(t["default"], k)/total(t[mode], k) for t in rounds]
                for k in ("wall", "prompt_ms", "predicted_ms")}
        wins, mad, clear = evidence(gain["wall"])
        phases = {k: median(v) for k, v in gain.items()}
        by_input = {str(k): median(t["default"]["requests"][str(k)]["wall_s"] /
                                   t[mode]["requests"][str(k)]["wall_s"] for t in rounds)
                    for k in lengths}
        # Avoid trading a slower decode or short request for a faster long prompt.
        regressions = [k for k, speed in {**phases, **by_input}.items() if speed < 1/1.03]
        stats[mode] = dict(changed_ids=sorted(changed), paired_median=phases, paired_by_input=by_input,
                           regressions=regressions, wins=wins, paired_mad=mad,
                           qualified=complete and not changed and not regressions and clear)

    # Require a clear paired gain before preferring more workers or a
    # second pool over a simpler setting that already beats the default.
    best = "default"
    eligible = [mode for mode, values in stats.items() if values["qualified"]]
    for mode in sorted(eligible, key=lambda m: (m == "split", rounds[0][m]["batch"]["threads"])):
        if stats[mode]["paired_median"]["wall"] <= stats[best]["paired_median"]["wall"]:
            continue
        if evidence([total(t[best], "wall")/total(t[mode], "wall") for t in rounds])[2]:
            best = mode
    return best, stats


def run(args):
    options, allowed = plans(args.model)
    if len(options) == 1:
        return dict(selected="default", launcher=[], settings=options, rounds=[], stats={})
    server = local.runtime("cpu", None, {})
    paths = [server, *weight_cache.shards(args.model)]
    start = [weight_cache.identity(p) for p in paths]
    modes, inputs, rounds = list(options), workload(len(options)), []
    count = args.rounds or cycle(len(options))
    for i in range(count):
        order, lengths = rotation(modes, i), rotation(inputs, i)
        print(f"Round {i+1}/{count}", *order, file=sys.stderr, flush=True)
        rounds.append({mode: sample(args, options[mode], lengths) for mode in order})
        if (options, allowed) != plans(args.model):
            raise ValueError("Available CPUs or worker choices changed")
    best, stats = summarize(rounds)
    layout = rounds[0]["default"]["weights"]
    flags = ["--weights", layout]
    if best != "default":
        flags.extend(x for k, v in options[best].items() if v is not None for x in ("--"+k.replace("_", "-"), str(v)))
    model_hashes = [weight_cache.sha256(p) for p in paths[1:]] if args.out else []
    binary_hash = weight_cache.sha256(server)
    if start != [weight_cache.identity(p) for p in paths]:
        raise ValueError("Model or executable changed")
    return dict(steps=args.steps, ctx=CTX, settings=options, selected=best, launcher=flags,
                input_lengths=list(inputs), available_cpus=allowed,
                stats=stats, rounds=rounds, model_sha256=model_hashes, binary_sha256=binary_hash)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=local.resolve_model)
    p.add_argument("--weights", choices=weight_cache.MODES, default="auto")
    p.add_argument("--rounds", type=int, help="Default to a balanced rotation of three, four or six rounds")
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--out", type=Path, help="Optional new JSON report")
    args = p.parse_args()
    if (args.rounds is not None and args.rounds < 1) or not 12 <= args.steps <= 128 or (args.out and args.out.exists()):
        p.error("Use positive rounds, 12–128 steps and a fresh report path")
    result = run(args)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf8") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
    if not result["rounds"]:
        print("Keeping the launcher defaults. No alternative pool to compare.")
    else:
        for mode, row in result["stats"].items():
            rate = row["paired_median"]
            note = "output IDs changed" if row["changed_ids"] else ""
            if row["regressions"]:
                labels = {"wall": "total", "prompt_ms": "prompt processing", "predicted_ms": "generation"}
                slow = [labels.get(k, f"{k}-token input") for k in row["regressions"]]
                note += " slower by over 3% for " + ", ".join(slow)
            print(mode, f'total {rate["wall"]:.3f}x, prompt {rate["prompt_ms"]:.3f}x, '
                        f'generation {rate["predicted_ms"]:.3f}x', note.strip())
        rotation_size = cycle(len(result["stats"]))
        if len(result["rounds"]) % rotation_size:
            print(f"Incomplete rotation. Use a multiple of {rotation_size} rounds to select a worker setting.")
        if result["selected"] == "default":
            print("Keeping the launcher's worker defaults.")
        elif any(s["qualified"] and s["paired_median"]["wall"] >
                 result["stats"][result["selected"]]["paired_median"]["wall"] for s in result["stats"].values()):
            print("Keeping the simpler pool because the extra gain was within the paired noise threshold.")
        print("Recommended local.py flags for this workload", *result["launcher"])


if __name__ == "__main__":
    main()
