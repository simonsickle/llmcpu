"""Verify every greedy BF16 head decision before paired Linux CPU timings.

Use taskset to choose CPUs. The runner warms up with one ordinary forward pass.
Wall time includes launch, packing, warm-up and exit. Decode starts at the last
prompt token. Peak RSS includes mapped GGUF pages as well as private allocations.
Auxiliary head bytes count classifier data and shadow reference scores only,
excluding the shared GGUF, common logits, allocation padding and worker scratch.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
import tempfile
import time

import weight_cache


VOCAB, GROUP = 151936, 24
FLAGS = {"previous": [], "full": [], "shadow": ["--shadow-head"], "screen": ["--screen-head"]}
OMP = {"OMP_PLACES": "threads", "OMP_PROC_BIND": "close"}


def invoke(command, threads):
    # wait4 reports this child alone. RUSAGE_CHILDREN would include earlier launches.
    env = {k: v for k, v in os.environ.items() if not k.startswith(("OMP_", "GOMP_", "KMP_", "LLMCPU_"))}
    env.update(OMP, OMP_NUM_THREADS=str(threads))
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as log:
        start = time.monotonic()
        with subprocess.Popen(command, stdout=out, stderr=log, env=env) as p:
            _, status, usage = os.wait4(p.pid, 0)
            p.returncode = os.waitstatus_to_exitcode(status)
        elapsed = time.monotonic() - start
        log.seek(0)
        err = log.read().decode(errors="replace")
        if p.returncode:
            raise RuntimeError(f"Standalone runner exited with {p.returncode}\n{err[-1000:]}")
        out.seek(0)
        return out.read().decode(), err.splitlines(), elapsed, usage.ru_maxrss * 1024


def screen_stats(lines, mode, tokens):
    storage = [line for line in lines if line.startswith("head_storage")]
    events = [line for line in lines if line.startswith(("head_screen", "screen_"))]
    if mode not in ("screen", "shadow"):
        if events or storage:
            raise ValueError("Unexpected screen activity in the full classifier")
        return None
    shadow = mode == "shadow"
    label = "shadow" if shadow else "greedy"
    source = "packed" if shadow else "mapped"
    if storage != [f"head_storage={source}"]:
        raise ValueError("Unexpected or missing classifier storage mode")
    if len(events) != 3:
        raise ValueError("Missing or duplicate screen diagnostics")
    head = re.fullmatch(rf"head_screen={label} plane_bytes=(\d+)", events[0])
    counts = re.fullmatch(r"screen_rows=(\d+) screen_kept=(\d+) screen_errors=0 screen_fallbacks=0", events[1])
    check = re.fullmatch(r"screen_checked=(\d+)", events[2])
    if not head or not counts or not check:
        raise ValueError("Wrong head mode, fallback, or failed shadow check")
    rows, kept = map(int, counts.groups())
    plane, checked = int(head[1]), int(check[1])
    if (plane not in (VOCAB * (k + 16) for k in (896, 1536, 2048)) or
            rows != tokens * VOCAB or not tokens <= kept <= rows or checked != (rows if shadow else 0)):
        raise ValueError("Unexpected head size or incomplete score coverage")
    return dict(mode=label, storage=source, plane_bytes=plane, rows=rows, kept=kept, checked=checked,
                errors=0, fallbacks=0, retained_fraction=kept / rows)


def single(lines, prefix, pattern):
    found = [line for line in lines if line.startswith(prefix)]
    if len(found) != 1 or not (match := re.fullmatch(pattern, found[0])):
        raise ValueError(f"Missing, duplicate or malformed {prefix} record")
    return match.groups()


def launch(args, mode, lengths, answers, layout):
    binary = args.previous if mode == "previous" else args.current
    command = [binary.resolve(), args.model, "--input", args.input, "--threads", str(args.threads),
               "--steps", str(args.steps), "--group", str(GROUP), "--repeat", str(args.repeat),
               "--profile", *FLAGS[mode]]
    output, lines, wall, peak = invoke(command, args.threads)
    cpus, = single(lines, "initial_worker_cpus", r"initial_worker_cpus((?: \d+)+)")
    workers = list(map(int, cpus.split()))
    threads, ctx, setup, body, head = single(lines, "threads=",
        r"threads=(\d+) context=(\d+) setup_s=(\d+\.\d+) backend=lossless body_bytes=(\d+) vocab_bytes=(\d+)")
    metadata = dict(worker_cpus=workers, context=int(ctx), packed_body_bytes=int(body))
    if mode != "screen":
        metadata["full_packed_vocab_bytes"] = int(head)
    if (int(threads) != args.threads or len(workers) != args.threads or len(set(workers)) != args.threads or
            not set(workers) <= os.sched_getaffinity(0) or int(ctx) != max(lengths) + args.steps - 1 or
            min(int(body), peak) <= 0 or not 0 < float(setup) <= wall < math.inf or
            (int(head) == 0) != (mode == "screen") or any(layout.get(k, v) != v for k, v in metadata.items())):
        raise ValueError("Invalid load measurement, worker placement or classifier layout")
    layout.update(metadata)
    rows = [json.loads(line) for line in output.splitlines()]
    profiles = [line for line in lines if line.startswith("passes=")]
    if len(rows) != len(lengths) * args.repeat or len(profiles) != len(rows):
        raise ValueError("Missing or duplicate requests or profiles")
    prefill = decode = vocab_ms = 0.
    for index, (row, profile) in enumerate(zip(rows, profiles)):
        trial, i = divmod(index, len(lengths))
        expected = dict(trial=trial + 1, streams=1, generated=args.steps, passes=args.steps, prompt_tokens=lengths[i],
                        drafts=0, accepted=0, hits=0, leaves=0, draft_model_tokens=0)
        if any(type(row.get(k)) is not int or row[k] != v for k, v in expected.items()):
            raise ValueError("Expected direct single-stream greedy generation")
        ids, = row["outputs"]
        if (not isinstance(ids, list) or len(ids) != args.steps or
                any(type(t) is not int or not 0 <= t < VOCAB for t in ids) or answers.setdefault(i, ids) != ids):
            raise ValueError(f"Invalid or different token IDs in {mode}, request {i+1}")
        if (not (0 <= row["prefill_s"] < math.inf and 0 < row["decode_s"] < math.inf) or
                (lengths[i] > 1 and not row["prefill_s"]) or
                not math.isclose(row["tps"], args.steps / row["decode_s"], rel_tol=1e-7)):
            raise ValueError("Invalid request timing")
        # Profile averages include prompt passes even though only decode evaluates the head.
        match = re.fullmatch(r"passes=(\d+) logits_passes=(\d+) ms_per_pass .* vocab=(\d+\.\d+)", profile)
        pages, tail = divmod(lengths[i] - 1, 512)
        passes = args.steps + pages * math.ceil(512 / GROUP) + math.ceil(tail / GROUP)
        if (not match or (int(match[1]), int(match[2])) != (passes, args.steps) or
                not 0 < float(match[3]) < math.inf):
            raise ValueError("Wrong classifier pass count or timing")
        prefill += row["prefill_s"]
        decode += row["decode_s"]
        vocab_ms += passes * float(match[3])
    if float(setup) + prefill + decode > wall + .001:
        raise ValueError("Reported phases exceed process wall time")
    tokens = args.steps * len(rows)
    return dict(setup_s=float(setup), wall_s=wall, peak_rss_bytes=peak, packed_vocab_bytes=int(head),
                prefill_s=prefill, decode_s=decode,
                decode_tps=tokens / decode, including_prefill_tps=tokens / (prefill + decode),
                vocab_ms_per_token=vocab_ms / tokens, screen=screen_stats(lines, mode, tokens))


def summarize(rounds):
    fields = ("setup_s", "wall_s", "decode_tps", "including_prefill_tps", "vocab_ms_per_token")
    medians = {mode: {k: median(r[mode][k] for r in rounds) for k in (*fields, "peak_rss_bytes")}
               for mode in ("full", "screen")}
    paired = {}
    for k in fields:
        a, b = ("screen", "full") if k.endswith("_tps") else ("full", "screen")
        gains = [r[a][k] / r[b][k] for r in rounds]
        paired[k] = dict(median_speedup=median(gains), wins=sum(g > 1 for g in gains))
    return dict(medians=medians, paired_screen_over_full=paired,
                median_extra_peak_rss_bytes=median(r["screen"]["peak_rss_bytes"] - r["full"]["peak_rss_bytes"]
                                                   for r in rounds))


def run(args):
    affinity = sorted(os.sched_getaffinity(0))
    if (not 1 <= args.threads <= min(256, len(affinity)) or args.steps < 1 or
            args.repeat < 1 or args.rounds < 0 or args.rounds % 2):
        raise ValueError("Choose available workers, positive steps and repeats, and an even round count")
    paths = dict(model=args.model, current=args.current, input=args.input)
    if args.previous:
        paths["previous"] = args.previous
    original = {k: weight_cache.identity(p) for k, p in paths.items()}
    if args.previous and original["current"] == original["previous"]:
        raise ValueError("Supply an independent previous executable")
    prompts = [line.split() for line in args.input.read_text().splitlines()]
    lengths = list(map(len, prompts))
    if (not lengths or min(lengths) == 0 or max(lengths) + args.steps - 1 > 32768 or
            any(not s.isascii() or not s.isdecimal() or int(s) >= VOCAB for row in prompts for s in row)):
        raise ValueError("Expected valid Qwen token IDs and a context of at most 32768")
    hashes = {k: weight_cache.sha256(p) for k, p in paths.items()}
    answers, layout, rounds = {}, {}, []
    modes = (["previous"] if args.previous else []) + ["full", "shadow", "screen"]
    validation = {m: launch(args, m, lengths, answers, layout) for m in modes}
    shadow = validation["shadow"]["screen"]
    expected = dict(shadow, mode="greedy", storage="mapped", checked=0)
    if validation["screen"]["screen"] != expected:
        raise ValueError("Greedy and shadow screens disagree on retained row count or layout")
    packed, plane = layout["full_packed_vocab_bytes"], shadow["plane_bytes"]
    width = plane // VOCAB - 16
    # Matrix::pack stores one flag per two rows by 64 values plus a tile offset.
    blocks = width * VOCAB // 128
    payload = packed - blocks - 8 * (VOCAB // 64)
    if not 192 * blocks <= payload <= 256 * blocks or payload % 64:
        raise ValueError("Packed classifier size does not match the screened width")
    auxiliary = dict(full=packed, screen=plane, shadow=packed + plane + 4 * VOCAB, saved_by_screen=packed - plane)
    print(f"Auxiliary head storage falls from {packed/2**20:.2f} to {plane/2**20:.2f} MiB "
          f"({(packed-plane)/2**20:.2f} MiB saved)", flush=True)
    print(f"Checked {shadow['checked']:,} scores, retained {shadow['retained_fraction']:.3%}", flush=True)
    for i in range(args.rounds):
        order = ("screen", "full") if i % 2 else ("full", "screen")
        trial = {m: launch(args, m, lengths, answers, layout) for m in order}
        if trial["screen"]["screen"] != expected:
            raise ValueError("Timed screen coverage changed")
        rounds.append(trial)
        print(i+1, *[f"{m} {trial[m]['decode_tps']:.3f} tokens/s" for m in order], flush=True)
    if (sorted(os.sched_getaffinity(0)) != affinity or
            any(weight_cache.identity(p) != original[k] for k, p in paths.items())):
        raise ValueError("Affinity, input, model or executable changed during the run")
    # Match the standalone pilot digest of the outputs arrays, in trial and prompt order.
    outputs = [[answers[i]] for i in range(len(lengths))] * args.repeat
    hashes["output"] = hashlib.sha256(json.dumps(outputs).encode()).hexdigest()
    return dict(sha256=hashes, affinity=affinity, omp=OMP, threads=args.threads, group=GROUP, warmup=1,
                width=width, vocabulary=VOCAB, generated_per_process=args.steps * args.repeat * len(lengths),
                prompt_tokens=lengths, steps=args.steps, repeat=args.repeat, layout=layout,
                auxiliary_head_bytes=auxiliary,
                validation=validation, rounds=rounds, summary=summarize(rounds) if rounds else None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--current", type=Path, default=Path("build/qwen"))
    p.add_argument("--previous", type=Path, help="Optional older full-head binary for token comparison only")
    p.add_argument("--input", type=Path, default=Path("tests/qwen/prompts.ids"))
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--rounds", type=int, default=6, help="Even paired rounds, or 0 for validation only")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if not sys.platform.startswith("linux") or args.out.exists():
        p.error("Use the standalone Linux build and a new output file")
    report = run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write("\n")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
