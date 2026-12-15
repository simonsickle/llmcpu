"""Rotate Linux CPU servers for two identical uncached requests on a prepared MoE.

Close all other servers using this pack before --drop-pack. The lock is advisory.
Only prepared packs get DONTNEED. GGUF pages and device caches can stay warm.
"""
import argparse
from collections import Counter
from contextlib import ExitStack
import ctypes
import hashlib
import json
import mmap
import os
from pathlib import Path
import re
import stat
from statistics import median
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch

from bench_desktop import digest
from check_desktop import read_stream
import local
import weight_cache


MODES = {"packed": ("packed", 0), "adaptive": ("adaptive", 0), "selected": ("stream", 0),
         "stream": ("stream", 0), "pipeline": ("pipeline", 0), "history": ("pipeline", 1),
         "router": ("pipeline", 2), "unseen": ("pipeline", 3)}
PROMPTS = {"tiny": "The", "short": "What is the capital of France? Reply with the city name only.",
           "code": "Write a Python function that returns the mean of a list of numbers.\n"
                   "Include a docstring and handle empty input.\n\ndef mean(numbers):\n"}
CTX = 2048


# ACCESS_COPY exposes a writable buffer to ctypes. Keep the potential
# private-write reservation bounded even for a multi-GiB pack on Linux.
MINCORE_WINDOW = 64 << 20


def resident_pages(fd):
    size = os.fstat(fd).st_size
    resident = 0
    libc = ctypes.CDLL(None, use_errno=True)
    for offset in range(0, size, MINCORE_WINDOW):
        length = min(size-offset, MINCORE_WINDOW)
        with mmap.mmap(fd, length, access=mmap.ACCESS_COPY, offset=offset) as view:
            vector = (ctypes.c_ubyte * ((length+mmap.PAGESIZE-1)//mmap.PAGESIZE))()
            addr = ctypes.addressof(ctypes.c_char.from_buffer(view))
            if libc.mincore(ctypes.c_void_p(addr), ctypes.c_size_t(length), vector):
                code = ctypes.get_errno()
                raise OSError(code, os.strerror(code))
            resident += sum(v & 1 for v in vector)
    return resident


def prepare(folder, info, drop, verify):
    """Validate and lock every descriptor before advising any of them."""
    import fcntl
    files = []
    with ExitStack() as stack:
        for name, expected in info["packed"].items():
            if not re.fullmatch(r"[0-9]+\.pack", name):
                raise ValueError("Unexpected prepared weight name")
            fd = os.open(folder / name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            file = stack.enter_context(os.fdopen(fd, "rb"))
            s = os.fstat(fd)
            identity = dict(bytes=s.st_size, modified_ns=s.st_mtime_ns, file_id=s.st_ino, device=s.st_dev)
            if (not stat.S_ISREG(s.st_mode) or s.st_nlink != 1 or s.st_uid != os.geteuid() or
                    identity != expected or identity in info["sources"].values()):
                raise ValueError("Expected a private, unchanged prepared pack")
            if drop:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if verify and hashlib.file_digest(file, "sha256").hexdigest() != info["sha256"][name]:
                    raise ValueError("Prepared pack SHA-256 mismatch")
            files.append(fd)
        if drop:
            for fd in files:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        return sum(resident_pages(fd) for fd in files)


def counters(pid):
    proc = Path("/proc") / str(pid)
    # Field 3 follows the parenthesized name, which may itself contain ')'.
    fields = (proc / "stat").read_bytes().rsplit(b")", 1)[1].split()
    io = dict(line.split(": ") for line in (proc / "io").read_text().splitlines())
    return dict(read_bytes=int(io["read_bytes"]), minor_faults=int(fields[7]), major_faults=int(fields[9]))


def evidence(lines, packed, mode, lookahead):
    text = "\n".join(lines)
    mapped = re.findall(r"^llmcpu mapped ([0-9]+\.pack) ([0-9]+) bytes$", text, re.M)
    readers = re.findall(r"^llmcpu expert reader (\d+) layers lookahead ([0-3])$", text, re.M)
    logs = re.findall(r"^llmcpu expert reads (.*)$", text, re.M)
    routers = re.findall(r"^llmcpu expert router forecasts (\d+) matches (\d+)$", text, re.M)
    prepared = re.findall(r"^llmcpu prepared (\d+) expert read routers$", text, re.M)
    selected = "llmcpu selected expert read-ahead" in lines
    if (sorted(mapped) != sorted((name, str(v["bytes"])) for name, v in packed.items()) or
            (mode != "adaptive" and selected != (mode == "stream")) or bool(readers) != (mode == "pipeline") or
            len(logs) != len(readers) or any(not int(n) or int(flag) != lookahead for n, flag in readers) or
            len(routers) != (len(readers) if lookahead >= 2 else 0)):
        raise ValueError(f"Missing or unexpected {mode} mapping, read-ahead or reader evidence")
    # An idle but prepared gate is valid when all pages are warm. A
    # missing or unsupported gate cannot establish a router comparison.
    gates = sum(map(int, prepared))
    if lookahead >= 2 and (not gates or gates > sum(int(n) for n, _ in readers)):
        raise ValueError("Gate comparison requires prepared next-layer routers")
    stats = Counter()
    for line in logs:
        parts = line.split()
        if parts[::2] != ["routes", "replaced", "forecasts", "matches", "demand_bytes", "forecast_bytes", "skipped_bytes"]:
            raise ValueError("Unexpected expert reader counters")
        values = {k: int(v) for k, v in zip(parts[::2], parts[1::2], strict=True)}
        if (min(values.values()) < 0 or values["replaced"] > values["routes"] or
                not values["matches"] <= values["forecasts"] <= values["routes"] or
                values["forecast_bytes"] > values["forecasts"] * (512 << 10)):
            raise ValueError("Inconsistent expert reader counters")
        stats.update(values)
    if readers and (not stats["routes"] or (not lookahead and stats["forecasts"])):
        raise ValueError("Inconsistent expert reader activity")
    router = Counter()
    for forecasts, matches in routers:
        if int(matches) > int(forecasts):
            raise ValueError("Inconsistent router matches")
        router.update(forecasts=int(forecasts), matches=int(matches))
    if lookahead >= 2 and any(stats[key] != router[key] for key in ("forecasts", "matches")):
        raise ValueError("Router and reader forecast counters disagree")
    dense = sum(map(int, re.findall(r"^llmcpu prefetched dense pack (\d+) bytes$", text, re.M)))
    return dict(selected=selected, prepared_routers=gates, dense_hint_bytes=dense, gguf_hint="llmcpu GGUF expert read-ahead" in lines,
                background="llmcpu started background pack read-ahead" in lines,
                reader_layers=[int(n) for n, _ in readers], reader_totals=stats, router_totals=router)


def measure_pair(client, prompt, steps):
    """Keep launch, cold request and warm repeat accounting identical across readers."""
    row = {}
    ids = client.json("/tokenize", dict(content=prompt, add_special=True))["tokens"]
    row.update(setup_s=client.setup, input_sha256=digest(ids))
    for request in ("first", "repeat"):
        before = counters(client.pid)
        r = local.measure(client, prompt, steps, expected=len(ids))
        elapsed = time.perf_counter()-client.started
        after = counters(client.pid)
        diff = {k: v-before[k] for k, v in after.items()}
        if min(diff.values()) < 0 or not 0 < r["ttft_s"] <= r["wall_s"]:
            raise ValueError("Invalid process counters or timing")
        row[request] = dict(wall_s=r["wall_s"], ttft_s=r["ttft_s"], output_sha256=digest(r["tokens"]), **diff)
        if request == "first":
            row["ready"] = before
            row["launch"] = dict(wall_s=elapsed, ttft_s=elapsed-r["wall_s"]+r["ttft_s"], **after)
        else:
            row["through_repeat"] = after
    row["first_minus_repeat"] = {k: row["first"][k]-row["repeat"][k] for k in ("wall_s", "ttft_s", *diff)}
    return row


def launch(args, folder, info, name, verify):
    mode, lookahead = MODES[name]
    prompt = PROMPTS[args.prompt]
    env = {k: v for k, v in os.environ.items() if not k.startswith("LLMCPU_")}
    env["LLMCPU_LOOKAHEAD"] = str(lookahead)
    env["LLMCPU_PACK_DENSE"] = "0" if name == "selected" else "1"
    pages = prepare(folder, info, args.drop_pack, verify)
    row = dict(weights=mode, lookahead=lookahead, prelaunch_resident_pages=pages)
    with patch.dict(os.environ, env, clear=True), local.running(
            args.model, "cpu", args.threads, CTX, mask=args.mask, batch_threads=args.threads,
            batch_mask=args.mask, weights=mode, pack_dir=folder, bench=True) as client:
        row.update(measure_pair(client, prompt, args.steps))
    row.update(evidence(client.evidence, info["packed"], mode, lookahead))
    if name == "selected" and row["dense_hint_bytes"]:
        raise ValueError("Dense pack prefetch ran in the selected-only control")
    return row


def probe(checker, model, threads, steps, env, name):
    """Use a one-token prefix and singletons, or all standard chunks when steps is None."""
    cmd = [checker, model, str(threads), str(threads)]
    if steps is not None:
        cmd.extend(["1", "1", str(steps)])
    with tempfile.TemporaryFile() as log, subprocess.Popen(
            cmd, env=env, stdout=subprocess.PIPE, stderr=log) as proc:
        try:
            if steps is not None:
                prefix = proc.stdout.read(4)
                if len(prefix) != 4:
                    raise ValueError("Incomplete input prefix")
            values, _ = read_stream(proc.stdout, steps)
            if proc.wait(timeout=60):
                raise RuntimeError(f"Score check failed for {name}")
        except BaseException:
            proc.kill()
            raise
        log.seek(0)
        # The loader writes progress dots without a final newline.
        lines = [re.sub(r"^\.+(?=llmcpu )", "", line)
                 for line in log.read().decode(errors="replace").splitlines()]
    if steps is not None:
        values["prefix_sha256"] = hashlib.sha256(prefix).hexdigest()
    return values, lines


def score_checks(model, threads, steps, drop):
    """Read one prefix token and compare all vocabulary scores on singleton batches."""
    folder = weight_cache.check(model)
    info = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    checker = local.runtime("cpu", None, {}).with_name("check-desktop-logits")
    before = weight_cache.identity(checker)
    data = {}
    for name, (mode, lookahead) in MODES.items():
        env = {k: v for k, v in os.environ.items() if not k.startswith("LLMCPU_")}
        weight_cache.options(model, "cpu", mode, env, pack_dir=folder)
        env.update(LLMCPU_STOCK="0", LLMCPU_TRACE="1", LLMCPU_LOOKAHEAD=str(lookahead),
                   LLMCPU_PACK_DENSE="0" if name == "selected" else "1")
        pages = prepare(folder, info, drop, not data)
        values, lines = probe(checker, model, threads, steps, env, name)
        if data and data["packed"]["scores"] != values:
            raise ValueError(f"Scores differ for {name}")
        stats = evidence(lines, info["packed"], mode, lookahead)
        if name == "selected" and stats["dense_hint_bytes"]:
            raise ValueError("Dense pack prefetch ran in the selected-only control")
        data[name] = dict(prelaunch_resident_pages=pages, scores=values, **stats)
        print(name, values["logits"], "scores,", stats["reader_totals"]["forecasts"], "forecasts", flush=True)
    if before != weight_cache.identity(checker) or weight_cache.check(model) != folder:
        raise ValueError("Model, pack or score checker changed")
    return dict(threads=threads, steps=steps, drop_pack=drop, checker_sha256=weight_cache.sha256(checker),
                model_sha256=[info["sha256"][s] for s in info["sources"]],
                pack_sha256=[info["sha256"][s] for s in info["packed"]], modes=data)


def run(args):
    folder = weight_cache.check(args.model)
    info = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    rounds, order = [], list(MODES)
    for i in range(args.rounds):
        results = {}
        for name in order:
            print(f"Round {i+1}  {name}", flush=True)
            row = launch(args, folder, info, name, not rounds and not results)
            baseline = rounds[0]["packed"] if rounds else results.get("packed", row)
            if row["input_sha256"] != baseline["input_sha256"] or any(
                    row[key]["output_sha256"] != baseline["first"]["output_sha256"] for key in ("first", "repeat")):
                raise ValueError(f"{name} token IDs differ from packed")
            results[name] = row
        rounds.append(results)
        order = order[1:] + order[:1]
    metrics = {"first": ("first", "wall_s"), "repeat": ("repeat", "wall_s"),
               "launch": ("launch", "wall_s"), "launch_ttft": ("launch", "ttft_s")}
    speedups = {key: {name: median(r["packed"][phase][field]/r[name][phase][field] for r in rounds)
                      for name in MODES if name != "packed"} for key, (phase, field) in metrics.items()}
    reads = {name: {key: median(r[name][key]["read_bytes"] for r in rounds)
                    for key in ("ready", "first", "launch", "repeat", "through_repeat")} for name in MODES}
    return dict(model_sha256=[info["sha256"][s] for s in info["sources"]],
                pack_sha256=[info["sha256"][s] for s in info["packed"]],
                pack_pages=sum((p["bytes"]+mmap.PAGESIZE-1)//mmap.PAGESIZE for p in info["packed"].values()),
                page_bytes=mmap.PAGESIZE, drop_pack=args.drop_pack, threads=args.threads, mask=args.mask,
                prompt=PROMPTS[args.prompt], steps=args.steps, ctx=CTX, median_paired_speedup_over_packed=speedups,
                median_process_read_bytes=reads, rounds=rounds,
                scope="Ready (after tokenization), launch (through first completion) and through_repeat are "
                      "cumulative server counters. First and repeat are request deltas. Reader and router totals "
                      "cover the server lifetime. Forecasts count predictions issued by the reader or computed by "
                      "the router. Matches count predictions found in actual expert selections. Reader byte counts "
                      "describe advisory hints. No counter measures physical device traffic.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=local.resolve_model)
    p.add_argument("--threads", type=int)
    p.add_argument("--mask")
    p.add_argument("--rounds", type=int, default=len(MODES))
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--prompt", choices=PROMPTS, default="tiny")
    p.add_argument("--drop-pack", action="store_true", help="Advise eviction of verified prepared packs before each launch")
    p.add_argument("--scores-only", action="store_true", help="Compare the full vocabulary after each singleton input")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if sys.platform != "linux":
        p.error("This benchmark requires Linux mincore and /proc counters")
    args.threads, args.mask = local.cpu_options(args.model, args.threads, args.mask)
    if args.rounds < 1 or not 1 <= args.steps <= 1024 or not 1 <= args.threads <= 256 or args.out.exists():
        p.error("Choose positive rounds, 1–1024 steps, 1–256 threads and a new output file")
    if args.scores_only and (args.steps > 512 or args.mask):
        p.error("Score checks support up to 512 steps. Use taskset for CPU affinity.")
    data = score_checks(args.model, args.threads, args.steps, args.drop_pack) if args.scores_only else run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")
    if not args.scores_only:
        print(json.dumps(data["median_paired_speedup_over_packed"], indent=2))


if __name__ == "__main__":
    main()
