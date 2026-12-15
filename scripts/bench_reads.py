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
import sys
import time
from unittest.mock import patch

from bench_desktop import digest
import local
import weight_cache


MODES = {"packed": ("packed", 0), "adaptive": ("adaptive", 0), "selected": ("stream", 0),
         "stream": ("stream", 0), "pipeline": ("pipeline", 0), "history": ("pipeline", 1),
         "router": ("pipeline", 2), "unseen": ("pipeline", 3)}
PROMPTS = {"tiny": "The", "short": "What is the capital of France? Reply with the city name only.",
           "code": "Write a Python function that returns the mean of a list of numbers.\n"
                   "Include a docstring and handle empty input.\n\ndef mean(numbers):\n"}
CTX = 2048


def resident_pages(fd):
    with mmap.mmap(fd, 0, access=mmap.ACCESS_COPY) as view:
        vector = (ctypes.c_ubyte * ((len(view)+mmap.PAGESIZE-1)//mmap.PAGESIZE))()
        addr = ctypes.addressof(ctypes.c_char.from_buffer(view))
        if ctypes.CDLL(None, use_errno=True).mincore(ctypes.c_void_p(addr), ctypes.c_size_t(len(view)), vector):
            code = ctypes.get_errno()
            raise OSError(code, os.strerror(code))
        return sum(v & 1 for v in vector)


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
    selected = "llmcpu selected expert read-ahead" in lines
    if (sorted(mapped) != sorted((name, str(v["bytes"])) for name, v in packed.items()) or
            (mode != "adaptive" and selected != (mode == "stream")) or bool(readers) != (mode == "pipeline") or
            len(logs) != len(readers) or any(not int(n) or int(flag) != lookahead for n, flag in readers) or
            len(routers) != (len(readers) if lookahead >= 2 else 0)):
        raise ValueError(f"Missing or unexpected {mode} mapping, read-ahead or reader evidence")
    stats = Counter()
    for line in logs:
        parts = line.split()
        if parts[::2] != ["routes", "replaced", "forecasts", "matches", "demand_bytes", "forecast_bytes", "skipped_bytes"]:
            raise ValueError("Unexpected expert reader counters")
        stats.update({k: int(v) for k, v in zip(parts[::2], parts[1::2], strict=True)})
    if readers and (not stats["routes"] or stats["matches"] > stats["forecasts"] or
                    (not lookahead and (stats["forecasts"] or stats["forecast_bytes"]))):
        raise ValueError("Inconsistent expert reader activity")
    router = Counter()
    for forecasts, matches in routers:
        if int(matches) > int(forecasts):
            raise ValueError("Inconsistent router matches")
        router.update(forecasts=int(forecasts), matches=int(matches))
    dense = sum(map(int, re.findall(r"^llmcpu prefetched dense pack (\d+) bytes$", text, re.M)))
    return dict(selected=selected, dense_hint_bytes=dense, gguf_hint="llmcpu GGUF expert read-ahead" in lines,
                background="llmcpu started background pack read-ahead" in lines,
                reader_layers=[int(n) for n, _ in readers], reader_totals=stats, router_totals=router)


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
        ids = client.json("/tokenize", dict(content=prompt, add_special=True))["tokens"]
        row.update(setup_s=client.setup, input_sha256=digest(ids))
        for request in ("first", "repeat"):
            before = counters(client.pid)
            r = local.measure(client, prompt, args.steps, expected=len(ids))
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
    row.update(evidence(client.evidence, info["packed"], mode, lookahead))
    if name == "selected" and row["dense_hint_bytes"]:
        raise ValueError("Dense pack prefetch ran in the selected-only control")
    return row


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
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if sys.platform != "linux":
        p.error("This benchmark requires Linux mincore and /proc counters")
    args.threads, args.mask = local.cpu_options(args.model, args.threads, args.mask)
    if args.rounds < 1 or not 1 <= args.steps <= 1024 or not 1 <= args.threads <= 256 or args.out.exists():
        p.error("Choose positive rounds, 1–1024 steps, 1–256 threads and a new output file")
    data = run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(data["median_paired_speedup_over_packed"], indent=2))


if __name__ == "__main__":
    main()
