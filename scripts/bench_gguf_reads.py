"""Time the pinned GPT-OSS GGUF with actual selected expert read-ahead on Linux.

Close other servers using this file before --drop-gguf. Only this owned,
hash-checked GGUF receives DONTNEED. The file lock is advisory.
"""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import stat
from statistics import median
import sys
from unittest.mock import patch

from bench_reads import CTX, PROMPTS, measure_pair, probe, resident_pages
from check_desktop import CHUNKS
import fetch_desktop
import local
import weight_cache


MODEL = "gpt-oss-20b"
MODES = {"mapped": "mapped", "projection": "stream-gguf", "layer": "stream-gguf"}
EVENT = re.compile(r"llmcpu raw GGUF demand routes (\d+) projections (\d+) selected_bytes (\d+) "
                   r"hint_bytes (\d+) fallback (\d+)")
EXPERT = 2880*2880//32*17*3
SINGLE = 24*4*EXPERT


@contextmanager
def owned_gguf(path, expected, size, drop):
    import fcntl
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as file:
        s = os.fstat(fd)
        if not stat.S_ISREG(s.st_mode) or s.st_size != size:
            raise ValueError("Wrong GGUF size or type")
        if drop:
            if s.st_nlink != 1 or s.st_uid != os.geteuid():
                raise ValueError("Only a private, owned model may be advised away")
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if hashlib.file_digest(file, "sha256").hexdigest() != expected:
            raise ValueError("Expected the pinned model SHA-256")

        def verify():
            now = os.stat(path, follow_symlinks=False)
            for field in ("st_ino", "st_dev", "st_size", "st_mtime_ns", "st_ctime_ns"):
                if getattr(s, field) != getattr(now, field):
                    raise ValueError("GGUF changed")

        def prepare():
            verify()
            if drop:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            pages = resident_pages(fd)
            if drop and pages:
                raise ValueError(f"{pages} GGUF pages stayed resident")
            return pages

        yield prepare
        verify()


def proof(lines, mode, steps, *, checks=False):
    for expected in ("llmcpu Q8_0 rows AVX-512 VNNI", "llmcpu MXFP4 rows AVX-512 VNNI"):
        if expected not in lines:
            raise ValueError(f"Missing CPU kernel: {expected}")
    if ("llmcpu enabled GGUF expert streaming" in lines) != (mode != "mapped"):
        raise ValueError("Unexpected GGUF streaming selection")
    logs = [line for line in lines if line.startswith("llmcpu raw GGUF demand ")]
    expected = len(CHUNKS) if steps is None else steps+1 if checks else 2*steps
    if len(logs) != (expected if mode == "layer" else 0):
        raise ValueError(f"Expected one event per graph on the layer reader, found {len(logs)}")
    submitted, logical = [], []
    for i, line in enumerate(logs):
        match = EVENT.fullmatch(line)
        if not match:
            raise ValueError("Unknown raw read event")
        layers, projections, selected, hints, fallback = map(int, match.groups())
        singleton = CHUNKS[i]==1 if steps is None else checks or i % steps != 0
        if (layers != 24 or projections != 72 or fallback or selected % EXPERT or
                not SINGLE <= selected <= 8*SINGLE or (singleton and selected != SINGLE) or
                hints > selected):
            raise ValueError(f"Wrong layer coverage: {line}")
        submitted.append(hints)
        logical.append(selected)
    if not checks and logical[:steps] != logical[steps:]:
        raise ValueError("Expert selection size changed between requests")
    if mode != "projection" and "llmcpu GGUF expert read-ahead" in lines:
        raise ValueError("Unexpected per-projection read in a control or layer graph")
    return dict(dense_hint="llmcpu prefetched dense GGUF tensors" in lines,
                per_tensor_hint="llmcpu GGUF expert read-ahead" in lines,
                layer_hint_bytes=submitted, layer_selected_bytes=logical)


def environment(mode):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LLMCPU_", "GGML_"))}
    env["LLMCPU_RAW_DEMAND"] = "1" if mode == "layer" else "0"
    return env


def launch(args, mode, prepare):
    env = environment(mode)
    row = dict(prelaunch_resident_pages=prepare())
    with patch.dict(os.environ, env, clear=True), local.running(
            args.model, "cpu", args.threads, CTX, mask=args.mask, batch_threads=args.threads,
            batch_mask=args.mask, weights=MODES[mode], bench=True) as client:
        if not client.checkpoints_disabled or client.weights != MODES[mode]:
            raise ValueError("Wrong weight mode or active checkpoints")
        row.update(measure_pair(client, PROMPTS[args.prompt], args.steps))
    row.update(proof(client.evidence, mode, args.steps))
    return row


def check_scores(args):
    sha = fetch_desktop.PACKAGES[MODEL][2][args.model.name]
    checker = local.runtime("cpu", None, {}).with_name("check-desktop-logits")
    before = weight_cache.identity(checker)
    steps = args.steps if args.scores == "decode" else None
    modes = {}
    with owned_gguf(args.model, sha, fetch_desktop.SINGLE_FILE_BYTES[MODEL], args.drop_gguf) as prepare:
        for mode, weights in MODES.items():
            env = environment(mode)
            weight_cache.options(args.model, "cpu", weights, env)
            env.update(LLMCPU_STOCK="0", LLMCPU_TRACE="1", LLMCPU_CHECK_ROW_MAJOR="1")
            pages = prepare()
            scores, lines = probe(checker, args.model, args.threads, steps, env, mode)
            if "llmcpu checker repack disabled" not in lines:
                raise ValueError("Score check did not use the original GGUF layout")
            if modes and modes["mapped"]["scores"] != scores:
                raise ValueError(f"Input IDs, vocabulary scores or top tokens changed in {mode}")
            stats = proof(lines, mode, steps, checks=True)
            if mode == "layer" and args.drop_gguf and not sum(stats["layer_hint_bytes"]):
                raise ValueError("No selected expert reads were exercised in the cold check")
            modes[mode] = dict(prelaunch_resident_pages=pages, scores=scores, **stats)
            print(mode, scores["logits"], "scores", sum(stats["layer_hint_bytes"]), "hint bytes", flush=True)
    if before != weight_cache.identity(checker):
        raise ValueError("Checker changed")
    return dict(model_sha256=sha, checker_sha256=weight_cache.sha256(checker), threads=args.threads,
                cpus=sorted(os.sched_getaffinity(0)), drop_gguf=args.drop_gguf, steps=steps, modes=modes)


def run(args):
    sha = fetch_desktop.PACKAGES[MODEL][2][args.model.name]
    server = local.runtime("cpu", None, {})
    before = weight_cache.identity(server)
    rounds, order = [], list(MODES)
    with owned_gguf(args.model, sha, fetch_desktop.SINGLE_FILE_BYTES[MODEL], args.drop_gguf) as prepare:
        for i in range(args.rounds):
            batch = {}
            for mode in order:
                row = batch[mode] = launch(args, mode, prepare)
                baseline = rounds[0]["mapped"] if rounds else batch["mapped"]
                if row["input_sha256"] != baseline["input_sha256"] or any(
                        row[phase]["output_sha256"] != baseline["first"]["output_sha256"] for phase in ("first", "repeat")):
                    raise ValueError("Input IDs or output tokens changed")
                print(i+1, mode, round(row["launch"]["ttft_s"], 3), round(row["launch"]["wall_s"], 3),
                      round(row["repeat"]["wall_s"], 3), sum(row["layer_hint_bytes"]), flush=True)
            rounds.append(batch)
            order = order[1:]+order[:1]
    if before != weight_cache.identity(server):
        raise ValueError("Server changed")
    summary = {f"{phase}_{metric}": {mode: median(r[mode][phase][metric]/r["layer"][phase][metric]
               for r in rounds) for mode in ("mapped", "projection")} for phase in ("launch", "repeat")
               for metric in ("ttft_s", "wall_s")}
    return dict(threads=args.threads, mask=args.mask, ctx=CTX, steps=args.steps, drop_gguf=args.drop_gguf,
                model_sha256=sha, server_sha256=weight_cache.sha256(server), prompt=PROMPTS[args.prompt],
                median_paired_layer_speedup=summary, rounds=rounds)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--threads", type=int)
    p.add_argument("--mask")
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--prompt", choices=PROMPTS, default="tiny")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--drop-gguf", action="store_true")
    p.add_argument("--scores", choices=("decode", "full"),
                   help="Check full vocabulary scores on singletons or 456 prompt positions instead of timing")
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    if sys.platform != "linux" or args.rounds < 1 or not 1 <= args.steps <= 1024 or args.out.exists():
        p.error("Use Linux, a new output file, positive rounds and 1–1024 output tokens")
    args.model = local.resolve_model(MODEL)
    args.threads, args.mask = local.cpu_options(args.model, args.threads, args.mask)
    if not 1 <= args.threads <= 256 or (args.mask and int(args.mask, 16).bit_count() != args.threads):
        p.error("Choose 1 to 256 threads and a matching CPU mask")
    if args.scores and (args.mask or args.scores == "decode" and args.steps > 512):
        p.error("For score checks use taskset to set affinity and at most 512 singleton steps")
    obj = check_scores(args) if args.scores else run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")
    if not args.scores:
        print(obj["median_paired_layer_speedup"])


if __name__ == "__main__":
    main()
