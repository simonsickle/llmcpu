"""Hash all vocabulary logits for the same 456 positions with stock and optimized CPU kernels."""
import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import statistics
import struct
import subprocess
import tempfile
import time
from unittest.mock import patch

from bench_desktop import digest, workload

from local import (ROOT, batch_options, cpu_kernel_options, cpu_options, lossless_options, measure,
                   resolve_model, running, runtime)
import weight_cache


CHUNKS = [1, 3, 4, 7, 8, 17, 32, 128, 256]


def read_stream(stream, expected_count=None, on_row=None):
    def read(size):
        block = stream.read(size)
        if len(block) != size:
            raise ValueError("The logit checker did not return all the requested data")
        return block

    magic, width, count = struct.unpack("<3i", read(12))
    if expected_count is None:
        expected_count = sum(CHUNKS)
    if magic != 0x4c435055 or count != expected_count or not 1 <= width <= 2**20:
        raise ValueError("Invalid logit stream header")
    inputs, tokens, logits = (hashlib.sha256() for _ in range(3))
    rows = []
    for _ in range(count):
        meta = read(8)
        token, top = struct.unpack("<ii", meta)
        if min(token, top) < 0 or max(token, top) >= width:
            raise ValueError("Invalid token ID in logit stream")
        inputs.update(meta[:4])
        tokens.update(meta[4:])
        values = read(width*4)
        logits.update(values)
        if on_row is not None:
            on_row(token, top, values)
        rows.append((top, hashlib.sha256(values).digest()))
    if stream.read(1):
        raise ValueError("Unexpected data after the last output vector")
    return dict(positions=count, width=width, logits=count*width, input_sha256=inputs.hexdigest(),
                top_sha256=tokens.hexdigest(), logits_sha256=logits.hexdigest()), rows


def vocabulary(name, out, repeat):
    """Compare every text, decoded piece, attribute, score and ranked BPE merge."""
    model = resolve_model(name)
    path = out / f"{name}-vocab.json"
    if path.exists():
        raise FileExistsError(path)
    runs = {"stock": [], "cpu": []}
    reference = None
    for i in range(repeat):
        for engine in (("cpu", "stock") if i % 2 else ("stock", "cpu")):
            env = os.environ.copy()
            binary = runtime(engine, None, env).with_name("check-desktop-logits" + (".exe" if os.name == "nt" else ""))
            env.update(LLMCPU_STOCK="1" if engine == "stock" else "0", LLMCPU_TRACE="1")
            proc = subprocess.run([binary, model, "--vocab"], env=env, capture_output=True, timeout=120,
                                  creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            if proc.returncode:
                raise RuntimeError(proc.stderr.decode(errors="replace")[-1500:])
            magic, width, merges, us = struct.unpack_from("<3iq", proc.stdout)
            if magic != 0x4c43564f or width <= 0 or merges < 0 or us <= 0 or len(proc.stdout) < (width*16+merges*4+20):
                raise ValueError("Malformed vocabulary stream")
            evidence = [s for s in proc.stderr.decode(errors="replace").splitlines() if s.startswith("llmcpu ")]
            digest = hashlib.sha256(memoryview(proc.stdout)[20:]).hexdigest()
            data = (width, merges, digest)
            if reference is not None and reference != data:
                raise ValueError(f"Vocabulary differed for {name} on {engine}")
            reference = data
            runs[engine].append(dict(load_ms=us/1000, sha256=digest, evidence=evidence))
    medians = {k: statistics.median(t["load_ms"] for t in ts) for k, ts in runs.items()}
    print(f"{name} {width:,} tokens and {merges:,} merges match, "
          f"load {medians['stock']:.1f} -> {medians['cpu']:.1f} ms", flush=True)
    path.write_text(json.dumps(dict(model=model.name, tokens=width, merges=merges, median_ms=medians,
                                    runs=runs), indent=2)+"\n", encoding="utf-8")


def sampler(name, out, steps):
    """Compare each eligible AVX2 winner with the full sampling chain in the same process."""
    model = resolve_model(name)
    path = out / f"{name}-greedy.json"
    if path.exists():
        raise FileExistsError(path)
    threads, mask = cpu_options(model, None, None)
    with patch.dict(os.environ, LLMCPU_GREEDY="check"):
        with running(model, "cpu", threads, 4096, mask=mask, bench=True) as c:
            text, ids = workload(c, 32)
            request = measure(c, text, steps, expected=len(ids))
    records = [list(map(int, line.split()[-2:])) for line in c.evidence
               if line.startswith("llmcpu verified greedy ")]
    if not records or len(records) > steps or min(min(r) for r in records) < 0:
        raise ValueError(f"Invalid comparison count for {name}")
    medians = [statistics.median(col) for col in zip(*records)]
    print(f"{name} {len(records)}/{steps} greedy selections verified, "
          f"median scan {medians[0]:g} us, full chain {medians[1]:g} us", flush=True)
    data = dict(model=model.name, input_sha256=digest(ids), output_sha256=digest(request["tokens"]),
                steps=steps, verified=len(records), scan_median_us=medians[0], chain_median_us=medians[1],
                scan_then_chain_us=records)
    path.write_text(json.dumps(data, indent=2)+"\n", encoding="utf-8")


def replay_bytes(tokens, prefix, steps):
    if (prefix is None or prefix < 1 or len(tokens) != prefix+steps or
            any(type(t) is not int or not 0 <= t < 2**20 for t in tokens)):
        raise ValueError("Replay requires one exact prompt and continuation of valid token IDs")
    return struct.pack(f"<{len(tokens)}i", *tokens)


def compute(model, engine, verify=None, prefix=None, on_row=None, *, upper=False, palette=False, dense=None,
            steps=64, replay=None):
    backend = "stock" if engine == "stock" else "cpu"
    env = os.environ.copy()
    binary = runtime(backend, None, env).with_name("check-desktop-logits" + (".exe" if os.name == "nt" else ""))
    threads, mask = cpu_options(model, None, None)
    # First isolate just kernel and load-path changes at a fixed thread count.
    # Then exercise the production worker counts and expert scheduling too.
    options = batch_options(model, backend, threads, mask,
                            batch_threads=None if engine == "tuned" else threads)
    cpu_kernel_options(model, backend, env)
    lossless_options(model, backend, env, upper=upper, palette=palette, dense=dense)
    env.update(LLMCPU_TRACE="1",
               LLMCPU_ROUTE_ROWS=str(options["expert_rows"]), LLMCPU_MATRIX_ROWS=str(options["matrix_rows"]),
               LLMCPU_ROUTE_SLAB=str(options["expert_strip"]), LLMCPU_BATCH_MIN=str(options["min_tokens"]))
    mode, _ = weight_cache.options(model, backend, "auto", env)
    command = [binary, model, str(threads), str(options["threads"])]
    if verify is not None:
        command.append(str(verify))
    if prefix is not None:
        if (verify is None or not 1 <= verify <= steps <= 512 or not 1 <= prefix <= 8192-steps):
            raise ValueError("Verification requires a valid width, prefix and continuation within 8192 tokens")
        command.append(str(prefix))
        if steps != 64 or replay is not None:
            command.append(str(steps))
    elif steps != 64:
        raise ValueError("Nonstandard verification lengths need an explicit prefix")
    with tempfile.TemporaryFile() as log, (tempfile.TemporaryFile() if replay is not None else nullcontext()) as src:
        if replay is not None:
            raw = replay_bytes(replay, prefix, steps)
            src.write(raw)
            src.seek(0)
            command.append("--replay")
            for key, value in (("MASK", mask), ("BATCH_MASK", options["mask"]), ("STRICT", options["strict"])):
                env.pop("LLMCPU_REPLAY_"+key, None)
                if value:
                    env["LLMCPU_REPLAY_"+key] = str(value)
        with subprocess.Popen(command, env=env, stdin=src, stdout=subprocess.PIPE, stderr=log,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as proc:
            try:
                if prefix is not None:
                    prompt = proc.stdout.read(4*prefix)
                    if len(prompt) != 4*prefix:
                        raise ValueError("Incomplete prompt in verification stream")
                    values, rows = read_stream(proc.stdout, steps, on_row)
                    values.update(prefix=prefix, prefix_sha256=hashlib.sha256(prompt).hexdigest())
                else:
                    values, rows = read_stream(proc.stdout, 96 if verify is not None else None, on_row)
                if proc.wait(timeout=60):
                    raise RuntimeError(f"Checker exited with status {proc.returncode}")
            except BaseException:
                if proc.poll() is None:
                    proc.kill()
                proc.wait()
                log.seek(max(0, os.fstat(log.fileno()).st_size - 1800))
                print(log.read().decode(errors="replace"), flush=True)
                raise
        log.seek(0)
        evidence = [line for line in log.read().decode(errors="replace").splitlines() if line.startswith("llmcpu ")]
    if replay is not None:
        if (evidence.count(f"llmcpu replay {prefix} {steps}") != 1 or prompt != raw[:4*prefix] or
                values["input_sha256"] != hashlib.sha256(raw[4*prefix:]).hexdigest()):
            raise RuntimeError("Checker consumed a different token sequence")
        values.update(mask=mask, batch_mask=options["mask"], strict=options["strict"])
    trace = "\n".join(evidence)
    if backend == "stock":
        if " stock" not in trace or "AVX-VNNI" in trace:
            raise RuntimeError("Missing stock CPU dispatch")
    elif "AVX-VNNI" not in trace:
        raise RuntimeError("Missing assembly dispatch")
    if mode in weight_cache.PREPARED and "llmcpu mapped " not in trace:
        raise RuntimeError("Missing mapped weight evidence")
    return dict(engine=engine, weights=mode, threads=threads, batch_threads=options["threads"],
                expert_rows=options["expert_rows"], expert_strip=options["expert_strip"],
                matrix_rows=options["matrix_rows"], batch_min=options["min_tokens"],
                evidence=evidence, **values), rows


def check(name, out):
    model = resolve_model(name)
    path = out / f"{name}.json"
    if path.exists():
        raise FileExistsError(path)
    runs = []
    for engine in ("stock", "cpu", "tuned"):
        record, rows = compute(model, engine)
        if not runs:
            reference = rows
        elif (record["input_sha256"], record["width"]) != (runs[0]["input_sha256"], runs[0]["width"]):
            raise ValueError("Input tokens or vocabulary differ")
        record["different_top_positions"] = [i for i, (x, y) in enumerate(zip(reference, rows)) if x[0] != y[0]]
        record["different_logit_rows"] = [i for i, (x, y) in enumerate(zip(reference, rows)) if x[1] != y[1]]
        print(f"{name} {engine} {record['logits']:,} logits, {len(record['different_logit_rows'])} changed "
              f"rows, {len(record['different_top_positions'])} changed top IDs", flush=True)
        runs.append(record)
    path.write_text(json.dumps(dict(model=model.name, chunks=CHUNKS, runs=runs), indent=2) + "\n", encoding="utf-8")
    return all(not r["different_logit_rows"] for r in runs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", nargs="+", choices=["inkling2", "qwen4", "qwen38"])
    p.add_argument("--out", type=Path, default=ROOT / "local-runs" / time.strftime("logits-%Y%m%d-%H%M%S"))
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--vocab-only", action="store_true", help="Compare tokenizer tables without model weights")
    mode.add_argument("--check-greedy", type=int, metavar="STEPS", help="Compare AVX2 and full sampling in one run")
    p.add_argument("--trials", type=int, default=3, help="Load trials per engine for the vocabulary check")
    args = p.parse_args()
    if args.trials < 1:
        p.error("Use at least one vocabulary trial.")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.check_greedy is not None:
        if not 2 <= args.check_greedy <= 4064:
            p.error("Choose 2 to 4064 greedy comparisons.")
        for name in args.models:
            sampler(name, args.out, args.check_greedy)
        raise SystemExit(0)
    for name in args.models:
        vocabulary(name, args.out, args.trials)
    results = [] if args.vocab_only else [check(name, args.out) for name in args.models]
    if not all(results):
        raise SystemExit("Logits differed. Inspect per-position comparisons in the output directory.")
