"""Compare ordered Q4_K verification in repacked AVX2 or mapped AVX-512 mode.

Each graph processes the same 32 singleton or batched input IDs after a
41-token prefix. Timers exclude the prefix, loading and score hashing.
"""
import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
from statistics import median

import bench_avx512 as bench
from check_desktop import read_stream

prefix, steps = 41, 32
widths = (2, 4, 8)


def trial(checker, model, threads, width, grouped, mapped=False):
    mode = "avx512" if mapped else "avx2"
    env = bench.environment(mode)
    env.update(LLMCPU_CHECK_TIME="1", LLMCPU_STABLE="15")
    if mapped:
        # Change only the raw Q4_K kernels. Q6_K and other operators
        # retain exactly the same dispatch in both arms.
        env.update(LLMCPU_CHECK_ROW_MAJOR="1", LLMCPU_RAW_Q4=str(int(grouped)))
    elif not grouped:
        env["LLMCPU_NO_PAIRS"] = "1"
    cmd = [checker, model, str(threads), str(threads), str(width), str(prefix), str(steps)]
    proc = subprocess.run(cmd, env=env, capture_output=True, check=True)
    evidence = bench.evidence(mode, proc.stderr)
    lines = proc.stderr.decode(errors="replace").splitlines()
    if mapped:
        raw = {line for line in evidence if line.startswith("llmcpu Q4_K ") and line.endswith(" AVX-512 VNNI")}
        expected = "llmcpu Q4_K raw GEMV AVX-512 VNNI" if width==1 else "llmcpu Q4_K rows AVX-512 VNNI"
        if ("llmcpu checker repack disabled" not in lines or
                (grouped and expected not in raw) or
                (not grouped and (raw or "llmcpu Q4_K raw stock" not in evidence))):
            raise ValueError("Wrong mapped Q4_K dispatch")
    elif ("llmcpu Q4_K routed AVX2-FMA" in evidence) != grouped:
        raise ValueError("Unexpected routed dispatch")
    if width > 1 and "llmcpu verification order 15" not in lines:
        raise ValueError("Missing verification order")
    micros = []
    for line in lines:
        if line.startswith("llmcpu verification group "):
            pos, count, us = line.split()[3:]
            if (int(pos) != prefix+width*len(micros) or int(count) != width
                    or not math.isfinite(float(us)) or float(us) <= 0):
                raise ValueError("Wrong verification positions or timing")
            micros.append(float(us))
    if len(micros)*width != steps:
        raise ValueError("Incomplete continuation")
    data = io.BytesIO(proc.stdout)
    saved = data.read(4*prefix)
    output, _ = read_stream(data, steps)
    output["prefix_sha256"] = hashlib.sha256(saved).hexdigest()
    return output, micros, evidence


def run(model, checker, threads, rounds, mapped=False):
    if len(bench.weight_cache.shards(model)) != 1:
        raise ValueError("Supply a single-file Q4_K model")
    before = {p: bench.weight_cache.identity(p) for p in (model, checker)}
    control, _ = bench.check_logits(checker, "stock", model, threads, mapped)
    optimized, trace = bench.check_logits(checker, "avx512" if mapped else "avx2", model, threads, mapped)
    if control != optimized:
        raise ValueError("Full scores changed")
    baseline, _, _ = trial(checker, model, threads, 1, False, mapped)
    sizes = (1, *widths) if mapped else widths
    trials, traces = [], {}
    for i in range(rounds):
        batch = {}
        start = i % len(sizes)
        for width in sizes[start:]+sizes[:start]:
            result = batch[width] = {}
            # Rotate width order and alternate the two arms independently.
            # With four widths a position-based flip would cancel the rotation.
            for grouped in ((True, False) if (i+sizes.index(width))%2 else (False, True)):
                scores, times, proof = trial(checker, model, threads, width, grouped, mapped)
                if scores != baseline:
                    raise ValueError("Ordered verification changed the score stream")
                label = "grouped" if grouped else "separate"
                result[label] = times
                traces[label] = sorted(set(proof) | set(traces.get(label, [])))
        trials.append(batch)
        print(model.name, i+1, flush=True)
    rates = {w: median(sum(t[w]["separate"])/sum(t[w]["grouped"]) for t in trials) for w in sizes}
    if any(bench.weight_cache.identity(p) != ident for p, ident in before.items()):
        raise ValueError("The model or logit checker changed")
    return dict(model_sha256=bench.weight_cache.sha256(model), threads=threads, mapped_avx512=mapped,
                affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                prefix=prefix, steps=steps, checker_sha256=bench.weight_cache.sha256(checker),
                full_check=control, evidence=trace, continuation=baseline, verification_evidence=traces,
                paired_speedup=rates, trials_us=trials)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=bench.resolve_model)
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--mapped-avx512", action="store_true",
                   help="Compare original GGUF Q4_K dots with the AVX-512 raw kernels, including singletons")
    p.add_argument("--bin-dir", type=Path, default=bench.ROOT / "build" / ("desktop" if bench.EXE else "linux") / "bin")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if not 1 <= args.threads <= 256 or args.rounds < 1 or args.out.exists():
        p.error("Select 1 to 256 workers, positive rounds and a new output path")
    obj = run(args.model, args.bin_dir / ("check-desktop-logits" + bench.EXE),
              args.threads, args.rounds, args.mapped_avx512)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")
    print(obj["paired_speedup"])


if __name__ == "__main__":
    main()
