"""Check all 456 logit vectors, then time CPU-only prompt and decode throughput.

llama-bench feeds synthetic IDs. Each invocation warms up both workloads before
timing. Median rates within a round are paired across builds in the same round.
Only llmcpu builds participate in the separate full-vocabulary equality check.
"""
import argparse
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
import tempfile

from check_desktop import CHUNKS, read_stream
from local import ROOT, resolve_model
import weight_cache


EXE = ".exe" if os.name == "nt" else ""
# Discard loader diagnostics, including model paths. AVX-512VL is a 256-bit
# encoding here. Its trace alone does not establish a full-width kernel ran.
KERNEL = re.compile(r"llmcpu [a-zA-Z0-9_ -]+ (stock|AVX2-FMA|AVX-VNNI|AVX-512 VNNI)\b")
VL = "llmcpu VNNI encoding AVX-512VL"


def parse_mask(text):
    # b13171 parses at most 128 hex digits. Its Windows thread pool
    # applies only the first processor group's 64 bits.
    mask = int(text, 16)
    bits = 64 if os.name == "nt" else 512
    if mask < 0 or mask.bit_length() > bits:
        raise argparse.ArgumentTypeError(f"This platform supports CPU IDs 0 through {bits-1}")
    return mask


def environment(mode):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LLMCPU_", "GGML_CPU_TILED_MM"))}
    env["LLMCPU_TRACE"] = "1"
    if mode != "native":
        env["LLMCPU_STOCK"] = "1" if mode == "stock" else "0"
    if mode == "avx2":
        env["LLMCPU_VNNI"] = "0"
    if mode in ("vnni256", "avx512"):
        env["LLMCPU_AVX512"] = "256" if mode == "vnni256" else "1"
    return env


def evidence(mode, stderr):
    lines = stderr.decode(errors="replace").splitlines()
    matches = [m for line in lines if (m := KERNEL.match(line))]
    tags = {m[1] for m in matches}
    if mode == "native":
        if any(line.startswith("llmcpu ") for line in lines):
            raise ValueError("Expected an upstream build for the timing-only control")
    elif mode == "avx2":
        # Q6_K and other operators may legitimately stay on stock routines.
        if ("llmcpu Q4_K AVX2-FMA" not in lines or VL in lines or
                tags & {"AVX-VNNI", "AVX-512 VNNI"} or
                any(line in lines for line in ("llmcpu Q4_K stock", "llmcpu Q4_K_batch stock"))):
            raise ValueError("Expected Q4_K AVX2-FMA dispatch without VNNI")
    elif (not tags or (mode == "stock" and tags != {"stock"}) or
          (mode == "vnni256" and "AVX-VNNI" not in tags) or
          ("AVX-512 VNNI" in tags) != (mode == "avx512")):
        raise ValueError(f"Missing or unexpected kernel dispatch for {mode}")
    return sorted({m[0] for m in matches} | ({VL} if VL in lines else set()))


def check_logits(binary, mode, model, threads):
    cmd = [binary, model, str(threads), str(threads)]
    with tempfile.TemporaryFile() as log, subprocess.Popen(
            cmd, env=environment(mode), stdout=subprocess.PIPE, stderr=log) as proc:
        try:
            values, _ = read_stream(proc.stdout)
            if proc.wait(timeout=60):
                raise RuntimeError(f"{mode} checker exited with status {proc.returncode}")
        except BaseException:
            proc.kill()
            raise
        log.seek(0)
        return values, evidence(mode, log.read())


def measure(binary, mode, args):
    cmd = [binary, "-m", args.model, "-t", str(args.threads), "-ngl", "0", "-o", "jsonl",
           "-r", str(args.repeats), "-p", str(args.prompt), "-n", str(args.generate)]
    if args.mask:
        cmd += ["-C", hex(args.mask), "--cpu-strict", "1"]
    run = subprocess.run(cmd, env=environment(mode), capture_output=True, check=True)
    if args.mask and b"failed to set affinity mask" in run.stderr:
        raise ValueError("llama-bench could not apply the selected CPU mask")
    evidence(mode, run.stderr)
    rows = [json.loads(line) for line in run.stdout.splitlines()]
    if len(rows) != 2:
        raise ValueError("Expected exactly one prompt and one generation result")
    result = {}
    for name, row, p, n in (("prompt", rows[0], args.prompt, 0), ("decode", rows[1], 0, args.generate)):
        expected = dict(n_prompt=p, n_gen=n, n_depth=0, n_gpu_layers=0, n_threads=args.threads,
                        cpu_mask=hex(args.mask), cpu_strict=bool(args.mask), backends="CPU",
                        model_filename=str(args.model))
        if any(row.get(k) != v for k, v in expected.items()):
            raise ValueError(f"Wrong model, CPU settings or workload for {mode} {name}")
        samples = row.get("samples_ns")
        if (not isinstance(samples, list) or len(samples) != args.repeats or
                not all(type(t) is int and t > 0 for t in samples)):
            raise ValueError(f"Invalid {mode} {name} timing samples")
        result[name] = samples
    return result


def summarize(rounds, workload, tokens):
    rates = {mode: [median(tokens * 1e9 / ns for ns in sample[mode][workload]) for sample in rounds]
             for mode in rounds[0]}
    summary = dict(median_tokens_s={k: round(median(v), 3) for k, v in rates.items()})
    for mode in ("avx512", "avx2"):
        if mode in rates:
            summary[f"median_paired_{mode}_over"] = {
                k: round(median(a / b for a, b in zip(rates[mode], v)), 4)
                for k, v in rates.items() if k != mode}
    return summary


def benchmark(args):
    modes = {"stock": args.bin_dir}
    if args.only_avx2 or args.include_avx2:
        modes["avx2"] = args.bin_dir
    if not args.only_avx2:
        modes.update(vnni256=args.bin_dir, avx512=args.bin_dir)
    if args.base_dir:
        modes["base"] = args.base_dir
    if args.native_dir:
        modes["native"] = args.native_dir
    probe = args.bin_dir / ("check-kquants" + EXE)
    # A concurrent rebuild must not silently mix two versions in one report.
    tools = {"probe": probe}
    for label, folder in (("current", args.bin_dir), ("base", args.base_dir), ("native", args.native_dir)):
        if folder:
            tools[label + "_bench"] = folder / ("llama-bench" + EXE)
            if label != "native":
                tools[label + "_checker"] = folder / ("check-desktop-logits" + EXE)
    identities = {p: weight_cache.identity(p) for p in tools.values()}
    env = environment("avx2" if args.only_avx2 else "avx512")
    flags = json.loads(subprocess.check_output([probe, "--features"], env=env))
    if "avx2" in modes and flags.get("AVX2") != 1:
        raise ValueError("This CPU must support AVX2")
    if "avx512" in modes and flags.get("VNNI_512") != 1:
        raise ValueError("AVX-512 VNNI is unavailable. Use --only-avx2 with a Q4_K model.")
    features = {name: int(flags[name]) for name in ("AVX2", "AVX_VNNI", "VNNI_VL", "VNNI_512")}
    binaries = {name: weight_cache.sha256(p) for name, p in tools.items()}
    sources = weight_cache.sources(args.model)
    shards = [dict(bytes=p.stat().st_size, sha256=weight_cache.sha256(p))
              for p in weight_cache.shards(args.model)]

    traces = {}
    for mode, folder in modes.items():
        if mode == "native":
            continue
        values, traces[mode] = check_logits(folder / ("check-desktop-logits" + EXE), mode,
                                             args.model, args.threads)
        if mode == "stock":
            reference = values
        elif values != reference:
            raise ValueError(f"{mode} inputs, top IDs or logits differ from stock")
        print(f"{mode} checked {values['logits']:,} logits", file=sys.stderr, flush=True)

    order = list(modes)
    rounds = []
    for i in range(args.rounds or len(order)):
        print(f"Round {i+1}  {' '.join(order)}", file=sys.stderr, flush=True)
        rounds.append({k: measure(modes[k] / ("llama-bench" + EXE), k, args) for k in order})
        order = order[1:] + order[:1]
    if weight_cache.sources(args.model) != sources:
        raise ValueError("The model changed during benchmarking")
    if any(weight_cache.identity(p) != before for p, before in identities.items()):
        raise ValueError("The executables changed during benchmarking")
    return dict(shards=shards, binaries_sha256=binaries, features=features, threads=args.threads,
                benchmark_mask=hex(args.mask),
                gpu_layers=0, warmup=True, prompt_tokens=args.prompt, decode_tokens=args.generate,
                repeats=args.repeats, parity=dict(chunks=CHUNKS, matching=list(traces), evidence=traces,
                                                 **reference),
                timing_only=["native"] if args.native_dir else [],
                prompt=summarize(rounds, "prompt", args.prompt),
                decode=summarize(rounds, "decode", args.generate), rounds_ns=rounds)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=resolve_model)
    p.add_argument("--bin-dir", type=Path, default=ROOT / "build" / ("desktop" if EXE else "linux") / "bin")
    p.add_argument("--base-dir", type=Path, help="Pre-change llmcpu binaries for parity and timing")
    p.add_argument("--native-dir", type=Path, help="Upstream native llama-bench, timing only")
    isa = p.add_mutually_exclusive_group()
    isa.add_argument("--include-avx2", action="store_true", help="Also test Q4_K AVX2 with VNNI disabled")
    isa.add_argument("--only-avx2", action="store_true", help="Compare Q4_K AVX2 with stock, skipping VNNI modes")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--mask", type=parse_mask, default=0,
                   help="Pin llama-bench workers to this hexadecimal CPU mask")
    p.add_argument("--prompt", type=int, default=128)
    p.add_argument("--generate", type=int, default=32)
    p.add_argument("--rounds", type=int, help="Number of rotations, defaults to one round per build or mode")
    p.add_argument("--repeats", type=int, default=1, help="Measured repetitions per invocation after warmup")
    p.add_argument("--out", type=Path, help="Write a new JSON file instead of printing to stdout")
    args = p.parse_args()
    if (not 1 <= args.threads <= 256 or min(args.prompt, args.generate, args.repeats) < 1 or
            (args.rounds is not None and args.rounds < 1)):
        p.error("Use 1 to 256 threads and positive token and trial counts")
    if args.mask and args.mask.bit_count() != args.threads:
        p.error("Select one logical CPU per thread in --mask")
    if args.out and args.out.exists():
        p.error("Choose a new output path")
    data = benchmark(args)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
            f.write("\n")
        print(json.dumps({k: data[k] for k in ("prompt", "decode")}, indent=2))
    else:
        print(json.dumps(data, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        sys.exit(str(exc))
