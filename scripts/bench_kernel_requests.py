"""Time uncached text completions from a warm CPU server with paired kernel controls."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from unittest.mock import patch

import local
import weight_cache
from bench_avx512 import Q40_NO_PROMPT, Q40_VL, Q50_NO_PROMPT, Q50_VL, VL, evidence as kernel_evidence, parse_mask
from bench_desktop import delivered, digest, workload
from bench_layouts import order

WARM = "32"
CTX = 4096
TILE = "llmcpu Q8_0 16-token prompt AVX-512 VNNI"
ROWS = "llmcpu Q8_0 rows AVX-512 VNNI"
Q5_ROW = "llmcpu Q5_K raw GEMV AVX-512 VNNI"
Q5_STOCK = "llmcpu Q5_K raw stock"
Q8_ONE = "llmcpu Q8_0 GEMV AVX2-FMA"
Q8_PROMPT = "llmcpu Q8_0 prompt AVX2-FMA"
Q40 = {"q40-avx2": "avx2", "q40-vnni256": "vnni256"}
Q50 = {"q50-avx2": "avx2", "q50-vnni256": "vnni256"}
NARROW = {**Q40, **Q50}
MIN_PROMPT = {"q8-tile16": 16, "q8-avx2": 4, "q5": 8, **dict.fromkeys(NARROW, 8)}


def settings(kernel, mode):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LLMCPU_", "GGML_"))}
    if kernel in NARROW:
        if NARROW[kernel] == "avx2":
            env["LLMCPU_VNNI"] = "0"
        else:
            env["LLMCPU_AVX512"] = "256"
        if mode == "off":
            env["LLMCPU_Q50_PROMPT_256" if kernel in Q50 else "LLMCPU_Q40_PROMPT_256"] = "0"
    elif kernel == "q8-avx2":
        env["LLMCPU_VNNI"] = "0"
        if mode == "off":
            env.update(LLMCPU_Q8_ONE_AVX2="0", LLMCPU_Q8_PROMPT_AVX2="0")
    else:
        env["LLMCPU_AVX512"] = "1"
        if mode == "off":
            if kernel == "q5":
                env.update(LLMCPU_RAW_Q5="0", LLMCPU_FOLD5="0")
            else:
                env["LLMCPU_NO_Q8_TILE16"] = "1"
    return env


def narrow_features(probe):
    # With both encodings available, regular products prefer VEX but
    # the 3x8 tile still uses EVEX registers. Probe without a width cap.
    env = settings("q40-vnni256", "new")
    env["LLMCPU_AVX512"] = "1"
    flags = json.loads(subprocess.check_output([probe, "--features"], env=env))
    keys = ("AVX2", "AVX_VNNI", "VNNI_VL", "VNNI_512")
    if tuple(flags.get(k) for k in keys) not in ((1, 1, 0, 0), (1, 0, 1, 1), (1, 1, 0, 1)):
        raise ValueError("Expected 256-bit VNNI support. Select the corresponding AVX2 kernel instead.")
    return {k: flags[k] for k in keys}


def narrow_dispatch(kernel, mode, lines, lengths, features):
    five = kernel in Q50
    block = "Q5_0" if five else "Q4_0"
    if not lengths or max(lengths) < 8:
        raise ValueError(f"Include a timed prompt of at least eight tokens for mapped {block}")
    isa = NARROW[kernel]
    if isa == "vnni256" and (not features or bool(features["VNNI_VL"]) != (VL in lines)):
        raise ValueError("Missing or inconsistent VNNI encoding evidence")
    arm = isa if mode == "new" else isa + (Q50_NO_PROMPT if five else Q40_NO_PROMPT)
    vl = isa == "vnni256" and bool(features["VNNI_512"])
    if five and isa == "vnni256" and not vl:
        raise ValueError("Q5_0 VNNI defaults require AVX-512VL. Use q50-avx2.")
    products = kernel_evidence(arm, "\n".join(lines).encode(), no_repack=True, compare_block=block,
                               prompt=max(lengths), q40_vl=vl, q50_prompt=five)
    # A short prompt or a 3–7-column remainder also needs the ordinary
    # strip. A separate microbatch of fewer than eight tokens is ineligible.
    strip = any(8 <= n % 64 < 16 or (n % 512 >= 8 and n % 8 >= 3) for n in lengths)
    if vl and mode == "new" and strip and f"llmcpu {block} raw prompt AVX-VNNI" not in products:
        raise ValueError(f"Missing {block} strip for a short prompt or tail")
    tile = Q50_VL if five else Q40_VL
    return sorted(s for s in products if s in (VL, tile) or s.startswith(f"llmcpu {block} raw "))


def dispatch(kernel, mode, lines, *, lengths=(), features=None):
    if kernel in NARROW:
        return narrow_dispatch(kernel, mode, lines, lengths, features)
    active = mode == "new"
    seen = set(lines)
    if kernel == "q8-avx2":
        events = seen & {Q8_ONE, Q8_PROMPT, "llmcpu Q8_0 stock"}
        valid = (events & {Q8_ONE, Q8_PROMPT} == ({Q8_ONE, Q8_PROMPT} if active else set())
                 and (active or "llmcpu Q8_0 stock" in events)
                 and not any("VNNI" in s or "AVX-512" in s for s in seen))
    elif kernel == "q5":
        # Use the actual product traces. The feature probe alone can
        # succeed even when the matrix shape requires a fallback.
        events = {s for s in seen if s == Q5_STOCK or s.startswith((
            "llmcpu Q5_K raw GEMV ", "llmcpu Q5_K raw dot ", "llmcpu Q5_K tiled ",
            "llmcpu Q5_K routed tiled "))}
        valid = (Q5_ROW in events and any(s.startswith("llmcpu Q5_K tiled AVX-512 VNNI ")
                                         for s in events)) if active else events == {Q5_STOCK}
    else:
        events = seen & {TILE, ROWS}
        valid = (TILE in events) == active and ROWS in events
    if not valid:
        raise ValueError(f"Missing or unexpected {kernel} dispatch in {mode}")
    return sorted(events)


def request(client, case, count, answers, trace=None):
    text, ids = workload(client, case)
    if len(ids) + count > CTX:
        raise ValueError("Prompt and generation exceed the test context")
    result = local.measure(client, text, count, expected=len(ids))
    sign = dict(inputs=len(ids), outputs=count, input_sha256=digest(ids),
                output_sha256=digest(result["tokens"]),
                text_sha256=hashlib.sha256(result["text"].encode()).hexdigest())
    if answers.setdefault(case, sign) != sign:
        raise ValueError(f"Input IDs or completion changed for {case}")
    row = {k: result[k] for k in ("wall_s", "ttft_s", "visible_s", "itl_p95_ms", "itl_max_ms")}
    timing = result["timings"]
    if trace is not None:
        if (timing.get("cache_n") or timing.get("draft_n_accepted") or timing.get("prompt_n") != len(ids)
                or timing.get("predicted_n") != count or len(result["tokens"]) != count):
            raise ValueError(f"Invalid uncached prompt stream for {case}")
        trace.append(dict(case=case, timings=timing))
    row.update(prompt_ms=timing["prompt_ms"], decode_tps=timing["predicted_per_second"])
    if (not 0 < row["ttft_s"] <= row["wall_s"] or timing.get("draft_n") or
            not all(math.isfinite(row[k]) and row[k] > 0 for k in ("wall_s", "prompt_ms", "decode_tps"))):
        raise ValueError("Unexpected speculative or invalid measurement")
    return row


def summarize(trials, cases):
    result = {}
    for case in cases:
        result[case] = {}
        for field in ("ttft_s", "wall_s", "prompt_ms"):
            times = {k: [r[k]["times"][case][field] for r in trials] for k in trials[0]}
            ratios = {k: [a/b for a, b in zip(v, times["new"])] for k, v in times.items() if k != "new"}
            result[case][field] = dict(medians={k: median(v) for k, v in times.items()},
                                       paired_vs={k: median(v) for k, v in ratios.items()},
                                       wins={k: sum(r > 1 for r in v) for k, v in ratios.items()})
    return result


def run(args):
    if len(weight_cache.shards(args.model)) != 1:
        raise ValueError("Use a single-file GGUF")
    binaries = {}
    if args.previous:
        binaries["previous"] = (args.previous / local.EXE).resolve()
    binaries.update(off=(args.current / local.EXE).resolve(), new=(args.current / local.EXE).resolve())
    files = dict(binaries, model=args.model)
    narrow = args.kernel in NARROW
    if narrow and int(args.warmup) >= 8:
        raise ValueError("Keep the untimed warm-up shorter than eight tokens")
    if NARROW.get(args.kernel) == "vnni256":
        files["probe"] = (args.current / "check-kquants").resolve()
    before = {k: weight_cache.identity(v) for k, v in files.items()}
    hashes = {k: weight_cache.sha256(v) for k, v in files.items()}
    features = narrow_features(files["probe"]) if "probe" in files else None
    answers, evidence, trials = {}, {}, []
    mask = hex(args.mask)
    minimum = MIN_PROMPT[args.kernel]
    for i in range(args.rounds):
        sample = {}
        for mode in order(list(binaries), i):
            env = settings(args.kernel, mode)
            times = {}
            trace = [] if narrow else None
            with (patch.dict(os.environ, env, clear=True),
                  patch.object(local, "runtime", return_value=binaries[mode]),
                  local.running(args.model, "cpu", args.threads, CTX, mask=mask, batch_threads=args.threads,
                                batch_mask=mask, weights="mapped", bench=True, record_ids=narrow) as client):
                if client.weights != "mapped" or not client.checkpoints_disabled:
                    raise ValueError("Expected original GGUF weights and no checkpoints")
                request(client, args.warmup, 4, answers, trace)
                if narrow and answers[args.warmup]["inputs"] >= minimum:
                    raise ValueError("The untimed warm-up can trigger prompt kernels")
                for case in (order(args.inputs, i) if len(args.inputs) > 1 else args.inputs):
                    times[case] = request(client, case, args.steps, answers, trace)
            # One-shot kernel markers can come from warm-up. Establish
            # prompt eligibility separately for the actual measured cases.
            eligible = [k for k in args.inputs if answers[k]["inputs"] >= minimum]
            if not eligible and args.kernel == "q8-tile16":
                raise ValueError(f"Include a timed prompt of at least {minimum} tokens for {args.kernel}")
            lines = client.evidence
            if narrow:
                lines = delivered(dict(trials=trace), lines, 0)
                for r in trace:
                    if r["output_sha256"] != answers[r["case"]]["output_sha256"]:
                        raise ValueError("Delivered token IDs differ from the completion stream")
            events = dispatch(args.kernel, mode, lines, lengths=[answers[k]["inputs"] for k in args.inputs],
                              features=features)
            if evidence.setdefault(mode, events) != events:
                raise ValueError(f"Dispatch changed for {mode}")
            sample[mode] = dict(setup_s=client.setup, times=times)
            print(i+1, mode, " ".join(f"{k}={v['ttft_s']:.3f}s" for k, v in times.items()), flush=True)
        trials.append(sample)
    if any(before[k] != weight_cache.identity(v) for k, v in files.items()):
        raise ValueError("Model or executable changed during measurement")
    extra = dict(delivery_checked=True) if narrow else {}
    if features:
        extra["features"] = features
    return dict(kernel=args.kernel, threads=args.threads, mask=mask, weights="mapped", gpu_layers=0, **extra,
                sha256=hashes, ctx=CTX, steps=args.steps, cases=args.inputs, warmup=args.warmup, answers=answers,
                evidence_scope="server including warm-up", prompt_min_tokens=minimum, prompt_eligible=eligible,
                evidence=evidence, summary=summarize(trials, args.inputs), rounds=trials)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=local.resolve_model, default="qwen3-0.6b")
    p.add_argument("--kernel", choices=tuple(MIN_PROMPT), default="q8-tile16",
                   help="Q4_0 and Q5_0 toggle only mapped prompts. VNNI modes need matching check-kquants.")
    p.add_argument("--current", type=Path, default=local.ROOT / "build/linux/bin")
    p.add_argument("--previous", type=Path, help="Optional earlier Q8_0 server directory without 16-token tiles")
    p.add_argument("--inputs", nargs="+", default=["64", "256", "509", "2048", "code"])
    p.add_argument("--warmup", help="Separate untimed input length (Q4_0 and Q5_0 1–7, default 4, otherwise 32)")
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--mask", type=parse_mask, default=0x15)
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    if args.warmup is None:
        args.warmup = "4" if args.kernel in NARROW else WARM
    if (args.out.exists() or args.rounds < 1 or not 2 <= args.steps < CTX or args.mask.bit_count() != args.threads
            or args.threads < 1 or args.warmup in args.inputs or len(set(args.inputs)) != len(args.inputs)):
        p.error("Use a fresh file, distinct inputs excluding the warm-up, and one CPU per worker")
    if not args.warmup.isdecimal() or not 1 <= int(args.warmup) <= CTX-4:
        p.error("Use a positive warm-up length with room for four generated tokens")
    if any(k not in ("code", "copy", "edit", "series") and
           (not k.isdecimal() or not 1 <= int(k) <= CTX-args.steps) for k in args.inputs):
        p.error("Use prompt lengths within the context or code, copy, edit or series")
    if args.previous and args.kernel != "q8-tile16":
        p.error("--previous is for the Q8_0 16-token comparison")
    if sys.platform != "linux" or sum(1 << i for i in os.sched_getaffinity(0)) != args.mask:
        p.error("Run on Linux with taskset selecting the same CPUs as --mask")
    report = run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
