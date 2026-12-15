"""Compare mapped and repack-enabled GGUF requests on Linux with AVX-512 VNNI.

Each layout must match its own b13171 reference. Differences across layouts
are reported. CPU timings include fresh and repeated uncached requests.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import sys
import time
from unittest.mock import patch

import bench_avx512 as isa
from bench_desktop import delivered, digest, workload
from bench_layouts import order
from bench_reads import probe
from bench_startup import process_counters
import fetch_desktop
import local
import weight_cache

# The published SmolLM2 Q4_K_M contains 166 Q5_0 and 16 Q4_K matrices.
# Its Q4_K subset is eligible for repacking. Q8_0 and Q5_K are controls.
MODELS = {"smollm2-135m-q4-0": "Q4_0", "qwen2.5-1.5b-q4-0": "Q4_0", "smollm2-135m": "Q5_0",
          "qwen2.5-1.5b": "Q4_K", "qwen3-0.6b": "Q8_0", "danube3-0.5b-q5": "Q5_K", "qwen2.5-1.5b-q5": "Q5_K"}
LAYOUTS = ["repack", "mapped"]
REQUESTS = {"first": "code", "repeat": "code", "long": "256"}
CTX = 4096
WIDE = " AVX-512 VNNI"


def require(ok, why):
    if not ok:
        raise ValueError(why)


def allocated(kind, layout):
    return layout == "repack" and kind not in ("Q8_0", "Q5_K")


def environment():
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LLMCPU_", "GGML_", "LLAMA_ARG_"))}
    env.update(LLMCPU_STOCK="0", LLMCPU_TRACE="1")
    return env


def allocations(lines, kind, layout):
    """b13171 reports actual CPU buffers rounded to hundredths of a MiB."""
    pairs = re.findall(r"\b(CPU\w*)\s+model buffer size\s*=\s*([0-9]+\.[0-9]+) MiB", "\n".join(lines))
    require(pairs, "Missing CPU buffer evidence")
    buffers = sorted(float(v) for k, v in pairs if k == "CPU_REPACK")
    require(bool(buffers) == allocated(kind, layout) and all(v > 0 for v in buffers),
            f"Unexpected {layout} CPU_REPACK allocation")
    return buffers


def products(lines, kind, layout, checking):
    """Repacking changes the eligible products. Keep the Q5_0 subset check in both arms."""
    packed = allocated(kind, layout)
    trace = isa.evidence("avx512", "\n".join(lines).encode(), no_repack=layout == "mapped",
                         compare_q5=kind == "Q5_K", require_q4=kind == "Q4_K",
                         compare_block=kind if kind == "Q5_0" or (kind == "Q4_0" and not packed) else None,
                         checking=checking, prompt=256)
    if kind == "Q4_0" and packed:
        require(not any(s.startswith("llmcpu Q4_0 raw ") for s in trace), "Unexpected original Q4_0 rows")
    if kind == "Q8_0":
        require(all("llmcpu Q8_0 " + op + WIDE in trace for op in ("rows", "16-token prompt")), "Missing Q8 products")
    if kind in ("Q4_K", "Q5_0"):
        op = "GEMV" if packed else "raw GEMV"
        require("llmcpu Q4_K " + op + WIDE in trace, "Wrong Q4_K layout")
    return dict(products=trace)


def parity(args, tools):
    result = {}
    for layout in LAYOUTS:
        runs = {}
        for mode in ("upstream", "stock", "cpu"):
            env = environment()
            if mode == "upstream":
                del env["LLMCPU_STOCK"]
            if mode == "stock":
                env["LLMCPU_STOCK"] = "1"
            if layout == "mapped":
                env.update(LLMCPU_CHECK_ROW_MAJOR="1", LLMCPU_DEMAND="1")
            checker = tools["reference" if mode == "upstream" else "checker"]
            scores, lines = probe(checker, args.model, args.threads, None, env, mode)
            require(("llmcpu checker repack disabled" in lines) == (layout == "mapped"), "Wrong checker options")
            buffers = allocations(lines, args.kind, layout)
            if mode == "cpu":
                proof = products(lines, args.kind, layout, True)
            else:
                proof = dict(products=isa.evidence(mode, "\n".join(lines).encode()))
            if mode != "upstream":
                require(scores == runs["upstream"]["scores"], f"{layout} {mode} scores differ from b13171")
                require(buffers == runs["upstream"]["repack_mib"], f"{layout} {mode} allocation differs")
            runs[mode] = dict(scores=scores, repack_mib=buffers, **proof)
            print(layout, mode, scores["logits"], "scores", flush=True)
        result[layout] = runs
    # Compare the two upstream layouts only after each passed its own controls.
    a, b = (result[k]["upstream"]["scores"] for k in LAYOUTS)
    require(all(a[k] == b[k] for k in ("positions", "width", "input_sha256")), "Different checker inputs")
    return dict(chunks=isa.CHUNKS, layouts=result, equal_logits=a["logits_sha256"] == b["logits_sha256"],
                equal_top_ids=a["top_sha256"] == b["top_sha256"])


def server(args, weights, record=True):
    return local.running(args.model, "cpu", args.threads, CTX, mask=args.mask, batch_threads=args.threads,
                         batch_mask=args.mask, weights=weights, bench=True, record_ids=record, extra=("-lv", "4"))


def rss(client):
    value = process_counters(client.pid)["working_mib"]
    require(value and value > 0, "Missing process RSS")
    return value


def trial(args, layout, prompts, answers):
    row, trace = {}, []
    with server(args, args.requested[layout]) as c:
        require(c.weights == layout and c.checkpoints_disabled and c.batch["threads"] == args.threads and
                c.batch["mask"] == args.mask and c.batch["min_tokens"] == 2 and not c.batch["strict"],
                "Layout, worker pool or cache setting changed")
        row["setup_s"] = c.setup
        for phase, case in REQUESTS.items():
            text, ids = prompts[case]
            start = time.perf_counter() - c.started
            result = local.measure(c, text, args.steps, expected=len(ids))
            end = time.perf_counter() - c.started
            t, tokens = result["timings"], result["tokens"]
            require(not t.get("cache_n") and not t.get("draft_n") and t["predicted_n"] == len(tokens) == args.steps
                    and t["prompt_n"] == len(ids) and 0 < result["ttft_s"] <= result["wall_s"] < math.inf and
                    all(0 < t[k] < math.inf for k in ("prompt_ms", "predicted_ms")), "Invalid completion")
            sign = (tokens, hashlib.sha256(result["text"].encode()).hexdigest())
            require(answers.setdefault(case, sign) == sign, f"{layout} {case} output changed between requests")
            trace.append(dict(case=phase, timings=t))
            row[phase] = dict(wall_s=result["wall_s"], ttft_s=result["ttft_s"], prompt_ms=t["prompt_ms"],
                              decode_ms=t["predicted_ms"], output_sha256=digest(tokens))
            if phase == "first":
                row["launch"] = dict(wall_s=end, ttft_s=start + result["ttft_s"])
                row["first_rss_mib"] = rss(c)
        row["warm_rss_mib"] = rss(c)
        # No tokenize endpoint, calibration or inference precedes the first timed request.
        for text, ids in prompts.values():
            require(c.json("/tokenize", dict(content=text, add_special=True))["tokens"] == ids, "Changed input IDs")
    lines = delivered(dict(trials=trace), c.evidence, 0)
    for r in trace:
        require(row[r["case"]]["output_sha256"] == r["output_sha256"], "Delivery differs from stream")
    proof = products(lines, args.kind, layout, False)
    proof["repack_mib"] = allocations(lines, args.kind, layout)
    return row, proof


def summarize(rounds):
    """Compare each time or RSS value within its own alternating launch pair."""
    def stat(get):
        values = {k: [get(r[k]) for r in rounds] for k in LAYOUTS}
        ratios = [a / b for a, b in zip(values["repack"], values["mapped"])]
        return dict(median={k: median(v) for k, v in values.items()}, paired_repack_over_mapped=median(ratios),
                    mapped_lower=sum(x > 1 for x in ratios))
    return {**{k: stat(lambda r: r[k]) for k in ("setup_s", "first_rss_mib", "warm_rss_mib")},
            **{s: {k: stat(lambda r: r[s][k]) for k in rounds[0]["mapped"][s] if k != "output_sha256"}
               for s in ("launch", *REQUESTS)}}


def run(args):
    args.kind = MODELS[args.alias]
    args.model = local.resolve_model(args.alias)
    tools = dict(checker=args.bin_dir / "check-desktop-logits",
                 reference=args.reference_dir / "check-desktop-logits", model=args.model)
    if not args.scores_only:
        tools["server"] = args.bin_dir / local.EXE
    before = {k: weight_cache.identity(p) for k, p in tools.items()}
    hashes = {k: weight_cache.sha256(p) for k, p in tools.items()}
    require(hashes["model"] in fetch_desktop.PACKAGES[args.alias][2].values() and
            before["model"]["bytes"] == fetch_desktop.SINGLE_FILE_BYTES[args.alias], "Unexpected GGUF")
    require(hashes["checker"] != hashes["reference"], "Need an independent checker")
    auto = weight_cache.options(args.model, "cpu", "auto", {})[0]
    # An existing prepared cache can select a third layout. Explicitly compare
    # the two requested settings and record whether either represents auto.
    args.requested = {k: "auto" if k == auto else k for k in LAYOUTS}
    checks = parity(args, tools)
    report = dict(model=args.alias, sha256=hashes, threads=args.threads, mask=args.mask, gpu_layers=0,
                  auto_resolves_to=auto, requested=args.requested, parity=checks)
    if not args.scores_only:
        answers = {k: {} for k in LAYOUTS}
        rounds, evidence = [], {}
        with patch.dict(os.environ, environment(), clear=True), patch.object(
                local, "runtime", return_value=tools["server"]):
            # One separate process builds both exact text prompts outside all timers.
            with server(args, "mapped", False) as c:
                prompts = {k: workload(c, k) for k in dict.fromkeys(REQUESTS.values())}
            for i in range(args.rounds):
                sample = {}
                for mode in order(LAYOUTS, i):
                    row, proof = trial(args, mode, prompts, answers[mode])
                    require(proof["repack_mib"] == checks["layouts"][mode]["cpu"]["repack_mib"],
                            "Checker and server repack sizes differ")
                    require(evidence.setdefault(mode, proof) == proof, "Server dispatch changed")
                    sample[mode] = row
                    print(i + 1, mode, round(row["launch"]["wall_s"], 3), round(row["repeat"]["wall_s"], 3), flush=True)
                rounds.append(sample)
        comparisons = {}
        for case, (_, ids) in prompts.items():
            (a, ta), (b, tb) = (answers[k][case] for k in LAYOUTS)
            different = [i for i in range(args.steps) if a[i] != b[i]]
            comparisons[case] = dict(
                inputs=len(ids), input_sha256=digest(ids), equal_text=ta == tb,
                equal_ids=not different, first_difference_zero_based=different[0] if different else None,
                differing_ids=len(different), text_sha256={"repack": ta, "mapped": tb},
                output_sha256={k: digest(answers[k][case][0]) for k in LAYOUTS})
        report.update(ctx=CTX, steps=args.steps, requests=REQUESTS, prompts=comparisons,
                      scope="Fresh servers after hashing and parity. Filesystem cache intact. Greedy direct requests, no prefix reuse.",
                      evidence=evidence, summary=summarize(rounds), rounds=rounds)
    require(before == {k: weight_cache.identity(p) for k, p in tools.items()}, "Binary or model changed")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("alias", choices=MODELS)
    p.add_argument("--bin-dir", type=Path, default=local.ROOT / "build/linux/bin")
    p.add_argument("--reference-dir", type=Path, default=local.ROOT / "build/upstream/bin")
    p.add_argument("--mask", type=isa.parse_mask, default=0x15, help="Hexadecimal mask matching taskset")
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--rounds", type=int, default=6, help="Even number of alternating launch pairs")
    p.add_argument("--steps", type=int, default=16, help="Fixed output length, ignoring EOS")
    p.add_argument("--scores-only", action="store_true", help="Compare all 456 score vectors without starting a server")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if (sys.platform != "linux" or args.out.exists() or not 2 <= args.steps <= 256
            or args.rounds < 2 or args.rounds % 2):
        p.error("Use Linux, a fresh report, 2–256 steps and an even number of paired rounds")
    if (not 1 <= args.threads <= 256 or args.mask.bit_count() != args.threads
            or sum(1 << i for i in os.sched_getaffinity(0)) != args.mask):
        p.error("Use taskset to match --mask and one CPU per worker")
    args.mask = hex(args.mask)
    data = run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
