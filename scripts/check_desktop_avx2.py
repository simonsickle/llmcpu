"""Compare generated token IDs with the isolated AVX2-only CPU build."""
import argparse
import json
from pathlib import Path
import re
import time
from unittest.mock import patch

import bench_desktop as bench
import local
import weight_cache


CASES = {"32": 64, "code": 96, "copy": 48, "edit": 112}


def dispatch(lines):
    if any("AVX-VNNI" in line or "AVX-512" in line for line in lines):
        raise ValueError("Unexpected VNNI dispatch in the fallback build")
    selected = sorted(set(line for line in lines if re.fullmatch(
        r"llmcpu (?:(?:Q(?:[45]_K(?: raw)?|4_0|5_0|6_K|8_0)|MXFP4) stock|Q4_K(?: routed|_batch)? AVX2-FMA"
        r"|Q[45]_K (?:routed )?tiled AVX2(?: \d+x\d+ (?:fma|separate) tail \d+)?"
        r"|Q[45]_0 raw GEMV AVX2|Q[45]_0 raw prompt AVX2-FMA"
        r"|folded Q6_K tiled prompt AVX2 \d+x\d+ (?:fma|separate) tail \d+|Q6_K routed tiled AVX2"
        r"|Q8_0 (?:GEMV|prompt) AVX2-FMA"
        r"|Q[45]_K raw (?:dot|GEMV) AVX2|Q4_K raw rows AVX2|Q8_K quantize AVX2)", line)))
    if not selected:
        raise ValueError("No fallback quantized kernels were observed")
    return selected


def run(name, cases, weights="auto"):
    model = local.resolve_model(name)
    fallback = local.ROOT / "build" / "desktop-avx2" / "bin" / local.EXE
    if not fallback.is_file():
        raise FileNotFoundError("Run scripts/build_desktop.sh --test-avx2 or scripts/build_desktop.ps1 -TestAvx2")
    result = dict(model=model.name, runs=[])
    reference = {}
    # Exercise the defaults for machines without the i9's exact topology.
    # Keep both binaries on that same unpinned schedule.
    with patch.object(local, "tuned_host", return_value=False):
        threads, mask = local.cpu_options(model, None, None)
        result.update(threads=threads, mask=mask)
        modes = ["native", "avx2"]
        if name in local.MODELS and weights == "auto":
            modes.append("avx2-low-latency")
        for mode in modes:
            binary = local.runtime("cpu", None, {}) if mode == "native" else fallback
            options = {}
            if mode == "avx2-low-latency":
                (upper, palette, dense), screen = local.latency_assets(model)
                options = dict(tuned_ops=True, lossless_floats=upper, palette_experts=palette,
                               dense_layout=dense, screen_vocab=screen, **local.low_latency_draft(model, 64))
            record = dict(mode=mode, options=options, cases={})
            with patch.object(local, "runtime", return_value=binary), local.running(
                    model, "cpu", threads, 4096, mask=mask, bench=True, weights=weights, **options) as client:
                record.update(weights=client.weights, batch=client.batch)
                if client.batch["mask"] or client.batch["threads"] != threads:
                    raise ValueError("Unexpected processor placement on the generic path")
                for case in cases:
                    prompt, ids = bench.workload(client, case)
                    response = local.measure(client, prompt, CASES[case], expected=len(ids))
                    measured = dict(input_count=len(ids), input_sha256=bench.digest(ids),
                                    output_count=len(response["tokens"]), output_sha256=bench.digest(response["tokens"]))
                    if measured != reference.setdefault(case, measured):
                        raise ValueError(f"{name} {mode} {case} token stream changed")
                    timing = response["timings"]
                    record["cases"][case] = dict(**measured, offered=timing.get("draft_n", 0),
                                                 accepted=timing.get("draft_n_accepted", 0))
                    print(f"{name} {mode} {case} {measured['output_count']} tokens", flush=True)
            if mode != "native":
                record["dispatch"] = dispatch(client.evidence)
            else:
                record["vnni"] = any("AVX-VNNI" in line or "AVX-512 VNNI" in line for line in client.evidence)
            result["runs"].append(record)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", choices=list(local.MODEL_FILES))
    parser.add_argument("--weights", choices=weight_cache.MODES, default="auto")
    parser.add_argument("--cases", nargs="+", choices=list(CASES), default=list(CASES))
    parser.add_argument("--out", type=Path, default=local.ROOT / "local-runs" /
                        time.strftime("avx2-%Y%m%d-%H%M%S"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for model in args.models:
        path = args.out / (model + ".json")
        if path.exists():
            raise FileExistsError(path)
        data = run(model, args.cases, args.weights)
        with path.open("x", encoding="utf-8") as output:
            json.dump(data, output, indent=2)
            output.write("\n")
