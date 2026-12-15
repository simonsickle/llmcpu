"""Run fresh, paired 7 → 128 → 7 prompt trials with the mapped SmolLM2 GGUF on Linux."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from replay_audit import (ARCHIVE, FEATURES, MODEL, PROMPTS, SIGNATURES, STEPS, check_products,
                          configuration, controls, require, same, summarize)


def environment(isa, arm):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GGML_", "LLMCPU_"))}
    if isa == "avx2":
        env["LLMCPU_VNNI"] = "0"
    else:
        env["LLMCPU_AVX512"] = "256"
    if arm == "off":
        env["LLMCPU_Q50_PROMPT_256"] = "0"
    return env


def features(probe):
    env = environment("vnni256", "new")
    env["LLMCPU_AVX512"] = "1"
    flags = json.loads(subprocess.check_output([probe, "--features"], env=env))
    return {key: flags[key] for key in FEATURES}


def observe_server(binary, header, launches):
    # Verify what the server actually receives. Record only the CPU controls.
    keys = ("STOCK", "AVX512", "VNNI", "RAW_Q50", "Q50_PROMPT", "Q50_PROMPT_256", "TRACE", "TEST_IDS",
            "ORDERED", "NO_SGEMM", "NO_GROUPS", "NO_OFFSETS", "NO_PAIRS", "STREAM_ROWS")
    threads, mask = str(header["threads"]), header["mask"]
    options = {"-ngl": "0", "--device": "none", "-t": threads, "-tb": threads, "--cpu-mask": mask,
               "--cpu-mask-batch": mask, "--parallel": "1", "--cache-ram": "0", "--ctx-checkpoints": "0",
               "-c": str(header["context"])}

    def hook(event, parts):
        if event != "subprocess.Popen":
            return
        path, argv, _, env = parts
        path = Path(os.fsdecode(path))
        if path.name != binary.name:
            return
        require(path.resolve() == binary and env is not None, "Changed server or implicit child controls")
        for option, value in options.items():
            require(argv.count(option) == 1 and argv[argv.index(option)+1] == value, f"Unexpected {option}")
        require({"--no-warmup", "--no-cache-prompt", "--offline"} <= set(argv), "Server warm-up or cache enabled")
        launches.append({k: env["LLMCPU_"+k] for k in keys if "LLMCPU_"+k in env})

    sys.addaudithook(hook)


def completion(local, bench, client, n):
    text, ids = bench.workload(client, str(n))
    require(len(ids) == n, "Incorrect prompt length")
    arrivals = []
    events = local.events

    def capture(connection, endpoint, data):
        require(endpoint == "/completion" and data.get("cache_prompt") is False and
                data.get("n_predict") == STEPS and data.get("temperature") == 0, "Unexpected request")
        for timestamp, event in events(connection, endpoint, data):
            arrivals.extend([timestamp] * len(event.get("tokens", [])))
            yield timestamp, event

    # Use the original streaming client's timestamps before JSON parsing.
    with patch.object(local, "events", capture):
        answer = local.measure(client, text, STEPS, expected=n)
    times = answer["timings"]
    output = answer["tokens"]
    require(len(output) == len(arrivals) == times["predicted_n"] == STEPS and times["prompt_n"] == n,
            "Invalid completion length")
    require(not any(times.get(key) for key in ("cache_n", "draft_n", "draft_n_accepted")),
            "Unexpected caching or speculation")
    signature = dict(inputs=n, outputs=STEPS, input_sha256=bench.digest(ids),
                     output_sha256=bench.digest(output), prefix16_sha256=bench.digest(output[:16]),
                     text_sha256=hashlib.sha256(answer["text"].encode()).hexdigest())
    same(signature, SIGNATURES[str(n)], f"{n}-token prompt or completion")
    return dict(prompt_n=n, predicted_n=STEPS, cache_n=0, draft_n=0, draft_n_accepted=0,
                prompt_ms=times["prompt_ms"], decode_tps=times["predicted_per_second"],
                ttft_ms=1000*answer["ttft_s"], wall_ms=1000*answer["wall_s"],
                gaps_us=[round((b-a)*1e6) for a, b in zip(arrivals, arrivals[1:])],
                output_sha256=signature["output_sha256"], text_sha256=signature["text_sha256"])


def verify_trace(bench, lines, requests, header, arm):
    isa = header["isa"]
    products = []
    count = 0
    for line in lines:
        if line.startswith("llmcpu delivered "):
            count += 1
        if line.startswith(("llmcpu Q5_0 raw ", "llmcpu Q5_0 3x8 mapped prompt ", "llmcpu Q5_0 compact rows ",
                            "llmcpu Q5_0 rows ", "llmcpu Q5_0 16-token prompt ")):
            products.append([count, line])
        if line.startswith("llmcpu "):
            require("AVX-512 VNNI" not in line and (isa != "avx2" or "VNNI" not in line), "Wrong vector width")
    vl = isa == "vnni256" and bool(header["features"]["VNNI_VL"])
    require(("llmcpu VNNI encoding AVX-512VL" in lines) == vl, "Unexpected VNNI encoding")
    check_products(products, isa, arm)
    trace = [dict(case=str(r["prompt_n"]), timings=dict(predicted_n=STEPS)) for r in requests]
    bench.delivered(dict(trials=trace), lines, 0)
    for row, delivery in zip(requests, trace):
        same(delivery["output_sha256"], row["output_sha256"], "delivered token IDs")
        row["delivered_sha256"] = delivery["output_sha256"]
    return products


def run(args):
    scripts = Path.cwd() / "scripts"
    require((scripts / "bench_desktop.py").is_file(), "Run from the repository root")
    sys.path.insert(0, str(scripts))
    import bench_desktop as bench
    import local
    import weight_cache

    model = local.resolve_model(args.model)
    server = (args.bin_dir / "llama-server").resolve()
    probe = (args.bin_dir / "check-kquants").resolve()
    inputs = (server, probe, model)
    before = [weight_cache.identity(path) for path in inputs]
    same(dict(bytes=model.stat().st_size, sha256=weight_cache.sha256(model)), MODEL, "GGUF file")
    cpus = sorted(os.sched_getaffinity(0))
    require(len(cpus) == args.threads and sum(1 << cpu for cpu in cpus) == args.mask,
            "Use taskset selecting one CPU per worker and matching --mask")
    header = configuration(args.isa, args.rounds, cpus, features(probe),
                           weight_cache.sha256(server), weight_cache.sha256(probe))
    launches = []
    observe_server(server, header, launches)
    trials = []
    for index in range(args.rounds):
        pair = {}
        for arm in (("new", "off") if index % 2 else ("off", "new")):
            same(sorted(os.sched_getaffinity(0)), cpus, "launcher affinity")
            launches.clear()
            with (patch.dict(os.environ, environment(args.isa, arm), clear=True),
                  patch.object(local, "runtime", return_value=server),
                  local.running(model, "cpu", args.threads, header["context"], mask=header["mask"],
                                batch_threads=args.threads, batch_mask=header["mask"],
                                weights="mapped", bench=True, record_ids=True) as client):
                same(launches, [controls(args.isa, arm)], "server dispatch or child count")
                require(client.weights == "mapped" and client.checkpoints_disabled, "Invalid server setup")
                requests = [completion(local, bench, client, n) for n in PROMPTS]
            products = verify_trace(bench, client.evidence, requests, header, arm)
            pair[arm] = dict(setup_ms=1000*client.setup, products=products, requests=requests, settings=launches[0])
            print(f"Round {index+1}/{args.rounds} {arm} verified", flush=True)
        trials.append(pair)
    same([weight_cache.identity(path) for path in inputs], before, "model or executable during run")
    data = dict(**header, signatures=SIGNATURES, trials=trials)
    data["summary"] = summarize(data)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin-dir", type=Path, default=Path("build/linux/bin"))
    parser.add_argument("--model", default="smollm2-135m", help="Pinned alias or path to the same GGUF")
    parser.add_argument("--isa", choices=tuple(ARCHIVE), required=True)
    parser.add_argument("--rounds", type=int, default=12, help="Positive even number of paired rounds")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--mask", type=lambda s: int(s, 16), default=0x15)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if sys.platform != "linux" or args.out.exists() or not args.out.parent.is_dir():
        parser.error("Use Linux and a new output file in an existing directory")
    report = run(args)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    try:
        main()
    except (KeyError, TypeError, IndexError, ValueError, RuntimeError, OSError, subprocess.CalledProcessError) as exc:
        sys.exit(f"Replay failed. {exc}")
