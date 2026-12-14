"""Time serial questions that rotate among three separate local models."""
import argparse
import contextlib
import json
from pathlib import Path
import re
import time

from bench_answers import examples, normalized
from bench_desktop import evidence as check_backend
from bench_startup import process_counters
from local import ROOT, can_group, chat, cpu_options, open_group, resolve_model, running


# Selected for a 24 GiB GPU. Keep headroom for contexts, temporary buffers
# and the display. The recorded layer counts and model buffer sizes matter
# more than a nominal fraction because layer sizes vary within each model.
LAYERS = {"qwen4": 9, "inkling2": 14, "qwen38": 20}
MODES = ("cpu", "cuda", "split", "experts", "dense")


def engine(mode, name):
    if mode == "cpu" or (mode == "dense" and name != "qwen38"):
        return "cpu"
    if mode == "experts" and name != "qwen38":
        return "cuda-host"
    return "cuda"


def gpu_weights(sessions):
    """Sum loader-reported CUDA model buffers, excluding KV and scratch."""
    return sum(float(m[1]) for s in sessions for line in s["evidence"]
               if (m := re.search(r"CUDA\d+\s+model buffer size\s*=\s*([\d.]+) MiB", line)))


def questions():
    tasks = list(examples())[:3]
    for i in range(len(tasks)):
        for j, name in enumerate(LAYERS):
            yield name, *tasks[(i+j) % len(tasks)]


def validate_run(record):
    mode = record["mode"]
    sessions = record["sessions"]
    if (mode not in MODES or len(sessions) != (9 if mode == "cuda" else 3) or
            [s["name"] for s in sessions] != list(LAYERS) * (3 if mode == "cuda" else 1)):
        raise ValueError("Unexpected number of model loads")
    for session in sessions:
        evidence = "\n".join(session["evidence"])
        variant = engine(mode, session["name"])
        if variant == "cpu":
            if "AVX-VNNI" not in evidence or "offloaded " in evidence:
                raise ValueError("Expected CPU dispatch")
        else:
            loads = re.search(r"offloaded (\d+)/(\d+) layers to GPU", evidence)
            if not loads or int(loads[1]) == 0:
                raise ValueError("Missing CUDA offload evidence")
            actual, total = map(int, loads.groups())
            if ((mode != "split" and actual != total) or
                    (mode == "split" and (actual != LAYERS[session["name"]] or actual >= total))):
                raise ValueError(f"Unexpected GPU split for {session['name']}")
            if mode != "split":
                check_backend(variant, session["evidence"])
            if variant == "cuda-host" and not 0 < gpu_weights([session]) < 4096:
                raise ValueError("Expected experts in RAM and a small on-device model buffer")
    if len(record["trials"]) != 9:
        raise ValueError("Expected nine questions")
    for row, (name, key, _, answer) in zip(record["trials"], questions()):
        result = row["result"]
        if row["name"] != name or row["case"] != key or result["timings"].get("cache_n", 0):
            raise ValueError("Inconsistent model rotation or unexpected prompt cache hit")
        if row["passed"] != (result["finish"] == "stop" and normalized(result["text"]) == normalized(answer)):
            raise ValueError("Incorrect answer grading")
        if not 0 < row["first_s"] <= row["visible_s"] <= row["end_s"] <= row["elapsed_s"]:
            raise ValueError("Inconsistent client times")
    if record["total_s"] != record["trials"][-1]["elapsed_s"]:
        raise ValueError("Incorrect total time")


def benchmark(mode, ctx):
    models = {name: resolve_model(name) for name in LAYERS}
    launches = []
    trials = []
    sessions = {}
    parallel = mode in ("split", "experts") or (mode in ("cpu", "dense") and can_group(models))

    def launch(name):
        model = models[name]
        variant = engine(mode, name)
        backend = variant.split("-")[0]
        th, mask = cpu_options(model, None, None) if backend == "cpu" else (8, None)
        flags = ["-lv", "4"]
        if variant == "cuda-host":
            flags.append("--cpu-moe")
        return running(model, backend, th, ctx, mask=mask, extra=flags, bench=True,
                       grouped=parallel, gpu_layers=LAYERS[name] if mode == "split" else None)

    with contextlib.ExitStack() as stack:
        start = time.perf_counter()
        if mode != "cuda":
            sessions = open_group(stack, {name: launch(name) for name in models}, parallel)
            launches.extend(sessions.items())
        setup = time.perf_counter()-start if sessions else 0.
        print(f"{mode} initial setup {setup:.3f}s", flush=True)
        previous = start+setup
        for name, key, question, answer in questions():
            # Full CUDA pays the cost of closing the previous server and
            # starting the next. All paths exclude final process teardown.
            with (contextlib.nullcontext(sessions[name]) if sessions else launch(name)) as client:
                if not sessions:
                    launches.append((name, client))
                before = process_counters(client.pid)
                result = chat(client, [dict(role="user", content=question)], 512, display=False, cache=False)
                now = time.perf_counter()
                passed = result["finish"] == "stop" and normalized(result["text"]) == normalized(answer)
                before_query = now - previous - result["wall_s"]
                trials.append(dict(name=name, case=key, passed=passed, first_s=before_query+result["ttft_s"],
                                   visible_s=before_query+result["visible_s"], end_s=now-previous,
                                   elapsed_s=now-start, result=result,
                                   before=before, after=process_counters(client.pid)))
                previous = now
        resident = {n: process_counters(c.pid)["working_mib"] for n, c in sessions.items()}
    for t in trials:
        print(f"{mode} {t['name']} {t['case']} first {t['first_s']:.3f}s, "
              f"end {t['end_s']:.3f}s {'pass' if t['passed'] else 'FAIL'}", flush=True)
    print(f"{mode} total including setup {previous-start:.3f}s", flush=True)
    record = dict(mode=mode, ctx=ctx, parallel_start=parallel, setup_s=setup, total_s=previous-start, trials=trials,
                  resident_mib=resident,
                  sessions=[dict(name=name, setup_s=c.setup, weights=c.weights, batch=c.batch,
                                 evidence=c.evidence) for name, c in launches])
    validate_run(record)
    return record


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--modes", nargs="+", choices=MODES, default=["cpu", "cuda"])
    p.add_argument("--ctx", type=int, default=4096)
    p.add_argument("--out", type=Path, default=ROOT / "local-runs" / time.strftime("switch-%Y%m%d-%H%M%S"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for mode in args.modes:
        path = args.out / f"{mode}.json"
        if path.exists():
            p.error(f"Choose a new output directory to preserve {path}")
        record = benchmark(mode, args.ctx)
        path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
