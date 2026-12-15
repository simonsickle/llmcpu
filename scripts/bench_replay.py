"""Replay an actual greedy CPU continuation and compare routing bytes with target time."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import time
from unittest.mock import patch

import bench_desktop as bench
import bench_verification as verification
import check_desktop
import local
import profile_desktop
from report_profile import acceptance_floor


def schedule(widths, rounds, steps=512):
    if (not widths or rounds < 1 or len(set(widths)) != len(widths) or
            any(width not in (2, 4, 8, 16, 32, 64, 128, 256, 512) or steps % width for width in widths)):
        raise ValueError("Use distinct powers of two dividing the continuation and positive rounds")
    items = [1, *widths]
    for i in range(rounds):
        for width in (reversed(items) if i % 2 else items):
            yield i+1, width


def pools(name, prefix, steps, width):
    # Reproduce the tuned batch crossover. For the checker a threshold of
    # two is sufficient because each process evaluates only one width.
    wide = width >= {"qwen4": 96, "inkling2": 8, "qwen38": 4}[name]
    private = name != "qwen4" and width >= 4 and prefix+steps > 256
    return ("wide" if wide else "decode"), private


def collect(name, args):
    model = local.resolve_model(name)
    threads, mask = local.cpu_options(model, None, None)
    operators = local.operator_profile(model.name) if args.tuned_ops else {}
    upper, palette, dense = local.exact_layout(model) if args.exact_pack else bench.ORIGINAL_LAYOUT
    with local.running(model, "cpu", threads, 4096, mask=mask, profile=True,
                       tuned_ops=args.tuned_ops, lossless_floats=upper, palette_experts=palette, dense_layout=dense,
                       trace_matrices=True, bench=True) as client:
        prompt, ids = bench.workload(client, args.input)
        n = len(ids)
        if not 2 <= n <= 1024-args.steps:
            raise ValueError("Replay needs a prompt and continuation fitting in 1,024 tokens")
        local.measure(client, prompt, 3, expected=n)
        client.reset_profile()
        measured = local.measure(client, prompt, args.steps+1, expected=n)
    decode = profile_desktop.summarize(client.evidence)["decode"]
    if decode["graphs"] != args.steps or not client.checkpoints_disabled:
        raise ValueError("Expected one uncached target graph per decode step")
    # The last emission is a result of the final graph, never its input.
    replay = ids + measured["tokens"][:-1]
    raw = check_desktop.replay_bytes(replay, n, args.steps)
    sha = lambda b: hashlib.sha256(b).hexdigest()
    blocks = decode["matrices"]["verification_blocks"]
    data = dict(name=name, model=model.name, workload=args.input, prefix=n, steps=args.steps,
                widths=args.widths, rounds=args.rounds, weights=client.weights, batch=client.batch,
                threads=threads, mask=mask, prefix_sha256=sha(raw[:4*n]), input_sha256=sha(raw[4*n:]),
                output_sha256=bench.digest(measured["tokens"]), blocks={str(w): blocks[w] for w in args.widths},
                runs=[])
    print(f"{name} traced {n} prompt and {args.steps} greedy positions", flush=True)
    if operators:
        data["operators"] = operators
    if args.exact_pack:
        data["exact_pack"] = True
    if args.warm:
        data["warm"] = True
    for number, width in schedule(args.widths, args.rounds, args.steps):
        pool, private = pools(name, n, args.steps, width)
        with patch.dict(os.environ, operators, LLMCPU_STABLE="15", LLMCPU_CHECK_TIME="1",
                        LLMCPU_VERIFY_BATCH="2" if pool == "wide" else "0",
                        LLMCPU_PRIVATE_KV="2" if private else "0"):
            if args.warm:
                os.environ["LLMCPU_REPLAY_WARM"] = "1"
            else:
                os.environ.pop("LLMCPU_REPLAY_WARM", None)
            record, rows = check_desktop.compute(model, "tuned", width, n, steps=args.steps, replay=replay,
                                                 upper=upper, palette=palette, dense=dense)
        record.update(group=width, round=number, pool=pool, private=private)
        if not data["runs"]:
            reference = rows
        if rows != reference:
            bad = next(i for i,(a,b) in enumerate(zip(rows, reference, strict=True)) if a != b)
            raise ValueError(f"Changed target vector at {bad}, width {width}")
        data["runs"].append(record)
        ms = verification.timings(record)
        print(f"{name} round {number} width {width} {statistics.mean(ms):.2f} ms/group "
              f"{sum(ms)/args.steps:.2f} ms/position", flush=True)
    validate(data)
    return data


def validate(data):
    name, prefix, steps = data["name"], data["prefix"], data["steps"]
    runs = data["runs"]
    trials = list(schedule(data["widths"], data["rounds"], steps))
    if (data["model"] != local.MODELS[name] or not 2 <= prefix <= 1024-steps or
            steps not in (64,128,256,512) or [(r["round"],r["group"]) for r in runs] != trials or
            set(data["blocks"]) != set(map(str,data["widths"])) or
            not re.fullmatch("[0-9a-f]{64}",data["output_sha256"])):
        raise ValueError("Missing, reordered or inconsistent verification trials")
    base = runs[0]
    direct = set()
    for width, block in data["blocks"].items():
        n = int(width)
        total, used = block["direct"], block["grouped"]
        routed, union = block["routed_direct"], block["routed_grouped"]
        direct.add((total,routed))
        if (block["windows"]*n != steps or not 0 <= union <= routed <= n*union or
                not 0 <= used-union <= total-routed <= n*(used-union)):
            raise ValueError("Inconsistent expert selections")
        acceptance_floor(n,total,used)
    if len(direct) != 1:
        raise ValueError("Unequal direct weight counts across widths")
    for r in runs:
        verification.timings(r)
        bench.operator_evidence("cpu", data["model"], data.get("operators"), r["evidence"])
        if data.get("exact_pack"):
            bench.layout_evidence("cpu-exact", r["evidence"], data["model"])
        warm = [line for line in r["evidence"] if line.startswith("llmcpu replay warm ")]
        if warm != ([f"llmcpu replay warm {prefix} {steps}"] if data.get("warm") else []):
            raise ValueError("Unexpected replay warm-up")
        if ((r["pool"], r["private"]) != pools(name, prefix, steps, r["group"]) or
                r["prefix"] != prefix or r["positions"] != steps or r["width"] < 1 or
                r["logits"] != steps*r["width"] or
                r["evidence"].count(f"llmcpu replay {prefix} {steps}") != 1):
            raise ValueError("Unmatched positions or verification schedule")
        for field in ("input_sha256","prefix_sha256","top_sha256","logits_sha256"):
            if (r[field] != data.get(field,base[field]) or r[field] != base[field] or
                    not re.fullmatch("[0-9a-f]{64}", r[field])):
                raise ValueError("Changed input or target scores")
        if any(r[k] != data[k] for k in ("threads","mask","weights")):
            raise ValueError("Replay and trace settings differ")
        for source, field in (("threads","batch_threads"),("mask","batch_mask"),("strict","strict"),
                              ("expert_rows","expert_rows"),("matrix_rows","matrix_rows"),
                              ("expert_strip","expert_strip"),("min_tokens","batch_min")):
            if data["batch"][source] != r[field]:
                raise ValueError("Unmatched worker settings")


def threshold(width, cost):
    if not math.isfinite(cost) or cost <= 0:
        raise ValueError("Invalid measured target time")
    if cost >= width:
        return "no saving"
    return f"{acceptance_floor(width,width,max(1.,cost)):.1%}"


def render(folder):
    lines = ["# How many guesses have to be correct?", "",
             "The CPU generates a fixed-length response with greedy decoding and no prefix reuse. "
             "A diagnostic pass records the actual selected experts. The native checker replays the "
             "same input IDs in groups and compares every FP32 vocabulary score with width one. "
             "The target processes each position in its original order inside the model. "
             "Each group includes one guaranteed token and up to width minus one guesses.", "",
             "Bytes count each selected projection once per group. Time measures the synchronized target "
             "graph including output scores. The columns give the smallest conditional acceptance p "
             "at which 1 + p + … + p^(width−1) tokens would cover the extra cost over one ordinary "
             "step. Extra work for the predictor and rollback raises the threshold further. A rejected "
             "guess can also change the expert set. This is a cost measurement on correct continuations. "
             "See [actual elapsed times](latency-budget.md) for full requests with rejections.", "",
             "Times are medians of per-round means, excluding model load, the prompt and the transfer of "
             "logits to the checker. Width order reverses on alternate rounds. The checked score count "
             "covers all trials after the first width-one reference.", "",
             "| Model | Input | Positions | Rounds | Width | Workers | Group ms | ms/position | Score checks | Bytes threshold | Time threshold |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    warm_note = False
    for path in sorted(folder.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        validate(data)
        if data.get("warm") and not warm_note:
            lines[-2:-2] = [
                "For warm runs each checker process first evaluates the full sequence at its assigned width, "
                "synchronizes, clears sequence memory and starts over from the prompt. This reduces first-touch "
                "costs for infrequently used experts. Tuned and packed runs use the extra CPU operators and "
                "reversible weight layouts respectively. All widths score the full vocabulary, including the "
                "small groups where the low-latency preset can skip losing scores. "
                "The measurements isolate verifier costs for known tokens. Live generation also needs "
                "a predictor and a strategy for handling rejected guesses.", ""]
            warm_note = True
        label = data["name"]
        if data.get("operators") or data.get("exact_pack") or data.get("warm"):
            if not str(data["workload"]).isdecimal():
                label += " " + str(data["workload"])
            label += " tuned" if data.get("operators") else ""
            label += " packed" if data.get("exact_pack") else ""
            label += " warm" if data.get("warm") else ""
        for width in [1,*data["widths"]]:
            selected = [r for r in data["runs"] if r["group"] == width]
            n = selected[0]["batch_threads" if selected[0]["pool"]=="wide" else "threads"]
            ms = statistics.median(statistics.mean(verification.timings(r)) for r in selected)
            count = (len(selected)-int(width==1))*selected[0]["logits"]
            if width == 1:
                base, byte_pct, time_pct = ms, "—", "—"
            else:
                block = data["blocks"][str(width)]
                byte_pct = f"{acceptance_floor(width,block['direct'],block['grouped']):.1%}"
                time_pct = threshold(width, ms/base)
            lines.append(f"| {label} | {data['prefix']} | {data['steps']} | {len(selected)} | "
                         f"{width} | {n} | {ms:.2f} | {ms/width:.2f} | {count:,} | {byte_pct} | {time_pct} |")
    if not lines[-1].startswith("| ") or lines[-1].startswith("| Model"):
        raise ValueError("No replay data")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", nargs="+", choices=["qwen4","inkling2","qwen38"])
    p.add_argument("--widths", type=int, nargs="+", default=[2,4,8,16])
    p.add_argument("--steps", type=int, choices=[64,128,256,512], default=64)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--input", default="128", help="Prompt length, code or copy")
    p.add_argument("--tuned-ops", action="store_true", help="Use tuned operators for the trace and every replay")
    p.add_argument("--exact-pack", action="store_true", help="Use reversible layouts in both the trace and replay")
    p.add_argument("--warm", action="store_true", help="Run each complete sequence once and clear its state before timing")
    p.add_argument("--out", type=Path, default=local.ROOT/"local-runs"/time.strftime("replay-%Y%m%d-%H%M%S"))
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    if args.report:
        args.report.write_text(render(args.out), encoding="utf-8")
    else:
        list(schedule(args.widths,args.rounds,args.steps))
        args.out.mkdir(parents=True, exist_ok=True)
        for name in args.models:
            path = args.out/(name+".json")
            if path.exists():
                raise FileExistsError(path)
            result = collect(name,args)
            with path.open("x", encoding="utf-8") as f:
                json.dump(result,f,indent=2)
                f.write("\n")
