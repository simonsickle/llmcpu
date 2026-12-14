"""Measure ordered target verification with more workers and fixed attention partitions."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import statistics
import time
from unittest.mock import patch

import check_desktop
import local


def timings(run):
    prefix = run["prefix"]
    width = run["group"]
    workers = run["batch_threads"]
    parts = run["threads"]
    steps = run["positions"]
    if (not 1 <= parts < workers or steps not in (64,128,256,512) or not 1 <= prefix <= 1024-steps or
            width < 1 or steps % width):
        raise ValueError("Expected more prompt workers and a group dividing the continuation")
    lines = run["evidence"]
    pools = [line for line in lines if line.startswith("llmcpu verification pool ")]
    want = [f"llmcpu verification pool {workers} workers, {parts} KV splits from 2 tokens"]
    if run["pool"] not in ("wide","decode") or pools != (want if run["pool"] == "wide" else []):
        raise ValueError("Unexpected verification pool dispatch")
    private = [line for line in lines if line.startswith("llmcpu private KV reduction ")]
    expected = ["llmcpu private KV reduction from 2 tokens"] if run.get("private",False) else []
    if private != expected or (private and (width == 1 or prefix+steps <= 256)):
        raise ValueError("Unexpected private KV dispatch")
    if width > 1 and "llmcpu verification order 15" not in lines:
        raise ValueError("Missing ordered verification")
    if width == 1 and run["pool"] == "wide":
        raise ValueError("Single-token decoding uses the original pool")
    times = []
    for line in lines:
        if line.startswith("llmcpu verification group "):
            start, count, elapsed = line.split()[3:]
            micros = float(elapsed)
            if (int(start) != prefix+width*len(times) or int(count) != width
                    or not math.isfinite(micros) or micros <= 0):
                raise ValueError("Incorrect target verification positions or timings")
            times.append(micros/1000)
    if len(times)*width != steps:
        raise ValueError("Incomplete target verification interval")
    return times


def validate(data):
    runs = data["runs"]
    if not runs or data["model"] != local.MODELS[data["name"]] or not data["widths"] or data["rounds"] < 1:
        raise ValueError("Missing verification trials")
    ref = runs[0]
    steps = data.get("steps",64)
    wanted = list(schedule(data["widths"], data["rounds"], steps, data.get("private_kv",False)))
    if [(r["round"], r["group"], r["pool"], r.get("private",False)) for r in runs] != wanted:
        raise ValueError("Incomplete or reordered verification trials")
    for run in runs:
        timings(run)
        if (run["prefix"] != data["prefix"] or run["positions"] != steps or run["width"] <= 0
                or run["logits"] != steps*run["width"]):
            raise ValueError("Unexpected logit count or prefix")
        for key in ("width","threads","batch_threads","weights","matrix_rows","expert_rows","expert_strip"):
            if ref[key] != run[key]:
                raise ValueError(f"Unmatched {key}")
        for key in ("input_sha256","prefix_sha256","top_sha256","logits_sha256"):
            if not re.fullmatch("[0-9a-f]{64}",run[key]) or run[key] != ref[key]:
                raise ValueError(f"Changed {key} with {run['pool']} at width {run['group']}")


def sequence(widths, rounds, steps=64):
    if (not widths or steps not in (64,128,256,512) or len(set(widths)) != len(widths)
            or any(w < 2 or steps % w for w in widths)):
        raise ValueError("Use distinct verification widths dividing the continuation")
    yield 0,1,"decode"
    for i in range(rounds):
        for j, width in enumerate(widths):
            order = ("decode","wide") if (i+j)%2 == 0 else ("wide","decode")
            for pool in order:
                yield i+1,width,pool


def schedule(widths, rounds, steps, private_kv):
    for i,width,pool in sequence(widths,rounds,steps):
        if i and private_kv:
            # Rotate the two reducers inside each pool comparison.
            first = (i + widths.index(width) + (pool == "wide")) % 2 == 0
            yield i,width,pool,first
            yield i,width,pool,not first
        else:
            yield i,width,pool,False


def compare(name, prefix, widths, rounds, steps=64, private_kv=False):
    model = local.resolve_model(name)
    data = dict(name=name, model=model.name, prefix=prefix, widths=widths, rounds=rounds, steps=steps, runs=[])
    if private_kv:
        data["private_kv"] = True
    for i, width, pool, private in schedule(widths,rounds,steps,private_kv):
        with patch.dict(os.environ, LLMCPU_STABLE="15", LLMCPU_CHECK_TIME="1",
                        LLMCPU_VERIFY_BATCH="2" if pool == "wide" else "0",
                        LLMCPU_PRIVATE_KV="2" if private else "0"):
            record, rows = check_desktop.compute(model,"tuned",width,prefix,steps=steps)
        record.update(group=width, pool=pool, round=i)
        if private_kv:
            record["private"] = private
        ms = timings(record)
        if not i:
            reference = rows
        changed = sum(a != b for a,b in zip(reference,rows,strict=True))
        print(f"{name} p{prefix} round {i} batch {width:2d} {pool:6s} "
              f"{'private ' if private else ''}{sum(ms)/steps:.2f} ms/token, {changed} changed vectors", flush=True)
        if changed:
            raise ValueError(f"First changed vector at {next(j for j,(a,b) in enumerate(zip(reference,rows)) if a!=b)}")
        data["runs"].append(record)
    validate(data)
    return data


def render(folder, private_kv=False):
    lines = ["# Attention with a fixed reduction order", "",
             "A larger verification pool divides attention heads among workers while keeping the "
             "key and value boundaries and addition order of single-token decoding. Each test processes "
             "a fixed prefix and predetermined continuation tokens. We compare all FP32 vocabulary "
             "scores against sequential decoding at every continuation position.", "",
             "Times include synchronized target graph evaluation and exclude model load, prompt work, "
             "drafting, sample selection and piping scores to the checker. These are costs per verified "
             "token. The [client tests](../../scripts/bench_desktop.py) include rejected guesses and time to the actual result. "
             "Each cell uses the median of per-run totals divided by continuation length. The reference length is one.", "",
             "| Model | Prefix | Positions | Decode workers | Wide workers | Group | Rounds | Decode ms/token | Wide ms/token | Ratio |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    if private_kv:
        lines[-2:] = [
            "For each worker count, shared reduction splits one query across the pool. "
            "Private reduction assigns every chunk of a query head to one worker. "
            "It uses the same arithmetic and needs one queue barrier per operation. "
            "Both timings include the entire graph. The sequential reference appears only once.", "",
            "| Model | Prefix | Positions | Group | Workers | KV splits | Rounds | Shared ms/token | Private ms/token | Ratio |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    total = 0
    for path in sorted(folder.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        validate(data)
        if data.get("private_kv",False) != private_kv:
            raise ValueError("Mixed verifier experiments")
        ref = data["runs"][0]
        total += ref["logits"]*(len(data["runs"])-1)
        for width in [1,*data["widths"]]:
            if private_kv:
                for pool in ("decode","wide") if width > 1 else ("decode",):
                    selected = [r for r in data["runs"] if r["group"]==width and r["pool"]==pool]
                    def cost(private):
                        return statistics.median(sum(timings(r))/r["positions"] for r in selected if r["private"] == private)
                    orig = cost(False)
                    if width > 1:
                        test = cost(True)
                        cols = f"{test:.2f} | {orig/test:.2f}×"
                    else:
                        cols = "— | —"
                    n = ref["batch_threads"] if pool == "wide" else ref["threads"]
                    lines.append(f"| {data['name']} | {data['prefix']} | {ref['positions']} | {width} | {n} | "
                                 f"{ref['threads']} | {data['rounds'] if width != 1 else 1} | {orig:.2f} | {cols} |")
                continue
            times = {}
            for pool in ("decode","wide"):
                values = [sum(timings(r))/r["positions"] for r in data["runs"] if r["group"]==width and r["pool"]==pool]
                if values:
                    times[pool] = statistics.median(values)
            cols = (f"{times['wide']:.2f} | {times['decode']/times['wide']:.2f}×" if width != 1 else "— | —")
            lines.append(f"| {data['name']} | {data['prefix']} | {ref['positions']} | {ref['threads']} | {ref['batch_threads']} | "
                         f"{width} | {data['rounds'] if width != 1 else 1} | {times['decode']:.2f} | {cols} |")
    if not total:
        raise ValueError("Missing verification comparison")
    option = "private reduction" if private_kv else "the wider worker pool"
    lines += ["", f"All {total:,} paired scores matched bit for bit on these inputs. "
              f"Group widths and rounds reuse the same positions. Ratios above one favor {option}.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", nargs="+", choices=list(local.MODELS))
    p.add_argument("--private-kv", action="store_true", help="Pair private and shared attention under each worker count")
    p.add_argument("--prefixes", type=int, nargs="+", default=[248,509])
    p.add_argument("--widths", type=int, nargs="+", default=[4,8,32])
    p.add_argument("--steps", type=int, choices=[64,128,256,512], default=64)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--out", type=Path, default=local.ROOT/"local-runs"/time.strftime("verify-pool-%Y%m%d-%H%M%S"))
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    if args.report:
        args.report.write_text(render(args.out,args.private_kv),encoding="utf-8")
    else:
        if not 1 <= min(args.prefixes) <= max(args.prefixes) <= 1024-args.steps or args.rounds < 1:
            p.error("Expected positive trial count and at most 1024 total tokens")
        if args.private_kv and min(args.prefixes)+args.steps <= 256:
            p.error("The private reducer needs a query in the second KV page")
        if args.private_kv and "qwen4" in args.models:
            # This GGUF uses QSA row lists. No split-KV reduction runs
            # in that graph. Never credit private reduction for its time.
            reason = "Qwen4 uses indexed attention here and does not dispatch the private KV reducer."
            args.models = [m for m in args.models if m != "qwen4"]
            if not args.models:
                p.error(reason)
            print("Skipping Qwen4.", reason, flush=True)
        try:
            next(sequence(args.widths,args.rounds,args.steps))
        except ValueError as e:
            p.error(str(e))
        args.out.mkdir(parents=True,exist_ok=True)
        for model in args.models:
            for length in args.prefixes:
                path = args.out/f"{model}-p{length:03d}.json"
                if path.exists():
                    raise FileExistsError(path)
                path.write_text(json.dumps(compare(model,length,args.widths,args.rounds,args.steps,args.private_kv),indent=2)+"\n",encoding="utf-8")
