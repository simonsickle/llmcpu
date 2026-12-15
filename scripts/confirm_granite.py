"""Compare Granite expert rows with the usual CPU schedule on this machine.

Use a quiet computer and the current bundled server. This checks fixed-length
greedy answers on three warm prompts. No settings are installed or changed.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys
from unittest.mock import patch

import audit_tune_workers as audit
import tune_workers as tune
from tune_workers import local, weight_cache


MODEL = "granite-moe"
FLAG = "LLMCPU_GRANITE_ROWS"
ARMS = ("usual", "rows")
INPUTS = (32, 128, 509)
CYCLE = len(ARMS) * len(INPUTS)
GEMV = {"mapped": "llmcpu Q4_K raw GEMV AVX-512 VNNI", "repack": "llmcpu Q4_K GEMV AVX-512 VNNI"}


def dispatch(lines, weights, arm):
    base = {GEMV[weights], "llmcpu Q6_K dot AVX-512 VNNI", "llmcpu Q8_K quantize AVX-512 VNNI"}
    if not base.issubset(lines) or set(GEMV.values()).intersection(lines) != {GEMV[weights]}:
        raise ValueError("Could not verify AVX-512 VNNI and the requested weight layout on this server")
    q4 = "Q4_K" if weights == "mapped" else "Q4_Kx8"
    expected = [f"llmcpu Granite {k} rows AVX-512 VNNI" for k in (q4, "Q6_K")] if arm == "rows" else []
    actual = sorted(s for s in lines if s.startswith("llmcpu Granite "))
    if actual != expected:
        raise ValueError("Granite row dispatch did not match the requested setting. Rebuild the bundled server")
    return sorted(base) + actual


def sample(args, arm, lengths, reference):
    # tune.sample clears inherited kernel flags and checks the delivered IDs.
    # Set our one switch in the launcher after sanitization, only for this arm.
    configure, collect, measure = local.cpu_kernel_options, local.trace_evidence, local.measure
    markers, texts = [], []

    def kernel(model, backend, env):
        configure(model, backend, env)
        if env["LLMCPU_STOCK"] != "0" or FLAG in env:
            raise ValueError("Unexpected kernel settings")
        if arm == "rows":
            env[FLAG] = "1"

    def trace(raw):
        lines = collect(raw)
        markers.extend(dispatch(lines, args.weights, arm))
        return lines

    def capture(*a, **kw):
        result = measure(*a, **kw)
        texts.append(sha256(result["text"].encode()).hexdigest())
        return result

    with (patch.object(local, "cpu_kernel_options", kernel), patch.object(local, "trace_evidence", trace),
          patch.object(local, "measure", capture)):
        record = tune.sample(args, dict(threads=args.threads, mask=None), lengths)
    if not markers:
        raise ValueError("Missing CPU dispatch evidence")
    batch = local.batch_options(args.model, "cpu", args.threads, None)
    requests = audit.inspect_sample(record, batch, args.weights, lengths, args.steps, False)
    for (case, row), digest in zip(requests.items(), texts, strict=True):
        answer = row["input_sha256"], row["output_sha256"], digest
        key = "warm" if case == "reset" else case
        if reference.setdefault(key, answer) != answer:
            raise ValueError(f"Input IDs, output IDs or text changed on {case}")
        row["text_sha256"] = digest
    return dict(record, markers=markers)


def summarize(rounds):
    # Pair sums within each round so busy and quiet intervals stay together.
    gains = []
    for pair in rounds:
        def costs(arm):
            requests = pair[arm]["requests"]
            data = dict(wall=0., after_first=0., prompt=0., generation=0., first_token=0.)
            for n in INPUTS:
                row = requests[str(n)]
                wall, prompt, generation = audit.costs(row)
                after = wall - row["ttft_s"]
                if after <= 0:
                    raise ValueError("Missing generation interval")
                data["wall"] += wall
                data["after_first"] += after
                data["prompt"] += prompt
                data["generation"] += generation
                data["first_token"] += row["ttft_s"]
                data[f"{n}_wall"], data[f"{n}_after_first"] = wall, after
            return data
        usual, rows = map(costs, ARMS)
        gains.append({key: usual[key]/rows[key] for key in usual})
    ratios = {key: median(g[key] for g in gains) for key in gains[0]}
    wins, spread, clear = audit.margin([g["wall"] for g in gains])
    by_order = {arm: {metric: median(g[metric] for g in gains[i::2])
                      for metric in ("wall", "after_first")}
                for i, arm in enumerate(ARMS) if gains[i::2]}
    regressions = [key for key, ratio in ratios.items() if ratio < 1/1.03]
    reasons = []
    if len(rounds) % CYCLE:
        reasons.append(f"incomplete rotation (use {CYCLE} or {2*CYCLE} rounds)")
    if not clear:
        reasons.append("wall time gain too small or inconsistent")
    if any(speed <= 1 for group in by_order.values() for speed in group.values()):
        reasons.append("both launch orders must improve wall time and time after first token")
    if regressions:
        reasons.append("over 3% slower for " + ", ".join(regressions))
    return dict(paired_median=ratios, wins=wins, paired_mad=spread, first=by_order,
                qualified=not reasons, reasons=reasons)


def confirm(args):
    allowed = tune.available()
    if len(allowed) < args.threads:
        raise ValueError("Could not confirm enough available CPUs for the requested worker count")
    args.model = local.resolve_model(MODEL)
    server = local.runtime("cpu", None, {})
    paths = [server, args.model]
    identities = [weight_cache.identity(p) for p in paths]
    binary, model = [weight_cache.sha256(p) for p in paths]
    if model != local.fetch_desktop.PACKAGES[MODEL][2][local.MODEL_FILES[MODEL]]:
        raise ValueError("Unexpected Granite model. Check the granite-moe download.")
    rounds, reference = [], {}
    for i in range(args.rounds):
        arms, lengths = tune.rotation(ARMS, i), tune.rotation(INPUTS, i)
        print(f"Round {i+1}/{args.rounds}", *arms, file=sys.stderr, flush=True)
        pair = {}
        for arm in arms:
            pair[arm] = sample(args, arm, lengths, reference)
            if (allowed != tune.available() or local.runtime("cpu", None, {}) != server
                    or identities != [weight_cache.identity(p) for p in paths]):
                raise ValueError("Available CPUs, server or model changed")
        rounds.append(pair)
    return dict(model=MODEL, threads=args.threads, steps=args.steps, ctx=tune.CTX, weights=args.weights,
                available_cpus=allowed, binary_sha256=binary, model_sha256=model,
                rounds=rounds, stats=summarize(rounds))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--threads", type=int, choices=(2, 3, 4), required=True)
    p.add_argument("--weights", choices=tuple(GEMV), default="mapped")
    p.add_argument("--rounds", type=int, choices=(1, 2, CYCLE, 2*CYCLE), default=CYCLE,
                   help="Six pairs by default. One or two pairs only check compatibility.")
    p.add_argument("--steps", type=int, default=32, help="Generated tokens per timed request (12–128)")
    p.add_argument("--out", type=Path, help="Optional new JSON file with hashes and measurements")
    args = p.parse_args(argv)
    if not 12 <= args.steps <= 128 or (args.out and args.out.exists()):
        p.error("Use 12–128 steps and a fresh report path")
    try:
        report = confirm(args)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with args.out.open("x", encoding="utf8") as f:
                json.dump(report, f, indent=2, allow_nan=False)
                f.write("\n")
    except (OSError, ValueError, RuntimeError) as exc:
        p.error(f"{exc}. Leave {FLAG} unset.")
    stats = report["stats"]
    ratios = stats["paired_median"]
    print(f"All tested IDs and text matched. Usual time / rows time for {args.weights} weights")
    print(f"Wall {ratios['wall']:.3f}x ({stats['wins']}/{args.rounds} wins), "
          f"after first token {ratios['after_first']:.3f}x")
    for n in INPUTS:
        print(f"{n} input tokens, wall {ratios[str(n)+'_wall']:.3f}x")
    if not stats["qualified"]:
        print(f"Leave {FLAG} unset.", ". ".join(stats["reasons"]))
        return
    flags = f"--threads {args.threads} --weights {args.weights} --ctx {tune.CTX} --steps {args.steps}"
    print("Try the same CPU allowance in a clean shell with your own prompts.")
    print(f"Linux     {FLAG}=1 python3 scripts/local.py {MODEL} {flags}")
    print(f'Windows   cmd.exe /d /c "set {FLAG}=1&&python scripts/local.py {MODEL} {flags}"')


if __name__ == "__main__":
    main()
