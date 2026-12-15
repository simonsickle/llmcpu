"""Confirm one local CPU pool against the launcher on 16- and 64-output requests.

Each round runs both pools at both output lengths. The two-round design
balances which pool runs first. Four rounds cover all four launch positions.
Use the same CPU allowance and layout as the initial worker search.
"""
import argparse
import json
from pathlib import Path
from statistics import median
from types import SimpleNamespace
from unittest.mock import patch

import tune_workers as tune


def confirm(args):
    plans, allowed = tune.plans(args.model)
    name = args.candidate or ("three_quarters" if "three_quarters" in plans else "one_pool")
    if name == "default" or name not in plans:
        raise ValueError(f"Choose an available alternative from {list(plans)[1:]}")
    settings = {key: plans[key] for key in ("default", name)}
    inputs = [58, 192] if "batch_threads" in settings[name] else [58]
    paths = [tune.local.runtime("cpu", None, {}), *tune.weight_cache.shards(args.model)]
    identity = [tune.weight_cache.identity(p) for p in paths]
    measured, reference = [], {}
    original = tune.local.measure

    def same(key, value):
        if reference.setdefault(key, value) != value:
            raise ValueError(f"Confirmation changed {key}")

    def capture(client, ids, steps, expected=None):
        row = original(client, ids, steps, expected=expected)
        if steps in (16, 64):
            prefix = tune.bench.digest(row["tokens"][:16])
            same(("first 16 IDs", expected), prefix)
            prefixes[str(expected)] = prefix
        return row

    for i in range(args.rounds):
        trial = {}
        pools = list(settings)
        if i in (1, 2):
            pools.reverse()
        lengths = inputs[::-1] if i % 2 else inputs
        for steps in ((64, 16) if i % 2 else (16, 64)):
            pair = {}
            request = SimpleNamespace(model=args.model, weights=args.weights, steps=steps)
            for key in pools:
                print(f"Round {i+1}/{args.rounds}, {key}, {steps} output IDs", flush=True)
                prefixes = {}
                with patch.object(tune.local, "measure", capture):
                    sample = tune.sample(request, settings[key], lengths)
                same("weight layout", sample["weights"])
                for case, row in sample["requests"].items():
                    probe = case in ("warm", "reset")
                    prompt = "warm" if probe else case
                    same(("input IDs", prompt), row["input_sha256"])
                    same(("output IDs", prompt, 4 if probe else steps), row["output_sha256"])
                    if not probe:
                        row["prefix_sha256"] = prefixes[case]
                pair[key] = sample
            if (plans, allowed) != tune.plans(args.model):
                raise ValueError("The CPU allowance or worker plans changed")
            trial[str(steps)] = pair
        measured.append(trial)

    ratios = {}
    for steps in ("16", "64"):
        ratios[steps] = {}
        for length in map(str, inputs):
            paired = []
            for trial in measured:
                control, other = (trial[steps][p]["requests"][length] for p in settings)
                gains = {"wall": control["wall_s"]/other["wall_s"]}
                for phase in ("prompt_ms", "predicted_ms"):
                    gains[phase] = control["timings"][phase]/other["timings"][phase]
                paired.append(gains)
            summary = {k: median(row[k] for row in paired) for k in paired[0]}
            ratios[steps][length] = dict(paired=paired, median=summary)
    hashes = [tune.weight_cache.sha256(p) for p in paths]
    if identity != [tune.weight_cache.identity(p) for p in paths]:
        raise ValueError("The model or executable changed")
    return dict(kind="worker_confirmation", ctx=tune.CTX, weights=reference["weight layout"],
                available_cpus=allowed, settings=settings, input_lengths=inputs,
                rounds=measured, ratios=ratios, binary_sha256=hashes[0], model_sha256=hashes[1:])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=tune.local.resolve_model)
    p.add_argument("--candidate", choices=("one_pool", "three_quarters", "pinned", "split"),
                   help="Default to three_quarters when available, otherwise one_pool")
    p.add_argument("--weights", choices=tune.weight_cache.MODES, default="mapped")
    p.add_argument("--rounds", type=int, choices=(2, 4), default=2)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error("Choose a fresh report path")
    result = confirm(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    for steps, lengths in result["ratios"].items():
        for length, record in lengths.items():
            print(f"{length} input IDs, {steps} output IDs, paired wall ratio {record['median']['wall']:.3f}x")
    print("All delivered IDs and 16-token prefixes matched.")


if __name__ == "__main__":
    main()
