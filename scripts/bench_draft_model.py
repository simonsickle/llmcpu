"""Compare fixed-length direct CPU generation with a local, target-verified GGUF draft.

Hashing both files warms the OS cache. Setup is separate. Each timed request
starts from uncached prompt IDs on a warm server and ignores EOS.
"""
import argparse
import json
import math
import os
from pathlib import Path
import re
from statistics import median
from unittest.mock import patch

from bench_avx512 import environment, parse_mask
from bench_desktop import CODE, ENDING, delivered, digest
import local
import weight_cache


PROMPTS = {
    "prose": ENDING,
    "code": CODE,
    "copy": ("Repeat this passage exactly.\n\nThe migration guide recommends that developers upgrade the database "
             "before deploying the new version of the service. Start by backing up the production database. "
             "Next, apply the migration script and confirm that the new tables exist. Finally, restart the service "
             "and check the logs.\n\nThe migration guide recommends that"),
}
WARM = "Give one example of a city in France.\n\nAn example is"
CONTROL = ("--poll", "0", "--poll-batch", "0", "--no-log-timestamps", "--no-log-prefix")
POOL = "llmcpu persistent draft workers "
READY = "llmcpu simple tokenizer verified"
VERIFY = "llmcpu verified batch "
REUSE = "llmcpu simple reused "
TOKEN = "llmcpu delivered "
WINDOW = "llmcpu window "


def trace(rows, lines, cap, threads):
    """Reconcile the target, draft KV and sampler events with each streamed ID."""
    delivered(dict(trials=rows), lines, 0)
    order = [s for s in lines if s.startswith("llmcpu verification order ")]
    if ("llmcpu greedy AVX2" not in lines or order != (["llmcpu verification order 15"] if cap else []) or
            any(s.endswith("rollback, no probe") or s.startswith(("llmcpu MTP ", "llmcpu DSpark ",
                "llmcpu suffix ", "llmcpu splice ", "llmcpu bounded greedy ", "llmcpu schema ")) for s in lines)):
        raise ValueError("Incorrect startup, greedy sampler or verification order")
    events = iter(s for s in lines if s.startswith((POOL, READY, VERIFY, REUSE, TOKEN, WINDOW)))
    if cap and (next(events, "") != f"{POOL}{threads} {threads}" or next(events, "") != READY):
        raise ValueError("Missing draft workers or tokenizer check")
    result = {}
    for row in rows:
        t, tokens = row["timings"], row["tokens"]
        sent = offered = accepted = draft_us = verify_us = 0
        verdicts = []
        while sent < len(tokens):
            kept = 0
            if cap and 0 < sent < len(tokens)-1:
                n = min(cap, len(tokens)-sent-1)  # reserve the next target token
                if next(events, "") != f"{VERIFY}{n+1}":
                    raise ValueError("Missing or incorrect target verification width")
                reused = next(events, "")
                m = re.fullmatch(WINDOW + r"(\d+) (\d+) 1\.000000 ([1-9]\d*) ([1-9]\d*)", next(events, ""))
                if not m or int(m[1]) != n or int(m[2]) > n:
                    raise ValueError("Invalid sampler verdict")
                kept = int(m[2])
                if reused != f"{REUSE}{min(1+kept, n)} {int(kept == n)}":
                    raise ValueError("Incorrect draft KV coverage")
                offered += n
                accepted += kept
                draft_us += int(m[3])
                verify_us += int(m[4])
                verdicts.append(kept)
            for token in tokens[sent:sent+1+kept]:
                if next(events, "") != f"{TOKEN}{token}":
                    raise ValueError("Stream and delivery trace differ")
            sent += 1 + kept
        if (offered, accepted) != (t.get("draft_n", 0), t.get("draft_n_accepted", -1 if cap else 0)):
            raise ValueError("Server draft counts disagree with verification")
        result[row["case"]] = dict(prompt_n=t["prompt_n"], predicted_n=t["predicted_n"],
            prompt_sha256=digest(row["ids"]), output_sha256=row["output_sha256"], verdict_sha256=digest(verdicts),
            wall_s=row["wall_s"], ttft_s=row["ttft_s"], offered=offered, accepted=accepted,
            checks=len(verdicts), draft_us=draft_us, verify_and_catchup_us=verify_us)
    if next(events, None) is not None:
        raise ValueError("Trailing draft or verification event")
    return result


def launch(args, server, cap, cases):
    env = environment("auto")
    if cap:
        options = dict(draft_model=args.draft_model, draft_tokens=cap)
    else:
        env.update(LLMCPU_STABLE="15", LLMCPU_STARTUP_PROBE="1", LLMCPU_GREEDY="1")
        options = dict(extra=CONTROL)
    batch = local.batch_options(args.model, "cpu", args.threads, args.mask, args.threads, args.mask)
    rows = []
    with patch.dict(os.environ, env, clear=True), local.running(
            args.model, "cpu", args.threads, args.ctx, weights=args.weights, mask=args.mask,
            batch_threads=args.threads, batch_mask=args.mask, ubatch_size=512,
            bench=True, one_shot=True, record_ids=True, **options) as c:
        props = c.json("/props")
        if (props["total_slots"] != 1 or props["default_generation_settings"]["n_ctx"] != args.ctx or
                Path(props["model_path"]).resolve() != args.model or c.binary != server or
                not c.checkpoints_disabled or c.weights != args.weights or c.batch != batch or
                c.ubatch_size != 512 or not math.isfinite(c.setup) or c.setup <= 0):
            raise ValueError("Unexpected server, context, worker pools, checkpoints, layout or setup time")
        for case in ["warm", *cases, "reset"]:
            ids = c.json("/tokenize", dict(content=PROMPTS.get(case, WARM), add_special=True, parse_special=True))["tokens"]
            steps = args.steps if case in PROMPTS else 6
            if not ids or len(ids)+steps+2 > args.ctx:
                raise ValueError("Prompt and output must fit the context")
            row = local.measure(c, ids, steps, expected=len(ids))
            t = row["timings"]
            if (t["cache_n"] != 0 or t["prompt_n"] != len(ids) or t["predicted_n"] != steps or
                    len(row["tokens"]) != steps or not 0 < row["ttft_s"] <= row["wall_s"] < math.inf):
                raise ValueError("Unexpected token count, cache reuse or timing")
            rows.append(dict(row, case=case, ids=ids))
    checked = trace(rows, c.evidence, cap, args.threads)
    if any(checked["warm"][key] != checked["reset"][key] for key in ("prompt_sha256", "output_sha256", "verdict_sha256")):
        raise ValueError("Reset probe changed IDs or draft decisions")
    return dict(setup_s=c.setup, rows=checked)


def run(args):
    server = local.runtime("cpu", None, {})
    files = dict(target=weight_cache.shards(args.model), draft=weight_cache.shards(args.draft_model), server=[server])
    before = {p: weight_cache.identity(p) for paths in files.values() for p in paths}
    hashes = {name: [weight_cache.sha256(p) for p in paths] for name, paths in files.items()}
    order = [0, *args.caps]
    cases = list(args.cases)
    rounds, answers = [], {}
    for i in range(args.rounds):
        group = {}
        for cap in order:
            mode = f"draft{cap}" if cap else "direct"
            print(f"Round {i+1} {mode}", flush=True)
            group[mode] = launch(args, server, cap, cases)
            for case, row in group[mode]["rows"].items():
                pair = row["prompt_sha256"], row["output_sha256"]
                if answers.setdefault(case, pair) != pair:
                    raise ValueError(f"Different token IDs for {mode} on {case}")
            if any(weight_cache.identity(p) != identity for p, identity in before.items()):
                raise ValueError("A model or the server changed during the comparison")
        rounds.append(group)
        order = order[1:] + order[:1]
        cases = cases[1:] + cases[:1]
    summary = {}
    for mode in rounds[0]:
        summary[mode] = dict(setup_s=median(g[mode]["setup_s"] for g in rounds))
        for case in args.cases:
            rows = [g[mode]["rows"][case] for g in rounds]
            summary[mode][case] = dict(wall_s=median(r["wall_s"] for r in rows), ttft_s=median(r["ttft_s"] for r in rows),
                paired_gain=median(g["direct"]["rows"][case]["wall_s"]/g[mode]["rows"][case]["wall_s"] for g in rounds),
                offered=sum(r["offered"] for r in rows), accepted=sum(r["accepted"] for r in rows))
    return dict(sha256=hashes, weights=args.weights, threads=args.threads, mask=args.mask, ctx=args.ctx,
                steps=args.steps, ubatch_size=512, seed=1, temperature=0, summary=summary, rounds=rounds)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=local.resolve_model)
    p.add_argument("--draft-model", required=True, type=Path)
    p.add_argument("--weights", choices=("mapped", "repack"), default="repack")
    p.add_argument("--caps", nargs="+", type=int, choices=range(1, 16), default=[1, 2])
    p.add_argument("--cases", nargs="+", choices=PROMPTS, default=list(PROMPTS))
    p.add_argument("--threads", type=int)
    p.add_argument("--mask", type=parse_mask)
    p.add_argument("--ctx", type=int, default=2048)
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--rounds", type=int, help="Default is one complete rotation of launch order")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.rounds is None:
        args.rounds = len(args.caps)+1
    mask = hex(args.mask) if args.mask is not None else None
    args.threads, args.mask = local.cpu_options(args.model, args.threads, mask)
    if (args.out.exists() or args.rounds < 1 or len(set(args.caps)) != len(args.caps) or
            len(set(args.cases)) != len(args.cases) or args.ctx % 256 or not 3 <= args.steps < args.ctx-2 or
            not 1 <= args.threads <= 256 or (args.mask and 0 < int(args.mask, 16).bit_count() < args.threads)):
        p.error("Use a fresh output, unique cases and caps, positive rounds, a matching mask, "
                "a context in multiples of 256 and at least three output tokens")
    args.draft_model = args.draft_model.expanduser().resolve()
    local.simple_options(args.model, args.draft_model, max(args.caps), args.threads, args.mask)
    report = run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
