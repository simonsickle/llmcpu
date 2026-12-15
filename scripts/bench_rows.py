"""Compare natural-stop chat with direct decoding and verified splice proposals."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
from statistics import median
from unittest.mock import patch

from bench_desktop import QUESTION, delivered
from bench_rewrite import capture_widths
import local
import weight_cache


NAMES = ("Amina Bruno Clara Daniel Elena Fatima Gabriel Hugo Ingrid Jacob Kira Liam "
         "Maya Noah Olivia Pedro Quinn Rita Samuel Talia Umar Vera Willem Xavier").split()
CITIES = ("Paris Turin Vancouver Bogotá Roma London Madrid Glasgow Dallas Denver Osaka Tokyo "
          "Oakland Brisbane Napoli Sydney Oslo Barcelona Moscow Boston Hamburg Auckland Bern Miami").split()
ROWS = [["Name", "City"], *map(list, zip(NAMES, CITIES, strict=True))]
FIELDS = "name city state country email phone office department role address".split()
PASSAGE = ("The river flows past the maple trees in September. The two men took the train from Quebec to Toronto "
           "and brought a wooden cart and several glass jars filled with amber honey. Lunch was served in the quiet "
           "car. A butterfly settled on the window as they crossed the old bridge. Before long, the bright blue "
           "leaves of the booklet on the table faded to grey in the evening light.")
CASES = {
    "list": "Turn this list into a JSON array of strings, one string per line. Preserve spelling and order. "
            "Return only the JSON.\n\n" + "\n".join(NAMES),
    "csv": "Convert these semicolon-separated values to CSV. Separate the columns with a comma and no spaces. "
           "Return only the CSV.\n\n" + "\n".join(";".join(row) for row in ROWS),
    "code": 'For each line, write one Python print statement in the form print("name"). No other code or text. '
            'Keep the same order.\n\n' + "\n".join(NAMES),
    "copy": "Copy the following text verbatim. No markdown, no extra words. Return exactly the passage below.\n\n"
            + PASSAGE,
    "near": "Sort these names alphabetically from Z to A. Return just the names in that order, one on each line.\n\n"
            + "\n".join(NAMES[:12]),
    "getters": 'Write one Python function for each field of this class in the same order. '
               'Use the pattern def read_NAME(obj): followed by an indented return obj["NAME"]. '
               'Return only the Python code.\n```python\nclass User:\n'
               + "\n".join(f"    {name}: str" for name in FIELDS) + "\n```",
}
MODES = ["direct", "old", "new"]
WINDOW = 127


def correct(case, text):
    """Check only the visible answer. No Markdown fences or execution of generated code."""
    lines = text.splitlines()
    try:
        if case == "list":
            return json.loads(text) == NAMES and sum('"' in line for line in lines) == len(NAMES)
        if case == "csv":
            return list(csv.reader(lines, strict=True)) == ROWS
    except (ValueError, csv.Error, RecursionError):
        return False
    if case == "code":
        return lines == [f'print("{name}")' for name in NAMES]
    if case == "getters":
        body = [line.rstrip() for line in lines if line.strip()]
        return len(body) == 2*len(FIELDS) and all(
            body[2*i] == f"def read_{name}(obj):" and
            re.fullmatch(rf"""[ \t]+return obj\[(["']){name}\1\]""", body[2*i+1])
            for i, name in enumerate(FIELDS))
    if case == "copy":
        return text == PASSAGE
    if case == "near":
        return lines == sorted(NAMES[:12], reverse=True)
    return text.strip() == "Paris"  # warm-up and reset probe


def trace(trials, lines, mode):
    if ("llmcpu lookup budget" in lines) != (mode == "budget"):
        raise ValueError("Unexpected lookup budget selection")
    delivered(dict(trials=trials), lines, 0)
    capture_widths(trials, lines, 0)
    # Each trace ends at the last delivered ID, including EOS. Candidate
    # lengths are forecasts, not necessarily the number sent for verification.
    stream = iter(lines)
    for row in trials:
        t = row.pop("timings")
        left = t["predicted_n"]
        offered, accepted = t.get("draft_n", 0), t.get("draft_n_accepted", 0)
        if (not 0 <= accepted <= min(offered, left) or (mode == "direct" and offered) or
                any(n > WINDOW+1 for n in row["verified_batches"]) or
                (offered and (not row["verified_batches"] or "llmcpu verification order 15" not in lines))):
            raise ValueError("Missing verification or invalid proposal counts")
        forecasts = []
        proposed = kept = 0
        for line in stream:
            if line.startswith("llmcpu delivered "):
                left -= 1
                if not left:
                    break
            elif line.startswith(("llmcpu row probe ", "llmcpu copy rejoin")):
                if mode != "early":
                    raise ValueError("Unexpected early proposal in a control request")
                forecasts.append(line)
            elif line.startswith(("llmcpu row forecast ", "llmcpu row tokens ", "llmcpu splice ")):
                forecasts.append(line)
            elif line.startswith("llmcpu lookup prefix "):
                raw, given, _, _ = map(int, line.split()[3:])
                if mode != "budget" or not 0 <= given <= raw <= WINDOW:
                    raise ValueError("Invalid lookup prefix trace")
                proposed += raw
                kept += given
        if mode == "budget":
            row.update(lookup_proposed=proposed, lookup_kept=kept)
        if forecasts and (mode not in ("new", "budget", "early") or row["case"] not in CASES):
            raise ValueError("Unexpected source forecast in a control request")
        row.update(prompt_n=t["prompt_n"], tokens=t["predicted_n"], offered=offered, accepted=accepted,
                   forecasts=forecasts)


def launch(args, mode, cases):
    env = {k: v for k, v in os.environ.items() if not k.startswith("LLMCPU_")}
    env.update(LLMCPU_SOURCE="1" if mode in ("new","budget","early") else "0", LLMCPU_STABLE="15")
    env["LLMCPU_ROW_PROBE"] = env["LLMCPU_COPY_REJOIN"] = "1" if mode == "early" else "0"
    if mode == "budget":
        env.update(LLMCPU_LOOKUP_BUDGET="1", LLMCPU_TRACE_DRAFT="1")
    trials = []
    with patch.dict(os.environ, env, clear=True), local.running(
            args.model, "cpu", args.threads, 2048, mask=args.mask, batch_threads=args.threads,
            batch_mask=args.mask, bench=True, record_ids=True, one_shot=True,
            draft=None if mode == "direct" else "splice", draft_tokens=WINDOW) as client:
        if not client.checkpoints_disabled:
            raise ValueError("Prompt checkpoints enabled")
        for case in ["warm", *cases, "reset"]:
            messages = local.user_turn([], CASES.get(case, QUESTION))
            r = local.chat(client, messages, args.steps, cache=False, display=False, record_limit=True)
            t = r["timings"]
            if (t.get("cache_n", 0) or not 0 < t["predicted_n"] <= args.steps or
                    not 0 < r["ttft_s"] <= r["wall_s"] or not math.isfinite(r["wall_s"])):
                raise ValueError("Unexpected prompt reuse, token count or timing")
            trials.append(dict(case=case, text=r["text"], finish=r["finish"], timings=t,
                               ttft_s=r["ttft_s"], wall_s=r["wall_s"]))
    trace(trials, client.evidence, mode)
    if mode == "early" and not any(s.startswith(("llmcpu row probe ", "llmcpu copy rejoin"))
                                   for row in trials for s in row["forecasts"]):
        raise ValueError("No early proposal evidence")
    return {r["case"]: r for r in trials}


def run(args):
    answers, rounds = {}, []
    modes = [*MODES, "budget"] if args.include_budget else MODES
    if args.include_early:
        modes = [*modes, "early"]
    cases, order = list(CASES), modes
    sources = weight_cache.sources(args.model)
    for i in range(args.rounds):
        results = {}
        for mode in order:
            print(f"Round {i+1}  {mode}", flush=True)
            results[mode] = launch(args, mode, cases)
        for case in ["warm", *cases, "reset"]:
            for mode in modes:
                row = results[mode][case]
                text = row.pop("text")
                key = "warm" if case == "reset" else case
                answer = dict(text=text, passed=row["finish"] == "stop" and correct(case, text),
                              **{k: row[k] for k in ("finish", "prompt_n", "tokens", "output_sha256")})
                if answers.setdefault(key, answer) != answer:
                    raise ValueError(f"{mode} {case} differed from direct decoding")
        rounds.append(results)
        order = order[1:] + order[:1]
        cases = cases[1:] + cases[:1]
    # Include all trials, even capped, incorrect and slower answers.
    speedups = {case: {mode: round(median(r[mode][case]["wall_s"]/r["new"][case]["wall_s"]
                                        for r in rounds), 4) for mode in ("direct", "old")}
                for case in CASES}
    if weight_cache.sources(args.model) != sources:
        raise ValueError("The model changed during benchmarking")
    report = dict(model_sha256=[weight_cache.sha256(p) for p in weight_cache.shards(args.model)],
                  threads=args.threads, mask=args.mask, steps=args.steps, ctx=2048, draft_tokens=WINDOW,
                  stable=15, answers=answers, median_paired_new_over=speedups, rounds=rounds)
    if args.include_budget:
        report["median_paired_budget_over_new"] = {
            case: round(median(r["new"][case]["wall_s"]/r["budget"][case]["wall_s"] for r in rounds), 4)
            for case in CASES}
    if args.include_early:
        report["median_paired_early_over_new"] = {
            case: round(median(r["new"][case]["wall_s"]/r["early"][case]["wall_s"] for r in rounds), 4)
            for case in CASES}
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=local.resolve_model)
    p.add_argument("--threads", type=int)
    p.add_argument("--mask")
    p.add_argument("--rounds", type=int, help="One full rotation by default")
    p.add_argument("--steps", type=int, default=256)
    p.add_argument("--include-budget", action="store_true", help="Also time cost-aware lookup verification")
    p.add_argument("--include-early", action="store_true", help="Test one-row probes and local copy recovery")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.rounds is None:
        args.rounds = len(MODES) + int(args.include_budget) + int(args.include_early)
    args.threads, args.mask = local.cpu_options(args.model, args.threads, args.mask)
    if args.rounds < 1 or not 1 <= args.steps <= 1024 or not 1 <= args.threads <= 256 or args.out.exists():
        p.error("Choose positive rounds, 1–1024 steps, 1–256 threads and a new output file")
    data = run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(json.dumps(data["median_paired_new_over"], indent=2))
    if args.include_budget:
        print(json.dumps(data["median_paired_budget_over_new"], indent=2))
    if args.include_early:
        print(json.dumps(data["median_paired_early_over_new"], indent=2))


if __name__ == "__main__":
    main()
