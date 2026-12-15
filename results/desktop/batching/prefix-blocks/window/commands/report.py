"""Recompute paired end-to-end times and cumulative answer latency from the prefix-window CLI reports."""
import argparse
import json
from pathlib import Path

import audit
from audit import need


def collect(paths, args):
    seen = {}
    outputs = {}
    for path in paths:
        sha, doc = audit.load(path, args)
        m = doc["meta"]
        key = m["model"], "raw" if m["raw"] else "chat"
        case = (*key, m["smoke"])
        need(case not in seen, "Repeated model and mode")
        stdout = doc["launches"][0]["stdout_sha256"]
        need(outputs.setdefault(key, stdout) == stdout, "Smoke and timed stdout differ")
        seen[case] = dict(model=key[0], mode=key[1], smoke=m["smoke"], sha256=sha,
                          launches=len(doc["launches"]), stdout_sha256=stdout,
                          model_sha256=m["model_sha256"], measurements=doc["summary"])
    need(seen, "Supply at least one raw report")
    return dict(command_sha256=args.command_sha, server_sha256=args.server_sha, questions_sha256=args.questions_sha,
                local_sha256=args.local_sha, reports=[seen[k] for k in sorted(seen)])


def vector(values):
    return ", ".join(f"{x:.3f}×" for x in values)


def render(report):
    lines = [
        "# Keeping answers in order while scheduling across eight prompts", "",
        "The input alternates between three editions of a fictional staff directory in the order 1, 2, 3, 1, 2, 3, 1, 2. "
        "Editions 1 and 2 share their first section. Both modes use a single 2,048-token slot, mapped CPU weights, "
        "three workers on CPUs 0, 2 and 4, greedy decoding, natural stops and an eight-token output cap.", "",
        "A processes requests in input order with `--reuse-prefix`. B adds `--prefix-window 8`. "
        "All eight JSONL output records must arrive in their original order. Every process in a comparison "
        "must return the same stdout bytes, including the answers, token counts and stop reasons.", "",
    ]
    trials = [r for r in report["reports"] if not r["smoke"]]
    if trials:
        lines.extend([
            "## Whole-command time by input mode", "",
            "| Model | Mode | A s | B s | Paired ratio | B wins | Median s saved |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ])
        for r in trials:
            whole = r["measurements"]["whole"]
            lines.append(f"| {r['model']} | {r['mode']} | {whole['input_s']:.3f} | {whole['window_s']:.3f} | "
                         f"{whole['paired']:.3f}× | {whole['wins']}/4 | {whole['saved_s']:+.3f} |")
        lines.extend([
            "", "Every launch starts a Python process and bundled server. The full time runs through process exit. "
            "It includes startup, loading the model, building the queue, tokenization, inference, output and shutdown. "
            "Model, executable and script checks run before the timer starts. Reading the files can warm the OS page cache.", "",
            "The four pairs run AB, BA, BA and AB. Reported times, ratios and seconds saved are separate medians. "
            "Ratios divide A time by B time within each pair. Above one favors B. A win requires strictly less time "
            "for B. Each four-launch ratio divides total A time by total B time for two consecutive opposite-order pairs.", "",
            "## Delivery latency", "",
            "Each row time starts at process launch and ends when the parent reads the newline completing that answer. "
            "A row therefore measures delivery of a complete JSON object. Several lines observed in one pipe read share "
            "a timestamp. Positive milliseconds added indicate a delay with the window. A separate streaming measurement "
            "would be needed for first-token latency.", "",
        ])
        for r in trials:
            x = r["measurements"]
            whole = x["whole"]
            lines.extend([
                f"### {r['model']} · {r['mode']}", "",
                f"Whole-command pair ratios in launch order were {vector(whole['ratios'])}. "
                f"The A-first median was {whole['input_first']:.3f}× and the B-first median was {whole['window_first']:.3f}×. "
                f"Four-launch ratios were {vector(whole['four_launch_ratios'])}.", "",
                "| Answer | A s | B s | Paired ratio | B wins | Median ms added |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ])
            for name, q in zip(audit.NAMES, x["cumulative"], strict=True):
                added = -1000*q["saved_s"] if q["saved_s"] else 0
                lines.append(f"| {name} | {q['input_s']:.3f} | {q['window_s']:.3f} | "
                             f"{q['paired']:.3f}× | {q['wins']}/4 | {added:+.1f} |")
            lines.append("")
    lines.extend([
        "## Counts per command", "",
        "| Model | Mode | Run | Launches | Input tokens | Outputs | EOS | Stop word | Limit |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in report["reports"]:
        x = r["measurements"]
        kind = "Smoke" if r["smoke"] else "Timed"
        stops = x["stops"]
        lines.append(f"| {r['model']} | {r['mode']} | {kind} | {r['launches']} | {x['prompt_tokens']:,} | "
                     f"{x['generated_tokens']} | {stops['eos']} | {stops['word']} | {stops['limit']} |")
    lines.extend([
        "", "Input counts include any reused tokens. Smoke commands contribute no timings. The application reports "
        "full prompt lengths, output counts, stops and text. Internal evaluation order, cache hits, token identity "
        "and FP32 score agreement require independent evidence. Results cover only these inputs and conditions.", "",
        "## SHA-256 checksums", "",
        f"* Server `{report['server_sha256']}`",
        f"* CLI `{report['command_sha256']}`",
        f"* Launcher `{report['local_sha256']}`",
        f"* Questions `{report['questions_sha256']}`",
    ])
    for r in report["reports"]:
        lines.append(f"* {r['model']} {r['mode']} {'smoke' if r['smoke'] else 'timed'} `{r['sha256']}`")
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reports", type=Path, nargs="+")
    audit.pins(p)
    p.add_argument("--json", action="store_true")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--out", type=Path, help="Write a new summary")
    mode.add_argument("--check", type=Path, help="Verify an existing summary")
    args = p.parse_args()
    result = collect(args.reports, args)
    text = json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n" if args.json else render(result)
    if args.out:
        with args.out.open("xb") as f:
            f.write(text.encode("utf8"))
    elif args.check:
        need(args.check.read_bytes() == text.encode("utf8"), "Inconsistent report")
        print(f"Verified {len(args.reports)} raw command reports and the comparison")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
