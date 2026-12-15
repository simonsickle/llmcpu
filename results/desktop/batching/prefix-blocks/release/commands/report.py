"""Rebuild an offline comparison of verified JSONL command reports."""
import argparse
import json
from pathlib import Path

import validate as v
from validate import need


def collect(paths, server=v.SERVER, profile="reuse51", complete=False):
    runs = {}
    for path in paths:
        sha, doc = v.load(path, server, profile)
        m = doc["meta"]
        kind = "smoke" if m["smoke"] else "raw" if m["raw"] else "chat"
        key = m["model"], kind
        need(key not in runs, "Duplicate model and command mode")
        runs[key] = (sha, doc)
    need(runs, "No verified commands")
    if complete:
        need(set(runs) == {(model, k) for model in v.MODELS for k in ("smoke", "raw", "chat")},
             "Missing smoke or paired results for one or both models")
    for model in v.MODELS:
        if (model, "chat") not in runs:
            continue
        chat = runs[model, "chat"][1]["answers"]
        if (model, "smoke") in runs:
            smoke = runs[model, "smoke"][1]["answers"]
            v.same(chat[:2], smoke[:2], "Different answers for identical smoke and timed chat inputs")
        if (model, "raw") in runs:
            raw = runs[model, "raw"][1]["answers"]
            extra = {x["prompt_tokens"]-y["prompt_tokens"] for x, y in zip(chat, raw, strict=True)}
            need(len(extra) == 1 and min(extra) > 0, "Inconsistent chat-template token counts")
    return runs


def summarize(runs):
    records = []
    for (model, kind), (sha, doc) in sorted(runs.items()):
        launch = doc["launches"][0]
        records.append(dict(model=model, kind=kind, report_sha256=sha, launches=len(doc["launches"]),
                            stdout_sha256=launch["stdout_sha256"], stdin_sha256=doc["meta"]["stdin_sha256"],
                            model_sha256=doc["meta"]["model_sha256"], summary=doc["summary"]))
    meta = next(iter(runs.values()))[1]["meta"]
    return dict(server_sha256=meta["server_sha256"], profile=meta["profile"],
                source_sha256=meta["source_sha256"], records=records)


def render(summary):
    records = summary["records"]
    trials = [r for r in records if r["kind"] != "smoke"]
    smoke = [r for r in records if r["kind"] == "smoke"]
    lines = [
        "# Reusing a directory in a CPU prompt queue", "",
        "Each command starts a new Python process and a new CPU server with mapped weights. "
        "Both modes use one 2,048-token slot, 256-token microbatches and three workers on CPUs 0, 2 and 4. "
        "Recompute processes every prompt from scratch. Reuse keeps only whole blocks shared with the immediately "
        "preceding prompt and leaves each prompt’s final token out of the cache.", "",
        "All commands in a comparison emitted byte-identical JSON Lines in input order. "
        "The CLI validates the server’s cached and processed counts against the tokenized input on each request. "
        "The archive records full prompt lengths, answer strings, stop reasons and output lengths. It does not "
        "contain token IDs, cache counts, logits or per-kernel traces. It cannot verify factual accuracy or a "
        "particular instruction set.", "",
    ]
    if trials:
        lines.extend([
            "## Time for eight directory questions", "",
            "| Model | Input | Recompute s | Reuse s | Paired ratio | Faster pairs | Saved s |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ])
        for r in trials:
            x = r["summary"]["timing"]
            lines.append(f"| {r['model']} | {r['kind']} | {x['recompute_s']:.3f} | {x['reuse_s']:.3f} | "
                         f"{x['paired']:.3f}× | {x['wins']}/4 | {x['median_saved_s']:+.3f} |")
        lines.extend([
            "", "Each elapsed time runs from starting the CLI through process exit. It includes model startup, "
            "the first uncached question, template application in chat mode, tokenization, generation, output and shutdown. "
            "The harness hashes the model, server, scripts and fixtures before every launch, outside the timer. "
            "The resulting file reads can warm the operating system’s page cache.", "",
            "A is recompute and B is reuse. Launch pairs run AB, BA, BA, AB. The ratio divides A time by B time "
            "within each pair. Above one favors reuse. Times, ratios and seconds saved are separate medians. "
            "The four-launch checks divide total A seconds by total B seconds across each two adjacent pairs. "
            "Four pairs on one host give a limited view of variation.", "",
            "| Model | Input | Pair ratios in order | A first | B first | Four-launch ratios |",
            "| --- | --- | --- | ---: | ---: | --- |",
        ])
        for r in trials:
            x = r["summary"]["timing"]
            pairs = ", ".join(f"{q:.3f}×" for q in x["ratios"])
            blocks = ", ".join(f"{q:.3f}×" for q in x["four_launch_ratios"])
            lines.append(f"| {r['model']} | {r['kind']} | {pairs} | {x['recompute_first']:.3f}× | "
                         f"{x['reuse_first']:.3f}× | {blocks} |")
        lines.append("")
    if smoke:
        lines.extend([
            "## Untimed chat checks", "",
            "Each smoke test ran two commands with the first two directory questions, a short unrelated question, "
            "then the first directory question again. The repeated answer, stop and counts matched even after the "
            "unrelated prompt. Each smoke run is separate from the timing trials.", "",
        ])
    lines.extend([
        "## Work per command", "",
        "Greedy generation stopped naturally or at the eight-token cap. The input totals include every prompt "
        "token, including any reused prefix. Each row describes one command, independent of the launch count.", "",
        "| Model | Input | Launches | Input tokens | Output tokens | EOS | Stop word | Limit |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in records:
        s = r["summary"]
        stops = s["stops"]
        lines.append(f"| {r['model']} | {r['kind']} | {r['launches']} | {s['prompt_tokens']:,} | "
                     f"{s['generated_tokens']} | {stops['eos']} | {stops['word']} | {stops['limit']} |")
    lines.extend(["", "## Record checksums", "",
                  f"The `{summary['profile']}` launcher used server SHA-256 `{summary['server_sha256']}`.", ""])
    for r in records:
        lines.append(f"* {r['model']} {r['kind']} report SHA-256 is `{r['report_sha256']}`.")
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reports", type=Path, nargs="+")
    p.add_argument("--server-sha", default=v.SERVER, help="Explicit digest for a local rebuild")
    p.add_argument("--profile", choices=v.PROFILES, default="reuse51")
    p.add_argument("--complete", action="store_true", help="Require raw, chat and smoke for both models")
    p.add_argument("--json", action="store_true")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check", type=Path, help="Verify an existing summary byte for byte")
    mode.add_argument("--out", type=Path, help="Write a new summary")
    a = p.parse_args()
    summary = summarize(collect(a.reports, a.server_sha, a.profile, a.complete))
    text = json.dumps(summary, sort_keys=True, indent=2, allow_nan=False) + "\n" if a.json else render(summary)
    if a.check:
        need(a.check.read_bytes() == text.encode("utf8"), "Summary does not match command reports")
        print(f"Verified {len(a.reports)} command reports and the summary")
    elif a.out:
        with a.out.open("xb") as f:
            f.write(text.encode("utf8"))
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
