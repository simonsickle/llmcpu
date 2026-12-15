"""Rebuild public read-hint evidence from completed score reports and balanced timing reports."""
import argparse
from pathlib import Path
from statistics import median

from audit import read_checked
from protocol import (ARMS, HERE, HINT, check_hint, digest, legacy, load, require,
                      validate_sources)


def label(h):
    suffix = h["kind"] if h["kind"] != "timing" else h["prompt"] + "-" + str(len(h["order"]))
    return "-".join([h["model"], h["weights"], "cold" if h["drop_gguf"] else "nodrop", suffix]) + ".json"


def table(headings, rows):
    def line(cells):
        return "| " + " | ".join(map(str, cells)) + " |"
    return "\n".join(map(line, [headings, ["---"] + ["---:"] * (len(headings)-1), *rows]))


def gain(pair, key, n):
    return f"{pair[key]['median']:.3f}× ({pair[key]['wins']}/{n})"


def render(data):
    scores, times, phases, orders, bins = [], [], [], [], set()
    for filename, report in data.items():
        h = report["header"]
        groups = report["rounds"]
        bins.add((h["checker_sha256"], h["server_sha256"]))
        name = f"[{filename[:-5]}](raw/{filename})"
        if h["kind"] != "timing":
            score = groups[0]["off"]["scores"]
            _, end, start = check_hint(groups[0]["early"]["hint"], h["model"], "early")
            scores.append([name, score["positions"], f"{score['logits']:,}", f"{end-start:,}"])
            continue
        n = len(groups)
        m = report["summary"]
        first = m["early_over_off"]
        times.append([name, gain(first, "launch_wall_s", n), gain(m["early_over_late"], "launch_wall_s", n),
                      gain(m["late_over_off"], "launch_wall_s", n), gain(first, "launch_ttft_s", n),
                      gain(first, "repeat_wall_s", n)])
        for base, trial in (("off", "early"), ("late", "early"), ("off", "late")):
            ratio = m[trial + "_over_" + base]["launch_wall_s"]
            saved = [(g[base]["launch"]["wall_s"] - g[trial]["launch"]["wall_s"]) * 1000 for g in groups]
            orders.append([filename[:-5], trial + " vs " + base,
                           f"{ratio['base_first']:.3f}×", f"{ratio['target_first']:.3f}×",
                           f"{median(saved):+.1f}", f"{min(saved):+.1f}", f"{max(saved):+.1f}"])
        for arm in ARMS:
            rows = [g[arm] for g in groups]
            def med(key, unit=1):
                return median(key(r) / unit for r in rows)
            phases.append([filename[:-5], arm,
                           f"{med(lambda r:r['setup_s']):.3f}",
                           f"{med(lambda r:r['launch']['ttft_s']):.3f}",
                           f"{med(lambda r:r['launch']['wall_s']):.3f}",
                           f"{med(lambda r:r['first']['wall_s']):.3f}",
                           f"{med(lambda r:r['repeat']['wall_s']):.3f}",
                           f"{med(lambda r:r['ready']['read_bytes'], 1<<20):.1f}",
                           f"{med(lambda r:r['launch']['read_bytes'], 1<<20):.1f}",
                           f"{med(lambda r:r['launch']['major_faults']):g}",
                           f"{med(lambda r:int(HINT.fullmatch(r['hint'])[9]), 10**6):.3f}"])
    require(len(bins) == 1 and scores, "Require one runtime pair and at least one score report")
    checker, server = bins.pop()
    lines = ["# Linux output-hint results", "",
             f"Checker SHA-256 `{checker}`", "", f"Server SHA-256 `{server}`", "",
             "All three settings matched their pinned score references. The final column gives the requested "
             "logical byte count per enabled arm. The control issued no output hints.", "",
             table(["Score trial", "Positions", "FP32 scores per arm", "Hint bytes"], scores)]
    if times:
        lines += ["", "## Paired elapsed times", "",
                  "Each ratio uses control time divided by trial time in the same round. Above one favors "
                  "the named trial. Parentheses count wins. The first three comparisons cover launch through "
                  "the first complete response. TTFT starts at launch. The last two columns compare early to off.",
                  "", table(["Trial", "Early vs off", "Early vs late", "Late vs off", "TTFT", "Repeat"], times),
                  "", "## Does launch order matter?", "",
                  "For each pair, half the rounds put the control earlier and half put the trial earlier. "
                  "The two ratios are medians for those subsets. The last three columns cover all rounds. "
                  "They show milliseconds saved from launch through the first answer. Negative values mean "
                  "the trial took longer.", "",
                  table(["Trial set", "Trial vs control", "Control earlier", "Trial earlier",
                         "Median ms", "Worst ms", "Best ms"], orders),
                  "", "## Per-arm medians", "",
                  "Times are in seconds, except for the advice loop in milliseconds. I/O columns report "
                  "cumulative process read bytes in MiB by the ready and first-answer samples. Ready follows "
                  "the client’s tokenizer probe. A zero off-arm submission count can still have clock overhead.",
                  "", table(["Trial", "Arm", "Setup", "TTFT", "Launch to finish", "First request", "Repeat",
                             "Ready MiB", "Finish MiB", "Major faults", "Hint ms"], phases)]
    else:
        lines += ["", "These are score checks only. No timing comparison is available."]
    return "\n".join(lines) + "\n"


def collect(files, export):
    validate_sources()
    legacy()
    raw = HERE / "raw"
    by_sha = {digest(p): p for p in files}
    require(len(by_sha) == len(files), "Repeated file")
    records, ranges, answers, sources = {}, {}, {}, {}
    for path in files:
        header = load(path)["header"]
        proof = by_sha.get(header["proof_sha256"])
        record = read_checked(path, proof, detached=not export)
        require(record["header"] == header and by_sha.get(digest(path)) == path, "Source changed")
        name = label(header)
        require(name not in records, "Two reports with the same configuration")
        records[name] = record
        sources[name] = path
        dest = raw / name
        if dest.exists() or not export:
            require(dest.read_bytes() == path.read_bytes(), "Recorded report changed")
        area = check_hint(record["rounds"][0]["off"]["hint"], header["model"], "off")
        require(ranges.setdefault(header["model"], area) == area, "Region changed between reports")
        if header["kind"] == "timing":
            row = record["rounds"][0]["off"]
            answer = (row["input_sha256"], row["first"]["output_sha256"])
            key = header["model"], header["prompt"]
            require(answers.setdefault(key, answer) == answer, "Answer changed between readers")
    require(set(p.name for p in raw.glob("*.json")) <= set(records), "Stale reports")
    records = dict(sorted(records.items()))
    if export:
        render(records)   # Check cross-report constraints before creating any files.
        raw.mkdir(exist_ok=True)
        for name, path in sources.items():
            dest = raw / name
            if not dest.exists():
                with dest.open("xb") as target:
                    target.write(path.read_bytes())
            require(by_sha.get(digest(dest)) == path, "Source or recorded report changed")
    return records, "".join(f"{digest(raw / name)}  raw/{name}\n" for name in records)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--collect", type=Path, nargs="+", help="Export completed trials with their companion .rows")
    a = p.parse_args()
    files = a.collect or sorted((HERE / "raw").glob("*.json"))
    require(files, "Supply one or more score reports")
    records, hashes = collect(files, bool(a.collect))
    for name, text in (("findings.md", render(records)), ("SHA256SUMS", hashes)):
        dest = HERE / name
        if a.collect:
            dest.write_text(text, encoding="utf-8")
        require(dest.read_text(encoding="utf-8") == text, "Changed " + name)
    print("Validated", len(records), "projection reports,",
          sum(d["header"]["kind"]=="timing" for d in records.values()), "timing trials")


if __name__ == "__main__":
    main()
