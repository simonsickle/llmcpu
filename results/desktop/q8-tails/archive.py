"""Audit the Q8_0 partial-prompt experiment or append original measurements."""
import argparse
from pathlib import Path
from statistics import median

import run
from proof import HERE, MODES, check, digest, parse, patch, proof, transcript, validate

PROFILE = "q8tails54-"
RAW = HERE / "raw"
FILES = ("README.md", "archive.py", "proof.py", "test_archive.py", "revision", "trial.patch",
         "base.sha256", "candidate.sha256", "build.sh", "guard.cpp", "check.sh", "model.cpp", "run.py",
         "native/receipt.json", "native/direct.log.gz")


def read(folder, existing=False):
    result = {}
    for mode in MODES:
        p = folder / (PROFILE + mode + ".json")
        log = p.with_suffix(".log")
        if p.is_file():
            check(log.is_file() and not (p.is_symlink() or log.is_symlink()), "missing or linked evidence")
            result[mode] = (p.read_bytes(), log.read_bytes())
    if existing and folder.exists():
        names = {PROFILE + k + ext for k in result for ext in (".json", ".log")}
        check({p.name for p in folder.iterdir()} == names, "unexpected raw archive contents")
    return result


def merge(stored, incoming):
    check(incoming, "no measurement records")
    for key in incoming.keys() & stored.keys():
        check(incoming[key] == stored[key], "refusing to replace existing " + key)
    return {**stored, **incoming}


def paired(data, n):
    rows = [x for x in data["rows"] if x["kind"] == "trial" and x["round"] >= 0 and x["n"] == n]
    pairs = [sorted(rows[i:i + 2], key=lambda x: x["arm"]) for i in range(0, len(rows), 2)]
    ratio = [x["ns"][0] / y["ns"][0] for x, y in pairs]
    by_order = [median(r for r, pair in zip(ratio, pairs) if pair[0]["place"] == place)
                for place in (0, 1)]
    return ratio, by_order


def ratio_text(ratios):
    return f"{median(ratios):.3f}× ({sum(x > 1 for x in ratios)}/{len(ratios)})"


def report(dataset, binary):
    lines = ["# Qwen3 0.6B Q8_0 prompt measurements", "",
             "[Setup and limits](README.md) · [Native checks](native/receipt.json)", "",
             "A uses the existing remainder path. B permits the padded panel. "
             "The ratio divides A time by B time within the same round. Above one favors B. "
             "The wall times are separate medians. A first and B first split ratios by launch order.", ""]
    seen = {}
    for mode, (lengths, rounds, steps) in MODES.items():
        if mode not in dataset:
            continue
        raw, log = dataset[mode]
        data = parse(raw)
        summary = validate(mode, data, binary)
        check(transcript(data) == log, "transcript differs for " + mode)
        for inp, first in zip(data["rows"][:len(lengths)], data["rows"][len(lengths)::2]):
            n = inp["n"]
            current = (inp["ids"], first["output"][0])
            check(seen.setdefault(n, current) == current, "prompt IDs or first winner changed across runs")
        count = len(lengths) * rounds
        values = len(lengths) * (1 + 2 * rounds) * steps * 151936
        title = {"smoke": "Two-step diagnostic", "main": "Short prompts", "long": "Longer tails"}[mode]
        url = f"raw/{PROFILE}{mode}"
        lines += [f"## [{title}]({url}.json)", "",
                  f"{count} measured pairs and one warm-up pair per length. The driver compared "
                  f"{values:,} FP32 values with each length’s first A result, counting repeated calls. "
                  f"The [console output]({url}.log) omits warm-ups.", "",
                  "| Tokens | A ms | B ms | Ratio (wins) | A first | B first | Tail calls | Accepted |",
                  "|---:|---:|---:|---:|---:|---:|---:|---:|"]
        groups = {}
        for n in lengths:
            ratios, order = paired(data, n)
            t = summary[str(n)]["prompt"]
            check(round(median(ratios), 6) == t["paired"], "paired ratio")
            row = next(x for x in data["rows"] if x["n"] == n and x.get("arm") == 1)
            lines.append(f"| {n} | {t['base_ms']:.3f} | {t['tail_ms']:.3f} | {ratio_text(ratios)} "
                         f"| {order[0]:.3f}× | {order[1]:.3f}× | {row['calls']:,} | {row['panels']:,} |")
            if mode == "main":
                key = "Unchanged controls" if not row["calls"] else ("12–15 tokens" if n < 16 else "28–31 tokens")
                groups.setdefault(key, []).extend(ratios)
        lines.append("")
        if groups:
            lines += ["Each group pools all 32 paired ratios across four lengths.", ""]
            lines += [f"* {name} gave {ratio_text(ratios)}." for name, ratios in groups.items()]
            lines.append("")
        if mode == "smoke":
            lines += ["The second step uses one input token in both arms. Its spread shows variation "
                      "outside the new path. Two pairs are a functional check.", "",
                      "| Tokens | Second step ratio | Two steps combined |",
                      "|---:|---:|---:|"]
            for n in lengths:
                row = summary[str(n)]
                lines.append(f"| {n} | {row['decode']['paired']:.3f}× | {row['compute']['paired']:.3f}× |")
            lines.append("")
    return ("\n".join(lines).rstrip() + "\n").encode()


def outputs(dataset, binary):
    summary = report(dataset, binary)
    hashes = {name: run.sha(HERE / name) for name in FILES}
    hashes["summary.md"] = digest(summary)
    for mode, (raw, log) in dataset.items():
        hashes[f"raw/{PROFILE}{mode}.json"] = digest(raw)
        hashes[f"raw/{PROFILE}{mode}.log"] = digest(log)
    sums = "".join(f"{hashes[n]}  {n}\n" for n in sorted(hashes)).encode()
    return {"summary.md": summary, "SHA256SUMS": sums}


def check_archive(stored, binary):
    for name, content in outputs(stored, binary).items():
        check((HERE / name).read_bytes() == content, "stale file " + name)


def publish(folder, complete):
    binary = proof()
    stored = read(RAW, True)
    if stored or (HERE / "SHA256SUMS").exists() or (HERE / "summary.md").exists():
        check_archive(stored, binary)
    dataset = merge(stored, read(folder)) if folder else stored
    check(dataset and (not complete or dataset.keys() == MODES.keys()), "missing measurements")
    if folder:
        # Validate all incoming data before appending any part of a new record.
        content = outputs(dataset, binary)
        RAW.mkdir(exist_ok=True)
        for mode in dataset.keys() - stored.keys():
            for ext, data in zip((".json", ".log"), dataset[mode]):
                with (RAW / (PROFILE + mode + ext)).open("xb") as out:
                    out.write(data)
        for name, data in content.items():
            (HERE / name).write_bytes(data)
        check_archive(read(RAW, True), binary)
    print("Verified native guards and", ", ".join(k for k in MODES if k in dataset))


def stage(folder):
    proof()
    folder.mkdir()
    for name in (*run.SOURCES, "guard.cpp", "check.sh", "revision"):
        (folder / name).write_bytes((HERE / name).read_bytes())
    (folder / "candidate.patch").write_bytes(patch())
    print("Restored measured patch and inputs in", folder)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--stage", type=Path, help="write the exact measured sources to a new folder")
    group.add_argument("--import-dir", type=Path, help="append original JSON and log pairs")
    p.add_argument("--complete", action="store_true", help="require all three measurement profiles")
    args = p.parse_args()
    if args.stage:
        check(not args.complete, "--complete only applies to archive checks")
        stage(args.stage)
    else:
        publish(args.import_dir, args.complete)
