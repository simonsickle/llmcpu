"""Verify one-slot production prefix reports, retain raw captures or check a fresh replay."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
META = json.loads((HERE / "sources.json").read_bytes())
STUDY = next(root / "results/desktop/batching/prefix-blocks" for root in HERE.parents
             if (root / "results/desktop/batching/prefix-blocks/audit.py").is_file())
RAW = HERE / "raw"
SERVER = META["server_sha256"]
MODELS = tuple(META["models"])
# The measured launchers and the independent offline checker are shared
# with the initial experiment. Pin the helper bytes before importing them.
for name, expected in META["study_sha256"].items():
    if sha256((STUDY / name).read_bytes()).hexdigest() != expected:
        raise ValueError("Changed study input " + name)
sys.path.insert(0, str(STUDY))
import audit
import report
import scenarios
from audit import need

# The exact job names define the protocol. A restricted-ISA proof cannot
# stand in for an unrestricted one, even when both have identical prompts.
KINDS = ("directory", "edges", "avx2", "time")
LABELS = {f"reuse51-{kind}_{model}":(model, kind) for model in MODELS for kind in KINDS}
BOUNDARIES = [0, 0, 0, 256, 256, 256, 256, 512, 512, 768, 512, 512, 256, 256]


def checksum(raw):
    return sha256(raw).hexdigest()


def packed(obj):
    return (json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()


def source_check(repo, state):
    for path, sides in META["source_edits"].items():
        target = repo / path
        want = sides[state]
        need(not target.exists() if want is None else checksum(target.read_bytes()) == want,
             f"Source mismatch for {path} ({state})")
    for path, want in META["helper_sha256"].items():
        need(checksum((repo / path).read_bytes()) == want, "Changed helper " + path)


def check_identity():
    need(checksum(scenarios.SOURCE.read_bytes()) == META["fixture_sha256"], "Changed staff directory")
    need(audit.digest(scenarios.documents()) == audit.QUESTIONS, "Changed prompts")
    for model in MODELS:
        m = META["models"][model]
        need(audit.MODELS[model] == (m["width"], m["sha256"]), "Wrong model identity")


def command(label):
    model, kind = LABELS[label]
    profile = "edges" if kind == "edges" else "directory"
    steps = 3 if kind == "edges" else 8
    mode = (f'--proof "$out/reuse51-directory_{model}.json" --rounds 4'
            if kind == "time" else ("--avx2 --scores" if kind == "avx2" else "--scores"))
    return (f'taskset -c 0,2,4 python3 -BuS "$study/run.py" {model} --repo "$source" '
            f'--binary "$binary" --weights mapped {mode} --steps {steps} --scenario {profile} '
            f'--out "$out/{label}.json" > "$out/{label}.log" 2>&1')


def transcript(doc):
    lines = []
    gold = None
    for index, group in enumerate(doc["rounds"], 1):
        for arm, data in group.items():
            rows = data["rows"]
            if doc["scores"]:
                for r in rows:
                    lines.append(f'{arm} {r["name"]} {len(r["ids"])} {r["cache_n"]} '
                                 f'{r["prompt_n"]} {audit.digest(r["tokens"])[:10]}')
            signature = [audit.signature(r, doc["scores"]) for r in rows]
            if gold is None:
                gold = signature
            changed = sum(x != y for x, y in zip(signature, gold, strict=True))
            total = sum(r["cache_n"] for r in rows)
            lines.append(f'{index} {arm} {data["wall_s"]:.3f}s {total} cached {changed} changed rows')
    return ("\n".join(lines) + "\n").encode()


def check_label(label, doc):
    model, kind = LABELS[label]
    m = doc["meta"]
    need(m["model"] == model and m["weights"] == "mapped", "Wrong model or layout for " + label)
    need(m["avx2"] == (kind == "avx2") and doc["scores"] == (kind != "time"),
         "Wrong ISA or score mode for " + label)
    expected = ("edges", 3) if kind == "edges" else ("directory", 8)
    need((m["scenario"], m["steps"]) == expected, "Wrong fixture or output budget for " + label)
    need(len(doc["rounds"]) == (4 if kind == "time" else 1), "Incomplete launch schedule")
    if kind == "edges":
        actual = [r["cache_n"] for r in doc["rounds"][0]["blocks"]["rows"]]
        need(actual == BOUNDARIES, "Boundary decision changed")


def prefix_changes(group):
    # Changes through the first changed ID compare the same histories.
    # Subsequent differences may simply reflect an earlier changed answer.
    count = 0
    for f, a in zip(group["fresh"]["rows"], group["automatic"]["rows"], strict=True):
        pairs = list(zip(f["tokens"], a["tokens"], strict=True))
        first = next((i for i, (x, y) in enumerate(pairs) if x != y), len(pairs))
        diffs = [i for i, (x, y) in enumerate(zip(f["scores"], a["scores"], strict=True)) if x != y]
        need(first == len(pairs) or first in diffs, "Changed greedy ID with identical scores")
        count += sum(i <= first for i in diffs)
    return count


def evaluate(data, server, complete=False):
    """Accept only complete reports. Pair each timing with its exact score bytes."""
    need(data and data.keys() <= LABELS.keys(), "Empty study or unknown label")
    if complete:
        need(data.keys() == LABELS.keys(), "Missing " + ", ".join(sorted(LABELS.keys() - data.keys())))
    records = audit.from_bytes((pair[0] for pair in data.values()), server=server)
    by_name = {}
    for label, (raw, log) in data.items():
        h = checksum(raw)
        doc = records[h]
        check_label(label, doc)
        need(transcript(doc) == log, "Console does not match " + label)
        model, kind = LABELS[label]
        by_name[model, kind] = (h, doc)
    summary = {}
    for model in MODELS:
        timing = by_name.get((model, "time"))
        cases = {}
        for kind in KINDS[:-1]:
            if (model, kind) not in by_name:
                continue
            h, proof = by_name[model, kind]
            paired = []
            if timing and kind == "directory":
                need(timing[1]["proof_sha256"] == h, "Timing needs this model's unrestricted directory proof")
                paired.append(timing)
            s = report.study(h, proof, paired)
            s["totals"]["changed_same_prefix_scores"] = prefix_changes(proof["rounds"][0])
            cases[kind] = s
        if timing:
            need("directory" in cases, "Missing unrestricted directory scores")
        if cases:
            summary[model] = cases
    return summary


def render(summary):
    lines = ["# Complete 256-token blocks on the production CPU server", "",
             "All comparisons use one slot, mapped weights and three workers. Each Blocks run matched "
             "fresh prefill on every output ID, text digest and full FP32 score-row digest. "
             "Each row covers the entire vocabulary. Automatic is the ordinary prefix cache. "
             "Its changes are relative to fresh prefill. The same-prefix subset includes the first changed ID.",
             "", "Only time records contribute elapsed times. [Protocol and limitations](README.md)."]
    for model, cases in summary.items():
        cfg = META["models"][model]
        lines += ["", f'## {model} · {cfg["width"]:,} scores per output', "",
                  "| Proof | Requests | IDs | FP32 values per arm | Blocks reused / later input | "
                  "Automatic reused | Changed score rows | Same prefix | Changed IDs | Changed texts |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for kind, study in cases.items():
            t = study["totals"]
            label = f"reuse51-{kind}_{model}"
            lines.append(f'| [{kind}](raw/{label}.json.gz) | {len(study["requests"])} | {t["rows"]} | '
                         f'{t["float_values"]:,} | {t["reused"]:,} / {t["later_inputs"]:,} | '
                         f'{t["automatic_reused"]:,} | {t["changed_automatic_scores"]} | '
                         f'{t["changed_same_prefix_scores"]} | {t["changed_automatic_ids"]} | '
                         f'{t["changed_automatic_texts"]} |')
        times = cases.get("directory", {}).get("timings", [])
        if not times:
            lines += ["", "No paired timing record for this model yet."]
        for timed in times:
            total = timed["measurements"]["all"]
            lines += ["", f'[Four timing pairs](raw/reuse51-time_{model}.json.gz) covered eight requests '
                      f'per launch, including the uncached first request. The median fresh / Blocks '
                      f'wall-time ratio was **{total["median"]:.3f}×**. Blocks finished sooner in '
                      f'{total["wins"]} of {total["pairs"]} pairs.', ""]
            lines.extend(report.timing_lines(timed))
    return ("\n".join(lines).rstrip()+"\n").encode()


def binding(stored):
    entries = {}
    for name in LABELS:
        if name not in stored:
            continue
        compressed, log = stored[name]
        raw = gzip.decompress(compressed)
        entries[name] = dict(bytes=len(raw), sha256=checksum(raw), gzip_sha256=checksum(compressed),
                             log_sha256=checksum(log), command=command(name))
    files = ("verify.py", "test_release.py", "sources.json")
    return packed(dict(inputs={p:checksum((HERE/p).read_bytes()) for p in files}, reports=entries))


def stored_pairs():
    rows = {}
    if not RAW.is_dir():
        return rows
    found = {p.name for p in RAW.iterdir()}
    for label in LABELS:
        report_file, log = f"{label}.json.gz", f"{label}.log"
        if report_file in found:
            need(log in found, "Missing transcript " + label)
            rows[label] = ((RAW/report_file).read_bytes(), (RAW/log).read_bytes())
            found -= {report_file, log}
    need(not found, "Unrecognized archive entries")
    return rows


def read_pairs(paths):
    data = {}
    for p in paths:
        need(p.suffix == ".json" and p.stem in LABELS and p.stem not in data, "Unexpected input " + p.name)
        data[p.stem] = (p.read_bytes(), p.with_suffix(".log").read_bytes())
    return data


def archive(paths, complete):
    stored = stored_pairs()
    current = {name:(gzip.decompress(raw), log) for name, (raw, log) in stored.items()}
    files = [HERE/name for name in ("manifest.json", "summary.json", "summary.md")]
    if stored or any(p.exists() for p in files):
        need(all(p.is_file() for p in files), "Missing generated file")
        need(files[0].read_bytes() == binding(stored), "Capture, input or manifest changed")
        previous = evaluate(current, SERVER, complete and not paths)
        need(files[1].read_bytes() == packed(previous) and files[2].read_bytes() == render(previous),
             "Stale report summary")
    else:
        need(paths, "No records yet")
    if paths:
        additions = read_pairs(paths)
        need(all(k not in current or current[k] == pair for k, pair in additions.items()),
             "Refusing to replace an archived record")
        merged = {**current, **additions}
        previous = evaluate(merged, SERVER, complete)
        RAW.mkdir(exist_ok=True)
        for label, (raw, log) in additions.items():
            if label in current:
                continue
            encoded = gzip.compress(raw, compresslevel=4, mtime=0)
            need(gzip.decompress(encoded) == raw, "Compression failed")
            for suffix, payload in ((".json.gz", encoded), (".log", log)):
                with (RAW/(label+suffix)).open("xb") as stream:
                    stream.write(payload)
            stored[label] = (encoded, log)
        for p, value in zip(files, (binding(stored), packed(previous), render(previous)), strict=True):
            p.write_bytes(value)
        current = merged
    return current, previous


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--add", type=Path, nargs="+", help="Add measured JSON files and adjacent logs")
    action.add_argument("--extract", type=Path, help="Extract verified original bytes into a new directory")
    action.add_argument("--fresh", type=Path, nargs="+", help="Verify separate JSON/log pairs without adding")
    action.add_argument("--commands", action="store_true", help="Print the full eight-run replay plan")
    action.add_argument("--base", type=Path, help="Verify input files in a clean base export")
    action.add_argument("--source", type=Path, help="Verify edited sources and imported request helpers")
    parser.add_argument("--complete", action="store_true", help="Require all eight real study labels")
    parser.add_argument("--server-sha", help="Expected SHA-256 for a new --fresh replay")
    args = parser.parse_args()
    check_identity()
    if args.server_sha and not args.fresh:
        parser.error("--server-sha requires --fresh")
    if args.base or args.source or args.commands:
        if args.complete:
            parser.error("--complete requires records")
        if args.commands:
            for name in LABELS:
                print(command(name))
        else:
            source_check(args.base or args.source, "before" if args.base else "after")
            print("Verified source inputs")
        return
    if args.fresh:
        data = read_pairs(args.fresh)
        summary = evaluate(data, args.server_sha or SERVER, args.complete)
    else:
        data, summary = archive(args.add, args.complete)
    if args.extract:
        args.extract.mkdir()
        for label, (raw, log) in data.items():
            (args.extract/(label+".json")).write_bytes(raw)
            (args.extract/(label+".log")).write_bytes(log)
    print(f"Verified {len(data)} of {len(LABELS)} report and transcript pairs")
    print(render(summary).decode(), end="")


if __name__ == "__main__":
    main()
