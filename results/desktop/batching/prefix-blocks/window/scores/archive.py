"""Check and incrementally archive the fixed-output prefix window comparisons."""
import argparse
import gzip
import json
from pathlib import Path

import run as launcher
from proof import ARMS, CLIENT, HERE, MODELS, SERVER, audit, checksum, documents, need, summarize, validate

LABELS = {"window52-proof_"+model:model for model in MODELS}
RAW = HERE / "raw"
FILES = (HERE/"manifest.json", HERE/"summary.json", HERE/"summary.md")


def encode(obj):
    return (json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+"\n").encode()


def command(label):
    return (f'taskset -c 0,2,4 python3 -BuS "$scores/run.py" {LABELS[label]} --repo "$source" '
            f'--binary "$binary" --binary-sha "$server_sha" --out "$out/{label}.json" '
            f'> "$out/{label}.log" 2>&1')


def transcript(summary):
    arms = summary["arms"]
    lines = [f'{name} order {arms[name]["order"]} cached {arms[name]["cached"]}' for name in ARMS]
    return ("\n".join([*lines, summarize(summary)]) + "\n").encode()


def inspect(pairs, server, planner=None, complete=False):
    need(pairs and pairs.keys() <= LABELS.keys(), "Unknown or empty window study")
    if complete:
        need(pairs.keys() == LABELS.keys(), "Both model reports are required")
    results = {}
    for key, model in LABELS.items():
        if key not in pairs:
            continue
        raw, log = pairs[key]
        doc = audit.decode(raw)
        info = validate(doc, server, CLIENT, planner=planner)
        need(info["model"] == model, "Wrong model for " + key)
        need(log is None or log == transcript(info), "Console transcript differs for " + key)
        results[model] = info
    return results


def render(results):
    names = [name for name, _ in documents()]
    lines = ["# Prefix window score checks", "",
             "The same eight raw requests ran in three separate CPU servers per model. "
             "Each cached policy matched fresh prefill on the prompt IDs, all 64 output IDs, "
             "all eight response texts and all 64 full FP32 row hashes in original request order. "
             "The [protocol](README.md) defines the fixed-endpoint bound. These runs contain no timing data."]
    for model, summary in results.items():
        arms = summary["arms"]
        lines += ["", f"## {model}", "",
                  f'[Original evidence](raw/window52-proof_{model}.json.gz) covers '
                  f'{summary["width"]:,} FP32 values per step and {summary["fp32_per_arm"]:,} '
                  "values per policy.", "",
                  "| Policy | Cached prompt tokens | Evaluated prompt tokens | Execution order |",
                  "|---|---:|---:|---|"]
        for key, arm in arms.items():
            order = " → ".join(names[i] for i in arm["order"])
            lines.append(f'| {key} | {arm["cached"]:,} | {arm["evaluated"]:,} | {order} |')
        lines += ["", f'The planner reused {summary["improvement"]:,} more prompt tokens than input order. '
                  f'The fixed-endpoint upper bound was {summary["optimum"]:,} of '
                  f'{summary["input_tokens"]:,} input tokens. The observed window order reached that bound.',
                  "", "| Prefix depth in blocks | Requests sharing the prefix | Forced split | "
                  "Maximum hits | Actual hits |", "|---:|---|---|---:|---:|"]
        for group in summary["prefixes"]:
            requests = ", ".join(names[i] for i in group["rows"])
            forced = "yes" if group["forced_split"] else "no"
            lines.append(f'| {group["depth"]} | {requests} | {forced} | {group["bound"]} | {group["hits"]} |')
    return ("\n".join(lines)+"\n").encode()


def generated(stored, results):
    inputs = ("run.py","proof.py","archive.py","test_scores.py","sources.json","questions.py")
    reports = {}
    for label in LABELS:
        if label in stored:
            encoded, log = stored[label]
            raw = gzip.decompress(encoded)
            reports[label] = dict(bytes=len(raw), sha256=checksum(raw), gzip_sha256=checksum(encoded),
                                  log_sha256=checksum(log) if log is not None else None,
                                  command=command(label))
    manifest = dict(inputs={name:checksum((HERE/name).read_bytes()) for name in inputs}, reports=reports)
    return encode(manifest), encode(results), render(results)


def load(paths):
    pairs = {}
    for path in paths:
        need(path.stem in LABELS and path.stem not in pairs and path.suffix == ".json", "Unexpected capture")
        log = path.with_suffix(".log")
        pairs[path.stem] = (path.read_bytes(), log.read_bytes() if log.is_file() else None)
    return pairs


def existing():
    files = {p.name for p in RAW.iterdir()} if RAW.exists() else set()
    stored, pairs = {}, {}
    for key in LABELS:
        data, log = key+".json.gz", key+".log"
        if data not in files:
            continue
        files.remove(data)
        compressed = (RAW/data).read_bytes()
        console = None
        if log in files:
            files.remove(log)
            console = (RAW/log).read_bytes()
        stored[key] = compressed, console
        pairs[key] = gzip.decompress(compressed), console
    need(not files, "Unrecognized archived file")
    return stored, pairs


def update(paths, planner, complete):
    stored, pairs = existing()
    if stored or any(p.exists() for p in FILES):
        results = inspect(pairs, SERVER, planner, complete and not paths)
        for f, expected in zip(FILES, generated(stored, results), strict=True):
            need(f.read_bytes() == expected, "Changed capture, script or " + f.name)
    else:
        need(paths, "No captures")
    if paths:
        new = load(paths)
        need(all(k not in pairs or pairs[k] == data for k, data in new.items()),
             "An existing capture must stay byte-identical")
        results = inspect({**pairs, **new}, SERVER, planner, complete)
        RAW.mkdir(exist_ok=True)
        for key, (raw, log) in new.items():
            if key in pairs:
                continue
            encoded = gzip.compress(raw, compresslevel=4, mtime=0)
            need(gzip.decompress(encoded) == raw, "Lossless compression failed")
            stored[key] = encoded, log
            for suffix, data in ((".json.gz", encoded), (".log", log)):
                if data is not None:
                    with (RAW/(key+suffix)).open("xb") as f:
                        f.write(data)
        for path, data in zip(FILES, generated(stored, results), strict=True):
            path.write_bytes(data)
        pairs.update(new)
    return pairs, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--add", type=Path, nargs="+", help="Append the original-server reports")
    action.add_argument("--fresh", type=Path, nargs="+", help="Check new captures without changing this study")
    action.add_argument("--commands", action="store_true", help="List both replay commands")
    action.add_argument("--extract", type=Path, help="Recover original bytes in a new directory")
    parser.add_argument("--binary-sha", help="Expected server digest for --fresh")
    parser.add_argument("--complete", action="store_true", help="Require both models")
    parser.add_argument("--repo", type=Path, help="Additionally repeat the measured client's ordering function")
    args = parser.parse_args()
    if args.binary_sha and not args.fresh:
        parser.error("--binary-sha requires --fresh")
    if args.commands:
        if args.complete:
            parser.error("--complete needs captures")
        for label in LABELS:
            print(command(label))
        return
    planner = None
    if args.repo:
        repo = args.repo.resolve(strict=True)
        need(checksum((repo/"scripts/batch_prompts.py").read_bytes()) == CLIENT, "Client differs")
        planner = launcher.load_driver(repo)[1].prefix_order
    if args.fresh:
        pairs = load(args.fresh)
        results = inspect(pairs, args.binary_sha or SERVER, planner, args.complete)
    else:
        pairs, results = update(args.add, planner, args.complete)
    if args.extract:
        args.extract.mkdir()
        for key, (raw, log) in pairs.items():
            (args.extract/(key+".json")).write_bytes(raw)
            if log is not None:
                (args.extract/(key+".log")).write_bytes(log)
    for info in results.values():
        print(summarize(info))


if __name__ == "__main__":
    main()
