"""Lossless storage for dense prefix proofs, paired request clocks and separate CLI runs."""
import argparse
import gzip
import json
from pathlib import Path

from review import HERE, LABELS, MODELS, SERVER, checksum, evaluate, need, report, sources

RAW = HERE/"raw"
OUTPUTS = ("manifest.json", "summary.json", "summary.md")


def packed(obj):
    return (json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False) + "\n").encode()


def summary_text(results):
    text = ["# Complete prompt blocks on dense Qwen models", "",
            "The study uses mapped Q4_K_M weights, one 2,048-token slot and three CPU workers. "
            "Only verified captures appear below. The [protocol](README.md) separates score "
            "comparisons, server requests and command launches."]
    if results["scores"]:
        text += ["", "## Fixed-output server requests", "",
                 "Blocks matched fresh prefill on every output ID, response digest and full FP32 row "
                 "digest in each score check. Each row contains 151,936 scores. The changed columns "
                 "compare the ordinary automatic cache with fresh prefill. Same history counts "
                 "changed rows up to and including the first differing generated ID per request.", "",
                 "| Model | Check | Output IDs | FP32 values per arm | Blocks reused / later input | "
                 "Automatic reused | Changed rows | Same history | Changed IDs | Changed texts |",
                 "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        timings = []
        for model,cases in results["scores"].items():
            for tag,study in cases.items():
                label = f"dense53-{tag}_{model}"
                t = study["totals"]
                text.append(f'| {model} | [{tag}](raw/{label}.json.gz) | {t["rows"]} | {t["float_values"]:,} | '
                            f'{t["reused"]:,} / {t["later_inputs"]:,} | {t["automatic_reused"]:,} | '
                            f'{t["changed_automatic_scores"]} | {t["changed_same_prefix_scores"]} | '
                            f'{t["changed_automatic_ids"]} | {t["changed_automatic_texts"]} |')
                for record in study["timings"]:
                    lines = list(report.timing_lines(record))
                    lines[0] = f'### [{model} paired timings](raw/dense53-time_{model}.json.gz)'
                    timings.extend(lines)
        text += ["", "Score-run clocks are excluded. Each timing compares eight already tokenized "
                 "requests per launch, including the uncached first prompt. Higher ratios favor reuse."
                 if timings else "No paired server timing is included. Score-run clocks are excluded."]
        if timings:
            text.extend(["", *timings])
    if results["commands"]:
        text += ["", "## Separate command launches", "",
                 "The two commands produced identical JSON Lines within each input. "
                 "Output counts include natural stops. The smoke check has no clock. "
                 "Each timed case includes Python and server startup, generation and shutdown.", "",
                 "| Model | Input | Launches | Input IDs | Generated IDs | EOS | Word | Limit | "
                 "Fresh s | Blocks s | Paired ratio | Wins |", "| --- | --- | ---: | ---: | ---: | ---: | "
                 "---: | ---: | ---: | ---: | ---: | ---: |"]
        for model,cases in results["commands"].items():
            for tag,item in cases.items():
                label = f"dense53cli-{tag}_{model}"
                t = item.get("timing")
                times = (f'{t["recompute_s"]:.3f} | {t["reuse_s"]:.3f} | {t["paired"]:.3f}× | {t["wins"]}/4'
                         if t else "— | — | — | —")
                stop = item["stops"]
                text.append(f'| {model} | [{tag}](raw/{label}.json.gz) | {item["launches"]} | '
                            f'{item["prompt_tokens"]:,} | {item["generated_tokens"]} | '
                            f'{stop["eos"]} | {stop["word"]} | {stop["limit"]} | {times} |')
    return ("\n".join(text).rstrip()+"\n").encode()


def collect(paths):
    pairs = {}
    for p in paths:
        need(p.suffix == ".json" and p.stem in LABELS and p.stem not in pairs, "Wrong input " + p.name)
        pairs[p.stem] = p.read_bytes(), p.with_suffix(".log").read_bytes()
    return pairs


def render(stored, data, summary):
    rows = {}
    for name in LABELS:
        if name in stored:
            blob, log = stored[name]
            rows[name] = dict(bytes=len(data[name][0]), sha256=checksum(data[name][0]),
                              gzip_sha256=checksum(blob), log_sha256=checksum(log))
    files = ("sources.json","review.py","archive.py","test_archive.py")
    return (packed(dict(inputs={k:checksum((HERE/k).read_bytes()) for k in files},reports=rows)),
            packed(summary), summary_text(summary))


def archive(add, complete=False):
    sources()
    outputs = [HERE/k for k in OUTPUTS]
    stored, current = {}, {}
    if RAW.exists() or any(p.exists() for p in outputs):
        files = {p.name for p in RAW.iterdir()}
        for name in LABELS:
            pair = (name+".json.gz",name+".log")
            if files.intersection(pair):
                need(files.issuperset(pair), "Missing console or data for " + name)
                blob, log = ((RAW/k).read_bytes() for k in pair)
                current[name] = gzip.decompress(blob), log
                stored[name] = blob, log
                files.difference_update(pair)
        need(stored and not files, "Empty or unrecognized archive")
        summary = evaluate(current, complete=complete and not add)
        for path,entry in zip(outputs, render(stored,current,summary), strict=True):
            need(path.read_bytes() == entry, "Changed evidence or computed summary " + path.name)
    if add:
        for name,pair in add.items():
            need(name not in current or current[name] == pair, "Refusing changed original " + name)
        current.update(add)
        summary = evaluate(current, complete=complete)
        RAW.mkdir(exist_ok=True)
        for name,(raw,log) in current.items():
            if name not in stored:
                blob = gzip.compress(raw,compresslevel=4,mtime=0)
                need(gzip.decompress(blob) == raw, "Compression error")
                for suffix,content in ((".json.gz",blob),(".log",log)):
                    with (RAW/(name+suffix)).open("xb") as out:
                        out.write(content)
                stored[name] = blob,log
        for path,entry in zip(outputs, render(stored,current,summary), strict=True):
            if not path.exists() or path.read_bytes() != entry:
                path.write_bytes(entry)
    need(current, "Supply the first report with --add")
    return current,summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--source",type=Path,help="Check the patched source and fixture export")
    group.add_argument("--add",type=Path,nargs="+",help="Import original JSONs with same-stem console logs")
    group.add_argument("--fresh",type=Path,nargs="+",help="Verify new JSON and console pairs without import")
    group.add_argument("--extract",type=Path,help="Restore original bytes into a new directory")
    parser.add_argument("--complete",action="store_true",help="Require all 14 records")
    parser.add_argument("--server-sha",help="Expected executable digest for a fresh replay")
    args = parser.parse_args()
    if args.server_sha and not args.fresh:
        parser.error("--server-sha is for --fresh")
    if args.source:
        if args.complete:
            parser.error("--complete applies to reports")
        sources(args.source)
        print("Verified source inputs and dense eligibility changes")
        return
    if args.fresh:
        sources()
        records = collect(args.fresh)
        summary = evaluate(records,args.server_sha or SERVER,args.complete)
    else:
        records,summary = archive(collect(args.add or []),args.complete)
    if args.extract:
        args.extract.mkdir()
        for name,(raw,log) in records.items():
            (args.extract/(name+".json")).write_bytes(raw)
            (args.extract/(name+".log")).write_bytes(log)
    print(f"Verified {len(records)} of {len(LABELS)} original report and console pairs")
    print(summary_text(summary).decode(),end="")


if __name__ == "__main__":
    main()
