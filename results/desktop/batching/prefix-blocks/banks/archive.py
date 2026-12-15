"""Validate existing prefix-bank evidence or import new immutable captures."""
import argparse
import gzip
import json
from pathlib import Path
from statistics import median

from verify import HERE, LABELS, MODELS, SERVER, audit, checksum, need, sources, transcript, validate

RAW = HERE / "raw"
META = ("manifest.json", "summary.json", "summary.md")
HELPERS = ("verify.py", "archive.py", "sources.json", "test_banks.py", "candidate.patch.gz")


def encode(data):
    return (json.dumps(data, indent=2, allow_nan=False) + "\n").encode()


def measure(groups, field):
    a = [field(g["adjacent"]) for g in groups]
    b = [field(g["banks"]) for g in groups]
    ratios = [x/y for x,y in zip(a,b,strict=True)]
    return dict(adjacent=median(a), banks=median(b), ratios=ratios, paired=median(ratios),
                adjacent_first=median((ratios[0],ratios[3])), banks_first=median(ratios[1:3]),
                opposite_orders=[sum(a[i:i+2])/sum(b[i:i+2]) for i in (0,2)],
                wins=sum(x>1 for x in ratios))


def describe(doc):
    rounds = doc["rounds"]
    data = {}
    for policy in rounds[0]:
        launches = [r[policy] for r in rounds]
        run = launches[0]
        rows = run["rows"]
        data[policy] = dict(slots=[r["slot"] for r in rows], hits=[r["cache_n"] for r in rows],
                            cached=sum(r["cache_n"] for r in rows), computed=sum(r["prompt_n"] for r in rows),
                            kv_bytes_per_bank=run["bank_bytes"],
                            peak_kib=[r["final_kib"]["VmHWM"] for r in launches])
    meta = doc["meta"]
    count = len(rows) * meta["steps"]
    info = dict(model=meta["model"], steps=meta["steps"], requests=len(rows), outputs_per_queue=count,
                fp32_per_arm=(count * meta["width"] if doc["scores"] else 0),
                proof_sha256=doc["proof_sha256"], policies=data)
    if not doc["scores"]:
        info["timing"] = {
            "queue": measure(rounds, lambda r: r["wall_s"]),
            "first_tokens": measure(rounds, lambda r: sum(y["ttft_s"] for y in r["rows"])),
            "setup": measure(rounds, lambda r: r["setup_s"]),
        }
        info["extra_peak_kib"] = [
            g["banks"]["final_kib"]["VmHWM"] - g["adjacent"]["final_kib"]["VmHWM"] for g in rounds]
    return info


def evaluate(data, server=SERVER, complete=False):
    need(data and data.keys() <= LABELS.keys(), "Missing or unknown reports")
    if complete:
        need(data.keys() == LABELS.keys(), "Missing " + ", ".join(sorted(LABELS.keys() - data.keys())))
    summary = {}
    for name, (case, model) in LABELS.items():
        if name not in data:
            continue
        raw, log = data[name]
        item = audit.decode(raw)
        proof = None
        if case == "time":
            control = name.replace("-time-", "-directory-")
            need(control in data, "Supply the original directory proof with the timing")
            proof = data[control][0]
        validate(name, item, server, proof)
        need(log == transcript(item), "Console bytes differ for " + name)
        summary[name] = describe(item)
    return summary


def render(summary):
    lines = ["# Live prefix banks on three CPU workers", "",
             "Only the [checks](README.md) with original captures below are included. Each queue reads "
             "and finishes one request at a time. The adjacent policy keeps the last prompt. Banks "
             "keeps up to three prompts in separate KV streams. All policies share the same CPU model "
             "and worker settings within each comparison.", "",
             "## Correctness and memory", "",
             "Both cached policies matched fresh prefill on all input IDs, output IDs, response digests "
             "and full FP32 row digests in every listed score check. Each memory reading is the process "
             "peak for the indicated arm of that score check. The prompt and score timers are excluded.",
             "", "| Model | Check | Output IDs | FP32 values per arm | Cached, adjacent | Cached, banks | "
             "Computed, adjacent | Computed, banks | Peak MiB, adjacent | Peak MiB, banks |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name, item in summary.items():
        if "timing" in item:
            continue
        case, model = LABELS[name]
        a,b = (item["policies"][k] for k in ("adjacent","banks"))
        lines.append(f'| {model} | [{case}](raw/{name}.json.gz) | {item["outputs_per_queue"]} | '
                     f'{item["fp32_per_arm"]:,} | {a["cached"]:,} | {b["cached"]:,} | '
                     f'{a["computed"]:,} | {b["computed"]:,} | {a["peak_kib"][0]/1024:.1f} | '
                     f'{b["peak_kib"][0]/1024:.1f} |')
    lines += ["", "## Four paired launches per policy", ""]
    timed = [(name,item) for name,item in summary.items() if "timing" in item]
    if not timed:
        return ("\n".join(lines+["No timing record is included."])+"\n").encode()
    lines += ["The queue timer starts just before tokenizing the first prompt and includes all replies. "
              "First tokens sums the eight request-to-first-token waits, excluding tokenization. "
              "Server setup is separate. Ratios divide adjacent seconds by bank seconds within each "
              "round. Above one favors banks. The two arm medians are independent of the median paired "
              "ratio. All clock samples and both order splits are retained.", "",
              "| Model | Phase | Adjacent s | Banks s | Ratio | Wins | Adjacent first | Banks first |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name,item in timed:
        for key,x in item["timing"].items():
            phase = key.replace("_"," ")
            lines.append(f'| {item["model"]} | [{phase}](raw/{name}.json.gz) | {x["adjacent"]:.3f} | '
                         f'{x["banks"]:.3f} | {x["paired"]:.3f}× | {x["wins"]}/4 | '
                         f'{x["adjacent_first"]:.3f}× | {x["banks_first"]:.3f}× |')
    lines += ["", "Median additional process peak memory in the timed pairs", ""]
    for _,item in timed:
        lines.append(f'- {item["model"]} used {median(item["extra_peak_kib"])/1024:+.1f} MiB.')
    return ("\n".join(lines)+"\n").encode()


def bindings(stored):
    report = {}
    for label in LABELS:
        if label not in stored:
            continue
        raw, log = stored[label]
        report[label] = {
            "json_sha256":checksum(gzip.decompress(raw)), "log_sha256":checksum(gzip.decompress(log)),
            "json_gzip_sha256":checksum(raw), "log_gzip_sha256":checksum(log)}
    return encode(dict(inputs={k:checksum((HERE/k).read_bytes()) for k in HELPERS}, reports=report))


def collect(paths):
    data = {}
    for path in paths:
        need(path.suffix == ".json" and path.stem in LABELS and path.stem not in data,
             "Invalid input filename " + path.name)
        data[path.stem] = path.read_bytes(), path.with_suffix(".log").read_bytes()
    return data


def outputs(stored, summary):
    return (bindings(stored), encode(summary), render(summary))


def archive(additions, complete):
    sources()
    stored = {}
    paths = [HERE/name for name in META]
    if RAW.exists() or any(p.exists() for p in paths):
        files = {p.name for p in RAW.iterdir()}
        for key in LABELS:
            names = (key+".json.gz", key+".log.gz")
            if files.intersection(names):
                need(files.issuperset(names), "Missing pair " + key)
                stored[key] = tuple((RAW/name).read_bytes() for name in names)
                files.difference_update(names)
        need(stored and not files, "Missing captures or unknown files")
        need(paths[0].read_bytes() == bindings(stored), "A recorded input or report changed")
    existing = {key:tuple(map(gzip.decompress, pair)) for key,pair in stored.items()}
    if existing:
        summary = evaluate(existing, complete=complete and not additions)
        need(paths[1].read_bytes() == encode(summary) and paths[2].read_bytes() == render(summary),
             "Stale summary")
    if additions:
        for label, pair in additions.items():
            need(label not in existing or existing[label] == pair, "Refusing changed capture " + label)
        data = {**existing, **additions}
        summary = evaluate(data, complete=complete)
        RAW.mkdir(exist_ok=True)
        for label,pair in data.items():
            if label in existing:
                continue
            blobs = tuple(gzip.compress(raw, compresslevel=4, mtime=0) for raw in pair)
            need(tuple(map(gzip.decompress, blobs)) == pair, "Lossy compression")
            for suffix,blob in zip((".json.gz",".log.gz"), blobs, strict=True):
                with (RAW/(label+suffix)).open("xb") as stream:
                    stream.write(blob)
            stored[label] = blobs
        for path,blob in zip(paths, outputs(stored,summary), strict=True):
            if not path.exists() or path.read_bytes() != blob:
                path.write_bytes(blob)
        existing = data
    need(existing, "Supply a first recording with --add")
    return existing, summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--source", type=Path, help="Check a candidate export before building")
    group.add_argument("--add", nargs="+", type=Path, help="Import JSON files with same-stem console logs")
    group.add_argument("--fresh", nargs="+", type=Path, help="Check an independent replay without changing the archive")
    group.add_argument("--extract", type=Path, help="Extract original files into a new directory")
    p.add_argument("--server-sha", help="Expected executable digest for --fresh")
    p.add_argument("--complete", action="store_true", help="Require both models and all ten recordings")
    args = p.parse_args()
    if args.server_sha and not args.fresh:
        p.error("--server-sha needs --fresh")
    if args.source:
        if args.complete:
            p.error("--complete needs reports")
        sources(args.source)
        print("Verified candidate and launcher sources")
        return
    if args.fresh:
        sources()
        summary = evaluate(collect(args.fresh), args.server_sha or SERVER, args.complete)
    else:
        data, summary = archive(collect(args.add or []), args.complete)
        if args.extract:
            args.extract.mkdir()
            for label, pair in data.items():
                for suffix,blob in zip((".json",".log"), pair, strict=True):
                    with (args.extract/(label+suffix)).open("xb") as out:
                        out.write(blob)
    print("Verified",len(summary),"of",len(LABELS),"report and console pairs")
    print(render(summary).decode(), end="")


if __name__ == "__main__":
    main()
