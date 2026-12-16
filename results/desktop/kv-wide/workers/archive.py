"""Verify or extend one immutable set of worker-matched Qwen3 replays."""
import argparse
from contextlib import redirect_stdout
from gzip import decompress, GzipFile
from io import BytesIO, StringIO
import json
from pathlib import Path

import multi as m
from multi import r, eq, need, HERE

BINARY = "f3afeaf653424b285130cd977e5151dd6217c196bb3d35914e583f488d9e0f4e"
GENERATED = "bbb8e1c8288e6387f898fd06fb6fecd9a11ef747b1b8b790b3acc04966d50b8d"
CONTROLLER = "50455af7b60951f6d9d30e57108490a5215a018d16295970b3a61b0de36fc0f3"
SCRIPTS = ("README.md", "multi.py", "derive.py", "build.sh", "inputs.sha256",
           "test_multi.py", "test_archive.py", "archive.py", "fresh.py",
           "receipts/binary.sha256", "receipts/drivers.sha256")
REPORTS = {f"kvmulti73-{count}-{phase}": (cpus, phase)
           for cpus, (count, _, _) in m.PLACEMENT.items() for phase in ("check", "time")}
METADATA = ("manifest.json", "summary.json", "summary.md", "SHA256SUMS")


def encode(obj):
    return (json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+"\n").encode()


def packed(raw):
    buffer = BytesIO()
    with GzipFile(filename="", fileobj=buffer, mode="wb", compresslevel=6, mtime=0) as target:
        target.write(raw)
    blob = buffer.getvalue()
    need(decompress(blob) == raw, "Compression error")
    return blob


def canonical_log(doc):
    lines = []
    cfg = doc["settings"]
    for n in cfg["lengths"]:
        lines.append(f"Verified {cfg['cpus']} {n} default and grouped AVX-512")
        if not cfg["check"]:
            lines.extend(f"{n} pair {i} complete" for i in range(1, 9))
    out = StringIO()
    with redirect_stdout(out):
        m.show(doc)
    return ("\n".join(lines)+"\n"+out.getvalue()).encode()


def original():
    _, lineage = m.source()
    eq(lineage["source_sha256"], GENERATED, "Different C++ worker")
    eq(lineage["drivers"], {**m.PINS, "multi.py": CONTROLLER}, "Controller identity")
    eq(r.hashes(HERE/"receipts/drivers.sha256"), lineage["drivers"], "Build recipe")
    eq(r.hashes(HERE/"receipts/binary.sha256"), {"multi.cpp": GENERATED, "multi": BINARY}, "Link receipt")
    inputs = lineage["inputs"]
    receipts = m.PROBE.parent/"receipts"
    for name, binary, key in (("guard", "kvwide.o", "build/kvwide65/kvwide.o"),
                              ("paired", "kvbench", "build/kvbench65/kvbench"),
                              ("direct", "direct", "build/kvdirect65/direct")):
        eq(r.hashes(receipts/name/"binary.sha256")[binary], inputs[key], "Missing ancestor link "+key)
    return {**lineage, "executable": BINARY}


def validate(pairs):
    build = original()
    summary, captures = {}, {}
    for label, (cpus, phase) in REPORTS.items():
        if label not in pairs:
            continue
        raw, log, compressed = pairs[label]
        doc = r.read(raw)
        proof = None
        if phase == "time":
            prior = label.removesuffix("time")+"check"
            need(prior in pairs, "Timing without matching proof")
            proof = pairs[prior][0]
        eq(doc["settings"], m.settings(cpus, False, phase == "check"), "Wrong phase, length or worker group")
        eq(doc["build"], build, "Different worker source or executable")
        m.verify(doc, proof)
        need(log == canonical_log(doc), "Changed output transcript "+label)
        need(decompress(compressed) == raw, "Changed stored bytes")
        summary[label] = doc["summary"]
        captures[label] = dict(bytes=len(raw), sha256=r.sha(raw), compressed_sha256=r.sha(compressed),
                               log_sha256=r.sha(log), proof_sha256=doc["proof_sha256"])
    eq(sorted(pairs), sorted(captures), "Unexpected archive entries")
    return build, summary, captures


def report(summary):
    lines = ["# Qwen3 grouped attention by worker count", "",
             "[Method and commands](README.md) · [Build and captures](manifest.json) · [Every ratio](summary.json)", "",
             "The baseline is default CPU attention at the same placement. The candidate groups pairs of query "
             "heads and uses AVX-512 for both inner loops. The comparison forces this path directly in the "
             "model graph. The server has its own selection rules.", "",
             "| Workers | CPU IDs | Prompt IDs | Local FP32 per arm | Against b13171 |",
             "| ---: | --- | --- | ---: | ---: |"]
    for cpus, (count, _, _) in m.PLACEMENT.items():
        label = f"kvmulti73-{count}-check"
        if label in summary:
            s = summary[label]
            lines.append(f"| [{count}](raw/{label}.json.gz) | {cpus} | 2,048 and 3,584 | "
                         f"{s['fp32_per_arm']:,} | {s['upstream_fp32']:,} |")
    lines += ["", "The local comparison covers each final prompt vector and all 16 continuation vectors. "
              "The independent checker consumes the same token history and compares all 16 continuation vectors. "
              "Each row uses a separate upstream replay at the indicated worker count.", ""]
    if any(name.endswith("-time") for name in summary):
        lines += ["## Warm one-token graph times", "",
                  "Each arm runs 16 consecutive steps per trial. Times are medians of eight per-trial means. "
                  "Each speed ratio divides the default time by the grouped time within a pair. Values above one "
                  "favor grouped attention. Each order split includes four pairs.", "",
                  "| Workers | Prefix | Default ms | Grouped ms | Median ratio | Wins | Default first | Grouped first | Total ratio |",
                  "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for label, (cpus, phase) in REPORTS.items():
            if phase != "time" or label not in summary:
                continue
            count = m.PLACEMENT[cpus][0]
            for key, stats in summary[label].items():
                s = stats["wall_ns"]
                lines.append(f"| [{count}](raw/{label}.json.gz) | {int(key):,} | {s['default_ms']:.3f} | "
                             f"{s['wide_ms']:.3f} | {s['paired']:.4f}× | [{s['wins']}/8](raw/{label}.log) | "
                             f"{s['default_first']:.4f}× | {s['wide_first']:.4f}× | {s['total']:.4f}× |")
        lines += ["", "The trials share one prefix history per length. They exclude prefill, input tokenization, "
                  "process startup, checking, sampling and output delivery.", ""]
    return "\n".join(lines).encode()


def generated(pairs):
    build, summary, captures = validate(pairs)
    files = {k: r.digest(HERE/k) for k in SCRIPTS}
    meta = {"manifest.json": encode(dict(build=build, captures=captures)),
            "summary.json": encode(summary), "summary.md": report(summary)}
    files.update({k: r.sha(v) for k, v in meta.items()})
    for label, row in captures.items():
        files["raw/"+label+".json.gz"] = row["compressed_sha256"]
        files["raw/"+label+".log"] = row["log_sha256"]
    meta["SHA256SUMS"] = "".join(f"{h}  {path}\n" for path, h in sorted(files.items())).encode()
    return meta


def load():
    pairs = {}
    directory = HERE/"raw"
    if not directory.exists():
        need(not any((HERE/name).exists() for name in METADATA), "Missing raw archive")
        return {}
    expected = set()
    for key in REPORTS:
        path = directory/(key+".json.gz")
        if path.is_file():
            log = directory/(key+".log")
            zipped = path.read_bytes()
            pairs[key] = (decompress(zipped), log.read_bytes(), zipped)
            expected.update((path, log))
    need(set(directory.iterdir()) == expected and pairs, "Incomplete or unexpected raw files")
    for name, data in generated(pairs).items():
        need((HERE/name).read_bytes() == data, "Changed archive file "+name)
    return pairs


def add(pairs, paths, complete):
    new = dict(pairs)
    for path in paths:
        label = path.stem
        need(label in REPORTS and path.suffix == ".json", "Unknown input "+path.name)
        items = (path.read_bytes(), path.with_suffix(".log").read_bytes())
        if label in new:
            need(items == new[label][:2], "Refusing replacement "+label)
        else:
            new[label] = (*items, packed(items[0]))
    need(new and (not complete or set(new) == set(REPORTS)), "Missing captures")
    return new


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--add", nargs="+", type=Path, default=[], help="JSON files with matching console logs")
    p.add_argument("--complete", action="store_true", help="Require three checks and three timing reports")
    p.add_argument("--extract", type=Path, help="Write original reports and logs to a new directory")
    args = p.parse_args()
    prior = load()
    pairs = add(prior, args.add, args.complete)
    if pairs.keys() != prior.keys():
        outputs = generated(pairs)
        folder = HERE/"raw"
        folder.mkdir(exist_ok=True)
        for label in pairs.keys()-prior.keys():
            _, log, blob = pairs[label]
            for name, data in ((label+".json.gz", blob), (label+".log", log)):
                with (folder/name).open("xb") as output:
                    output.write(data)
        for name, data in outputs.items():
            (HERE/name).write_bytes(data)
        need(load() == pairs, "Readback mismatch")
    if args.extract:
        args.extract.mkdir()
        for label, (raw, log, _) in pairs.items():
            for suffix, data in ((".json", raw), (".log", log)):
                with (args.extract/(label+suffix)).open("xb") as output:
                    output.write(data)
    print("PASS", len(pairs), "matched worker captures, original build, logs and statistics")


if __name__ == "__main__":
    main()
