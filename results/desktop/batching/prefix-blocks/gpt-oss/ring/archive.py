"""Admit complete GPT-OSS ring observations, preserving original reports and console bytes."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import ring as r

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
FIRST = "373055f9dd0d86d2538c4cf99dcec97853525124e79d8c85aa5ba001e5d01ac8"
CASES = [(768, ()), (512, ()), (1024, ()), (768, (255, 256)), (768, (257, 255))]
FILES = ("README.md", "archive.py", "ring.py", "test_ring.py")


def evidence(name, data, log):
    r.a.need(re.fullmatch(r"oss-ring[0-9]+-[a-z0-9_-]+", name), "Unexpected report name")
    doc = r.a.parse(data)
    r.a.keys(doc, "meta tokenization launches result")
    result = r.evaluate(doc, r.a.FIXTURE)
    r.a.equal(doc["result"], result, "Incorrect stored result")
    m = doc["meta"]
    lines = [f"Pinned {m}"]
    for launch in doc["launches"]:
        r.a.equal(launch["affinity"], [[0, 2, 4]], "Unexpected Linux masks")
        for i, row in enumerate(launch["rows"]):
            lines.append(f"{launch['arm']} {i} {len(row['payload']['prompt'])} "
                         f"{row['counts']} {row['text_sha256'][:12]}")
    sha = sha256(data).hexdigest()
    verdict = "PASS" if result["passed"] else "REJECT"
    lines.append(f"{verdict} local-runs/mx18/{name}.json {sha} {json.dumps(result, sort_keys=True)}")
    r.a.need(log == ("\n".join(lines) + "\n").encode(), "Console transcript differs")
    if name == "oss-ring57-768":
        r.a.need(sha == FIRST and result["passed"], "Original 768 record changed")
    return (m["boundary"], tuple(m["tails"])), result


def artifacts():
    return {p.relative_to(HERE).as_posix(): p.read_bytes() for p in RAW.iterdir()}


def summary(files, complete=False):
    lines = ["# GPT-OSS checks on the original 512-cell ring", "",
             "Each case compares three requests with four output IDs each, or 2,413,056 FP32 values per arm. "
             "The distances count previously decoded positions past the shared block boundary. "
             "The two cache counts belong to the second and third requests. The first always starts fresh.", "",
             "| Boundary | Rewind distances | Cached IDs | Fresh control | Changed rows | Same history | Changed IDs | Verdict | Evidence |",
             "| ---: | --- | --- | --- | ---: | ---: | ---: | --- | --- |"]
    cases = {}
    stems = sorted({Path(f).stem for f in files})
    r.a.need("oss-ring57-768" in stems and set(files) == {f"raw/{s}.{ext}" for s in stems for ext in ("json", "txt")},
             "Incomplete archive")
    for name in stems:
        key, result = evidence(name, files[f"raw/{name}.json"], files[f"raw/{name}.txt"])
        r.a.need(key not in cases, "Duplicate case")
        cases[key] = (name, result)
    if complete:
        r.a.need(set(CASES) <= set(cases), "Missing planned cases")
    for key in sorted(cases, key=lambda k: (CASES.index(k) if k in CASES else len(CASES), k)):
        name, result = cases[key]
        changed = [sum(len(row[k]) for row in result["differences"]) for k in ("changed_scores", "same_history", "changed_ids")]
        fmt = lambda seq: ", ".join(map(str, seq))
        fresh = result["fresh"]
        source = "live" if fresh == "live" else f"[{fresh}](../pilot/raw/{fresh}.json)"
        label = "Pass" if result["passed"] else "Reject"
        lines.append(f"| {key[0]} | {fmt(result['distances'])} | {fmt(result['cache_n'][1:])} | {source} "
                     f"| {changed[0]} | {changed[1]} | {changed[2]} | {label} "
                     f"| [JSON](raw/{name}.json) · [console](raw/{name}.txt) |")
    return ("\n".join(lines) + "\n").encode()


def checksums(files, table):
    items = {**files, "summary.md": table, **{name: (HERE / name).read_bytes() for name in FILES}}
    return "".join(f"{sha256(data).hexdigest()}  {name}\n" for name, data in sorted(items.items())).encode()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--add", type=Path, nargs="+", help="New report JSON files with adjacent .log files")
    p.add_argument("--complete", action="store_true")
    args = p.parse_args()
    files = artifacts()
    table = (HERE / "summary.md").read_bytes()
    r.a.need(checksums(files, table) == (HERE / "SHA256SUMS").read_bytes(), "Archive checksums differ")
    r.a.need(summary(files) == table, "Changed summary")
    if args.add:
        new = {}
        for path in args.add:
            r.a.need(path.suffix == ".json", "Expected JSON")
            for ext, original in (("json", path), ("txt", path.with_suffix(".log"))):
                name = f"raw/{path.stem}.{ext}"
                r.a.need(name not in files and name not in new, "Existing record")
                new[name] = original.read_bytes()
        files.update(new)
        table = summary(files, args.complete)
        digest = checksums(files, table)
        for name, data in new.items():
            with (HERE / name).open("xb") as out:
                out.write(data)
        (HERE / "summary.md").write_bytes(table)
        (HERE / "SHA256SUMS").write_bytes(digest)
    elif args.complete:
        summary(files, True)
    print(table.decode(), end="")


if __name__ == "__main__":
    main()
