"""Preserve and recheck the original GPT-OSS final-channel study, without a model."""
from argparse import ArgumentParser
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / "results/desktop/document-alignment/staff.csv").is_file())
STUDY = ROOT / "results/desktop/batching/prefix-blocks/gpt-oss/integrated"
DRIVER = HERE / "driver"
RAW = HERE / "raw"
META = HERE / "manifest.json"
TABLE = HERE / "summary.md"
SEAL = HERE / "SHA256SUMS"
STEM = "ossfinal61-window-"
ORDER = ("smoke", "complete", "replay")
PINS = {
    "study.py": "ed9f7daf0a863b71425d7a66b7107cfacd21119f64e9a36764e606a8e2e7c9d1",
    "protocol.py": "59ed4e173485cf843d77053629d02564a2896e09e68d20c88cd147a504a0fc28",
    "candidate/scripts/batch_prompts.py": "39a550e6b6e97f07267973cec238a570372dbf0dcd850c5af995ef61d585369a",
    "candidate/scripts/oss_answer.py": "4e8e1864c1900008d733c290d2536ccc0dafc4955133862976cd412695fd7092",
    "examples/fact.jsonl": "33095253d21c0c1955de044fbfdb92ab1cac9f59ddbfcd0630d7b3f251eae076",
    "source.json": "5e75b7232458412f4ebfa304660078a856dc9e32b23fbb648001521f427e0edc",
}
SMOKE = ("05bd85ec5d02512fcd8fa00c2b6b1d26b4584300a7a2d52d508dbf4c9db741f6",
         "c92644e3698eb298b6c29e2a3712e16fb3f663b05443a9855f8e01cc1c6af14b")
for name, pin in PINS.items():
    if sha256((DRIVER / name).read_bytes()).hexdigest() != pin:
        raise SystemExit("Changed driver input " + name)
sys.path.insert(0, str(DRIVER))
import protocol as p
from protocol import need, eq, sha

FIXTURE = ROOT / p.FIXTURE


def sources(checkout):
    need(p.HERE == DRIVER and p.scripts() == PINS, "driver identity")
    need(sha(FIXTURE.read_bytes()) == p.STAFF, "fictional directory")
    raw = (STUDY / "source.json").read_bytes()
    need(sha(raw) == p.SOURCE, "original launcher and server source")
    source = p.parse(raw)
    inputs = STUDY / "build-inputs"
    for key in ("base", "tree"):
        need((inputs / key).read_bytes() == (source[key] + "\n").encode(), "source receipt " + key)
    for file, h in source["patches"].items():
        need(sha(gzip.decompress((inputs / (file + ".gz")).read_bytes())) == h, "original patch")
    need((inputs / "binaries.sha256").read_bytes().split() ==
         [p.SERVER.encode(), b"build/ossblocks58/llama-server"], "server receipt")
    if checkout:
        for file, h in source["files"].items():
            need(sha((checkout / file).read_bytes()) == h, "source " + file)
    return dict(server_sha256=p.SERVER, model_sha256=p.MODEL, driver=PINS, original_tree=source["tree"],
                original_base=source["base"], fixture_sha256=p.STAFF, patches=source["patches"])


class Capture:
    """Let the frozen path-based verifier read the uncompressed original bytes."""
    def __init__(self, raw):
        self.raw = raw

    def read_bytes(self):
        return self.raw


def score(mode, capture):
    doc, digest = p.validate(capture, FIXTURE)
    result = doc["result"]
    need(result["mode"] == mode and result["passed"], "failed or mislabeled score proof")
    lines = []
    evaluated = {}
    for arm in doc["arms"]:
        role = arm["arm"]
        evaluated[role] = sum(row["counts"]["prompt_n"] for row in arm["rows"])
        for i, row in enumerate(arm["rows"]):
            reply, count = row["reply"], row["counts"]
            lines.append(f'{role} {i} {reply["answer_status"]} {reply["stop"]} '
                         f'{reply["generated_tokens"]} {count["cache_n"]}')
    lines.append(f"PASS local-runs/mx18/{STEM}{mode}.json {digest} " + json.dumps(result, sort_keys=True))
    rows = doc["arms"][0]["rows"]
    replies = [r["reply"] for r in rows]
    need(evaluated["recompute"] - evaluated["reuse"] == sum(result["cache_n"]), "cache accounting")
    need(sum(len(r["scores"]) for r in rows) * 201088 == result["scores_per_reference"], "FP32 count")
    stats = dict(input_sha256=doc["meta"]["input_sha256"], evaluated=evaluated,
                 requests=len(rows), matched=len(result["exact_fact_ordinals"]),
                 completed=result["answers"].count("complete"), limits=result["answers"].count("limit"),
                 generated=sum(result["outputs"]), fp32_per_policy=result["scores_per_reference"],
                 cache_n=result["cache_n"], matching_ordinals=result["exact_fact_ordinals"],
                 reference_jsonl_sha256=sha(p.jsonl(replies)))
    return stats, lines


def replay(capture, proof):
    original = p.replay_record(proof, FIXTURE)
    commands = [dict(role=role, ordinal_sha256=original["ordinal_sha256"]) for role in original["policies"]]
    eq(p.parse(capture.raw), dict(replay=original, commands=commands), "ordinary CLI records")
    count = len(original["ordinal_sha256"])
    lines = [f"{role} {count} verified rows" for role in original["policies"]]
    lines.append(f"VERIFIED local-runs/mx18/{STEM}replay.json {sha(capture.raw)} {count} ordinals per command")
    stats = dict(commands=original["policies"], requests=count, proof_sha256=sha(proof.raw),
                 stdout_sha256=original["stdout_sha256"], ordinal_sha256=original["ordinal_sha256"])
    return stats, lines


def report(records, source):
    need(records and set(records) <= set(ORDER), "unknown or empty study")
    need("replay" not in records or "complete" in records, "replay needs the original complete proof")
    lines = ["# GPT-OSS final-channel checks", "",
             "[Method](README.md) · [Record hashes and counts](manifest.json) · [Frozen verifier](driver/protocol.py)", "",
             "Fresh and reuse columns count evaluated prompt IDs. Each policy starts its own server. "
             "The FP32 column counts one full vocabulary per generated position, including each first decision. "
             "The facts column excludes the intentional one-token limit and counts repeated questions.", "",
             "| Score run | Requests | Fresh | Reuse | Generated IDs | FP32 per policy | Complete | Null at limit | Facts matched | Console |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    results = {}
    proof = None
    for mode in ORDER:
        if mode not in records:
            continue
        packed, console = records[mode]
        raw = gzip.decompress(packed)
        capture = Capture(raw)
        canonical = json.dumps(p.parse(raw), ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        need(raw == (canonical + "\n").encode(), "noncanonical JSON " + mode)
        if mode == "smoke":
            need((sha(raw), sha(console)) == SMOKE, "original smoke capture")
        if mode == "complete":
            proof = capture
        if mode == "replay":
            stats, transcript = replay(capture, proof)
            need(stats["stdout_sha256"] == results["complete"]["stats"]["reference_jsonl_sha256"],
                 "command output digest")
            lines.extend(["", f'[Ordinary CLI](raw/{mode}.json.gz) · [Console](raw/{mode}.log)', "",
                          f'Both commands matched all {stats["requests"]} JSON Lines in order and the whole '
                          f'output stream. Its SHA-256 is `{stats["stdout_sha256"]}`.'])
        else:
            stats, transcript = score(mode, capture)
            work = stats["evaluated"]
            lines.append(f'| [{mode}](raw/{mode}.json.gz) | {stats["requests"]} | {work["recompute"]:,} | '
                         f'{work["reuse"]:,} | {stats["generated"]} | {stats["fp32_per_policy"]:,} | '
                         f'{stats["completed"]} | {stats["limits"]} | {stats["matched"]}/{stats["completed"]} | '
                         f'[Log](raw/{mode}.log) |')
        need(("\n".join(transcript) + "\n").encode() == console, "original console " + mode)
        results[mode] = dict(stats=stats, json_sha256=sha(raw), gzip_sha256=sha(packed),
                             console_sha256=sha(console), original_name=STEM + mode)
    data = json.dumps(dict(source, records=results), indent=2, sort_keys=True)
    return (data + "\n").encode(), ("\n".join(lines) + "\n").encode()


def files(mode):
    return RAW / (mode + ".json.gz"), RAW / (mode + ".log")


def checksum():
    paths = [f for f in HERE.rglob("*") if f.is_file() and f != SEAL and "__pycache__" not in f.parts]
    need(not any(f.is_symlink() for f in paths), "unexpected symlink")
    return "".join(f"{sha(f.read_bytes())}  {f.relative_to(HERE)}\n" for f in sorted(paths)).encode()


def verify(source):
    need(checksum() == SEAL.read_bytes(), "archive checksums")
    records = {mode: tuple(f.read_bytes() for f in files(mode)) for mode in ORDER if files(mode)[0].exists()}
    need(set(RAW.iterdir()) == {f for m in records for f in files(m)}, "unexpected files")
    need(report(records, source) == (META.read_bytes(), TABLE.read_bytes()), "summary or manifest")
    return records


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--add", nargs="+", type=Path, help="Original study JSON paths with paired .log files")
    parser.add_argument("--source", type=Path, help="Verify the pre-overlay ossblocks58 release export")
    parser.add_argument("--complete", action="store_true", help="Require smoke, complete and ordinary replay")
    parser.add_argument("--extract", type=Path, help="Extract original JSON and console bytes to a new directory")
    args = parser.parse_args()
    source = sources(args.source)
    if SEAL.exists():
        records = verify(source)
    else:
        need(args.add and not any(f.exists() for f in (RAW, META, TABLE)), "missing or incomplete archive")
        records = {}
    previous = set(records)
    for path in args.add or ():
        mode = path.stem.removeprefix(STEM)
        need(mode in ORDER and path.name == STEM + mode + ".json" and mode not in records, "unknown or duplicate capture")
        raw, log = path.read_bytes(), path.with_suffix(".log").read_bytes()
        records[mode] = gzip.compress(raw, compresslevel=6, mtime=0), log
    need(not args.complete or set(records) == set(ORDER), "missing study " + str(sorted(set(ORDER) - set(records))))
    if args.add:
        meta, table = report(records, source)
        RAW.mkdir(exist_ok=True)
        for mode in sorted(records.keys() - previous):
            for path, data in zip(files(mode), records[mode], strict=True):
                with path.open("xb") as stream:
                    stream.write(data)
        META.write_bytes(meta)
        TABLE.write_bytes(table)
        SEAL.write_bytes(checksum())
        records = verify(source)
    if args.extract:
        args.extract.mkdir()
        for mode, (packed, log) in records.items():
            for ext, data in ((".json", gzip.decompress(packed)), (".log", log)):
                with (args.extract / (STEM + mode + ext)).open("xb") as stream:
                    stream.write(data)
    for mode, (packed, _) in records.items():
        print("Verified", mode, sha(gzip.decompress(packed)))


if __name__ == "__main__":
    try:
        main()
    except p.Invalid as exc:
        sys.exit("Invalid " + str(exc))
