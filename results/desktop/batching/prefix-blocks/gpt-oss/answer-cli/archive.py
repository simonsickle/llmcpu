"""Match GPT-OSS CLI receipts to the scored launches without inference."""
from argparse import ArgumentParser
from gzip import decompress
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / "results/desktop/document-alignment/staff.csv").is_file())
ANSWERS = ROOT / "results/desktop/batching/prefix-blocks/gpt-oss/answers"
DRIVER = HERE / "driver"
RAW = HERE / "raw"
INDEX = HERE / "manifest.json"
TABLE = HERE / "summary.md"
SEAL = HERE / "SHA256SUMS"
SERVER = "dba980426bf9ea3aeba0930abbb4a97bb899dad6e189789e3ef53c2bf306b513"
RUNNER = "ebb724070979b84cdb1cfa9f3b61844daf16a081760174297a7f3842260c02b6"
CONTRACT = "7e06c7a492daedd5165c756124e60b88205f1f4078136caaf4149915cfc67da7"
ARCHIVE = "7e8e5fab05d343043ba8a29457d77d643c6db660c774934ad1a90f0e946a1468"
SCORES = "06dd3013ff885771623fb1cda21c0df5682b1c61afb69300ff74d2c08a57dd72"
SCORE_INDEX = "bc9fad1b8c5c72ec58150e79fd0097504419e1f88c2b6fc050c1c71ad408aa58"
PATCH = "a547b9ea0e02a09463c588a54efb01e7bba491c42ab94ce9c32c86d49792ad94"
CASES = {f"chat83-cli-{p}-{m}.log": (p, m) for p in ("chat", "short", "final")
         for m in ("recompute", "reuse")}


def need(ok, label):
    if not ok:
        raise SystemExit("Rejected " + label)


def sha(data):
    return sha256(data).hexdigest()


def load(path, digest):
    need(sha(path.read_bytes()) == digest, "driver " + path.name)
    spec = spec_from_file_location("_pinned_" + path.stem, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def controls(complete):
    # The launcher reads the original bundle script map, then replaces the
    # two updated files. Preserve both pieces of that exact invocation.
    contract = load(DRIVER / "contract.py", CONTRACT)
    runner = load(DRIVER / "replay.py", RUNNER)
    need(sha((ANSWERS / "scores.py").read_bytes()) == SCORES, "score driver")
    sys.path.insert(0, str(ANSWERS))
    archive = load(ANSWERS / "archive.py", ARCHIVE)
    s = archive.s
    need(s.HERE == ANSWERS and archive.DIFF == PATCH, "score package")
    captures, server = archive.verify(complete, SERVER)
    need(sha(archive.META.read_bytes()) == SCORE_INDEX, "score capture manifest")
    sources = contract.SCRIPTS["bundle"] | runner.CHANGES
    need(sources == s.SOURCES and runner.MODEL_SHA == s.a.MODEL and server == SERVER,
         "model, binary or launcher")
    need(runner.EXPECTED == s.ANSWERS and list(runner.NAMES) == s.v.NAMES["chat"], "question order")
    data = runner.payload()
    docs = {p: s.a.parse(decompress(raw)) for p, (raw, _) in captures.items()}
    info = dict(base=archive.BASE, tree=archive.STAGED, release_patch_sha256=PATCH,
                score_manifest_sha256=SCORE_INDEX,
                server_sha256=SERVER, model_sha256=runner.MODEL_SHA, launcher_sha256=sources,
                drivers=dict(replay=RUNNER, contract=CONTRACT, scores=SCORES, archive=ARCHIVE),
                cpus=s.CPUS, stdin_sha256=sha(data), stdin_bytes=len(data))
    return s, info, docs


def receipt(s, info, doc, profile, mode, console):
    arm = doc["arms"][mode]
    by_row = arm["rows"]
    short = profile == "short"
    output = bytearray()
    receipts = []
    for i, (row, name, (_, value)) in enumerate(zip(by_row, s.v.NAMES["chat"], s.ANSWERS, strict=True)):
        need(row["i"] == i and row["stop"] == ("limit" if short else "eos"), "stop or order")
        answer = dict(id=name, response=None if short else value, stop=row["stop"],
                      prompt_tokens=row["prompt_tokens"], generated_tokens=row["generated"],
                      answer_status="limit" if short else "complete")
        raw = (json.dumps(answer) + "\n").encode()
        output.extend(raw)
        del answer["response"]
        receipts.append(dict(answer, null_response=short, bytes=len(raw), sha256=sha(raw)))
    stdin, stdout = info["stdin_sha256"], sha(output)
    need(len(receipts) == 3 and doc["stdin_sha256"] == stdin, "stdin or row count")
    need(output == s.expected_stdout(profile) and stdout == arm["stdout_sha256"], "scored stdout")
    need(arm["command"] == s.command(profile, mode), "launcher arguments")
    expected = f"PASS {profile} {mode} three results stdin {stdin} stdout {stdout} server {SERVER}\n".encode()
    need(console == expected, "CLI console " + profile + " " + mode)
    return dict(profile=profile, mode=mode, console_sha256=sha(console),
                score_json_sha256=sha(s.encode(doc) + b"\n"),
                argv=["-BS", "-X", "utf8", "scripts/batch_prompts.py", *arm["command"]],
                stdout_sha256=stdout, stdout_bytes=len(output), rows=receipts)


def report(logs, controls):
    s, info, docs = controls
    records = {}
    lines = ["# GPT-OSS command output checks", "",
             "[Method](README.md) · [Byte counts and SHA-256 receipts](manifest.json) · [Score controls](../answers/summary.md)", "",
             "Each line links to the original console of one separate launcher check on three prompts. "
             "The output counts and statuses come from the matching scored command. "
             "The CLI driver required the entire output stream to match, including each newline.", "",
             "| Profile | Prefix | Prompt IDs each | Generated IDs each | Answers | Output bytes | Output SHA-256 prefix |",
             "| --- | --- | ---: | ---: | --- | ---: | --- |"]
    for name, (profile, mode) in CASES.items():
        if name not in logs:
            continue
        need(profile in docs, "missing scored profile " + profile)
        record = receipt(s, info, docs[profile], profile, mode, logs[name])
        records[name] = record
        row = record["rows"][0]
        label = "3 null, limit" if row["null_response"] else "3 complete, EOS"
        lines.append(f'| [{profile}](raw/{name}) | {mode} | {row["prompt_tokens"]} | '
                     f'{row["generated_tokens"]} | {label} | {record["stdout_bytes"]} | '
                     f'[{record["stdout_sha256"][:12]}](../answers/raw/{profile}.json.gz) |')
    need(records and records.keys() == logs.keys(), "missing or unknown console")
    manifest = json.dumps(dict(info, records=records), indent=2, sort_keys=True) + "\n"
    return manifest.encode(), ("\n".join(lines) + "\n").encode()


def checksum():
    files = [p for p in HERE.rglob("*") if p.is_file() and p != SEAL and "__pycache__" not in p.parts]
    need(not any(p.is_symlink() for p in files), "symlink in archive")
    return "".join(f"{sha(p.read_bytes())}  {p.relative_to(HERE)}\n" for p in sorted(files)).encode()


def verify(controls):
    need(SEAL.read_bytes() == checksum(), "checksum inventory")
    need(all(p.name in CASES for p in RAW.iterdir()), "unrecognized console")
    logs = {p.name: p.read_bytes() for p in RAW.iterdir()}
    need(report(logs, controls) == (INDEX.read_bytes(), TABLE.read_bytes()), "receipts or table")
    return logs


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--add", type=Path, nargs="+", help="Original chat83-cli-PROFILE-POLICY.log files")
    parser.add_argument("--complete", action="store_true", help="Require all six logs and all three scores")
    args = parser.parse_args()
    refs = controls(args.complete)
    if SEAL.exists():
        logs = verify(refs)
    else:
        need(args.add and not any(p.exists() for p in (RAW, TABLE, INDEX)), "missing or incomplete archive")
        logs = {}
    if args.add:
        previous = set(logs)
        for path in args.add:
            need(path.name in CASES and path.name not in logs, "duplicate or unknown CLI console")
            logs[path.name] = path.read_bytes()
        need(not args.complete or logs.keys() == CASES.keys(), "missing required consoles")
        manifest, table = report(logs, refs)
        RAW.mkdir(exist_ok=True)
        for name in sorted(logs.keys() - previous):
            with (RAW / name).open("xb") as stream:
                stream.write(logs[name])
        INDEX.write_bytes(manifest)
        TABLE.write_bytes(table)
        SEAL.write_bytes(checksum())
        logs = verify(refs)
    need(not args.complete or logs.keys() == CASES.keys(), "missing required consoles")
    print("Verified", len(logs), "of 6 CLI consoles,", 3 * len(logs), "JSONL rows for server", SERVER)


if __name__ == "__main__":
    main()
