"""Check the Linux rebuilds against each matching reference, including automatic reuse."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
RELEASE = HERE.parent
sys.path.insert(0, str(RELEASE))
import verify
from verify import need

sys.path.insert(0, str(RELEASE / "commands"))
import validate as cli


def read_targets(raw):
    result = {}
    lines = raw.decode("ascii").splitlines()
    need(len(lines) == 2, "Two server hashes required")
    for name, line in zip(("linux", "desktop-avx2"), lines, strict=True):
        match = re.fullmatch(r"([a-f0-9]{64})  build/" + name + r"/bin/llama-server", line)
        need(match, "Unexpected executable or digest")
        result[name] = match[1]
    need(len(set(result.values())) == 2, "The AVX2 build needs its own executable")
    return result


def score_signature(doc):
    """Compare prefix traces and output rows after each build passes its own ISA checks."""
    result = {}
    for arm, record in doc["rounds"][0].items():
        rows = [[row[k] for k in ("name", "ids", "prompt_n", "cache_n", "tokens", "scores", "text_sha256")]
                for row in record["rows"]]
        result[arm] = [record["trace"], rows]
    return result


def compare(label, raw, log, original, server, commands):
    if commands:
        doc = cli.decode(raw)
        cli.verify(doc, server)
        control = cli.decode(original)
        cli.verify(control)
        need(doc["meta"]["smoke"] and label == "reuse51-cli-smoke_" + doc["meta"]["model"], label)
        # Keep the original launch log's stdout identities. Only the file digest
        # in the final line changes when the server fingerprint changes.
        old_log = (RELEASE / "commands/raw" / (label + ".log")).read_bytes()
        need(log == old_log.replace(sha256(original).hexdigest().encode(),
                                    sha256(raw).hexdigest().encode()), "Changed CLI transcript")
        doc["meta"]["server_sha256"] = verify.SERVER
        cli.same(doc, control, "Changed command output or launch settings")
        return "CLI", doc["summary"]["generated_tokens"]
    verify.evaluate({label: (raw, log)}, server)
    doc, control = map(verify.audit.decode, (raw, original))
    need(dict(doc["meta"], server_sha256=verify.SERVER) == control["meta"], "Score settings")
    need(score_signature(doc) == score_signature(control), "Changed rows or cache decisions in " + label)
    width = verify.META["models"][doc["meta"]["model"]]["width"]
    count = sum(len(row["scores"]) for row in doc["rounds"][0]["blocks"]["rows"])
    return "scores", width * count


def check(folder, compressed):
    references, _ = verify.archive(None, False)
    store = {"servers.sha256": (folder / "servers.sha256").read_bytes()}
    targets = read_targets(store["servers.sha256"])
    reports = {}
    for kind, target in (("cli-smoke", "linux"), ("directory", "linux"), ("avx2", "desktop-avx2")):
        for model in verify.MODELS:
            label = "reuse51-" + kind + "_" + model
            key = label + ".json"
            commands = kind == "cli-smoke"
            original = ((RELEASE / "commands/raw" / key).read_bytes()
                        if commands else references[label][0])
            if compressed:
                blob = (folder / (key + ".gz")).read_bytes()
                raw = gzip.decompress(blob)
            else:
                raw = (folder / key).read_bytes()
                blob = gzip.compress(raw, compresslevel=4, mtime=0)
            log = (folder / (label + ".log")).read_bytes()
            measure, count = compare(label, raw, log, original, targets[target], commands)
            store[key + ".gz"] = blob
            store[label + ".log"] = log
            reports[label] = dict(target=target, reference=verify.checksum(original),
                                  sha256=verify.checksum(raw), measure=measure, per_arm=count)
    if compressed:
        need(set(store) == {f.name for f in folder.iterdir()}, "Missing or unexpected entry")
    info = dict(servers=targets, reports=reports, files={k: verify.checksum(v) for k, v in store.items()})
    return store, verify.packed(info)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--fresh", type=Path, help="Check six new recordings and servers.sha256")
    action.add_argument("--archive", type=Path, help="Import validated local recordings once")
    args = parser.parse_args()
    folder = HERE / "raw"
    manifest = HERE / "manifest.json"
    data, info = check(args.archive or args.fresh or folder, not (args.archive or args.fresh))
    if args.archive:
        need(not manifest.exists(), "Manifest already exists")
        folder.mkdir()
        for name, raw in data.items():
            with (folder / name).open("xb") as out:
                out.write(raw)
        with manifest.open("xb") as out:
            out.write(info)
        need(check(folder, True)[1] == info, "Archive round trip")
    if not args.fresh:
        need(manifest.read_bytes() == info, "Manifest differs from verified data")
    print("Both CLI outputs and all four three-policy score captures match their source runs.")


if __name__ == "__main__":
    main()
