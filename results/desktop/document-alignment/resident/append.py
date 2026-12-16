"""Append verified frozen .json.gz and matching .log records without overwriting evidence."""
import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import archive as audit
from provenance import HERE, need, sha


def incoming(root, requested):
    if not root.is_dir():
        raise ValueError("Expected a capture directory")
    keys = requested or sorted(
        f.name.removesuffix(".json.gz") for f in root.glob("resident84-*.json.gz") if ".rejected." not in f.name)
    need(keys and len(keys) == len(set(keys)), "No captures or duplicate names")
    result = {}
    for key in keys:
        need(audit.LABEL.fullmatch(key), "Use exact capture stems")
        raw, log = (root/(key+ext) for ext in (".json.gz", ".log"))
        need(raw.is_file() and log.is_file(), "The report and its console must both exist: " + key)
        need(not (root/(key+".rejected.json.gz")).exists(), "A rejected run uses this stem")
        data, text = raw.read_bytes(), log.read_bytes()
        need(text.endswith(("PASS " + sha(data) + "\n").encode()), "Missing final transcript hash: " + key)
        result[key] = data, text
    return result


def update(root, requested):
    raw = HERE / "raw"
    previous = audit.folder(raw)
    totals = HERE/"SHA256SUMS"
    if totals.exists():
        pins = {s[66:]:s[:64] for s in totals.read_text(encoding="utf-8").splitlines()}
        old = {"raw/"+key+ext:sha(data) for key, pair in previous.items()
               for ext, data in zip((".json.gz",".log"), pair, strict=True)}
        need(old == {k:v for k,v in pins.items() if k.startswith("raw/")}, "Previously published raw bytes changed")
    incoming_data = incoming(root, requested)
    new = {}
    for key, pair in incoming_data.items():
        if key in previous:
            need(previous[key] == pair, "Existing record collision: " + key)
        else:
            new[key] = pair
    # Validate the complete proposed set before creating a single public file.
    merged = {**previous, **new}
    records = audit.captured(merged)
    generated = audit.generated(records)
    generated["SHA256SUMS"] = audit.digests(merged, generated)
    with TemporaryDirectory(dir=raw) as tmp:
        stage = Path(tmp)
        additions = []
        for key, pair in new.items():
            for ext, data in zip((".json.gz",".log"), pair, strict=True):
                name = key + ext
                (stage/name).write_bytes(data)
                additions.append(name)
        for name, data in generated.items():
            (stage/name).write_bytes(data)
        for name in additions:
            os.link(stage/name, raw/name)
        for name in generated:
            path = HERE/name
            if not path.exists() or path.read_bytes() != generated[name]:
                os.replace(stage/name, path)
    print(f"Verified {len(records)} records. Added {len(new)}.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path, help="Directory with original completed reports and consoles")
    cli.add_argument("stems", nargs="*", help="Optional list of stems without .json.gz")
    args = cli.parse_args()
    update(args.directory, args.stems)
