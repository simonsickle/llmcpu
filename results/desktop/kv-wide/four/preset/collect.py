"""Verify or extend the Qwen3 0.6B preset archive with exact CLI output and source checks."""
from argparse import ArgumentParser
import gzip
from html import escape
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import preset

HERE = Path(__file__).resolve().parent
FOUR = preset.BASE/"four"
sys.path.insert(0, str(FOUR))
import check as native
from archive import digest, encode, files, hashes, ledger, need, patched

TREE = "9f7b666b5449a365066c6e32e599a63e041d157bd1a23a2b94c74ceebd23653a"
PATCH = "6e267a317f9471a3dcbc9e3c8b91357b4fbc3b756107314f1d0058b384815546"
DRIVER = "627e96455ad35f7624752b2d8c5916d1e8d1a540fb39cf180965973b452dc0fc"
MANUAL = "55990c0be6397a8533aca9387ebb6a00022fed07559191f0a80328891e43ba4d"
AFTER = preset.TUNED | {"tests/test_desktop.py":"397e34edb2362c4867203646a1bc7c56d9da990b32c3bfbc523d39147d76640b"}
REFERENCE = preset.BASE/"long/chat/raw/long94-chat-cache.json"
NAMES = {"tune96-chat-cache":"Automatic", "tune96-chat-cache-avx2":"AVX2 fallback"}
SOURCE = ("source.json.gz", "release.patch.gz")
GENERATED = ("summary.md", "SHA256SUMS")
RAW = HERE/"raw"


def prepare(stage, base):
    record = {k:(stage/k).read_text() for k in ("tree", "base", "before.sha256", "after.sha256")}
    record["originals"] = {k:(base/k).read_text() for k in AFTER}
    return {SOURCE[0]:gzip.compress(encode(record),mtime=0),
            SOURCE[1]:gzip.compress((stage/"release.patch").read_bytes(),mtime=0)}


def source(blobs, export):
    parent = native.verify()
    pins = json.loads((preset.BASE/"long/build.json").read_bytes())["sources"]
    for folder in (native.BASE, FOUR):
        pins.update(hashes((folder/"after.sha256").read_text()))
    need(digest(ledger(pins)) == parent["sources_sha256"] and parent["binary"] == preset.SERVER, "Parent")
    data = json.loads(gzip.decompress(blobs[SOURCE[0]]))
    delta = gzip.decompress(blobs[SOURCE[1]])
    need(data["base"] == parent["tree"]+"\n" and data["tree"] == TREE+"\n" and digest(delta) == PATCH, "Delta")
    old = data["originals"]
    before = {k:pins[k] for k in AFTER}
    need({k:digest(v.encode()) for k,v in old.items()} == hashes(data["before.sha256"]) == before, "Inputs")
    need(patched(old, delta) == hashes(data["after.sha256"]) == AFTER, "Patched files")
    pins.update(AFTER)
    need(preset.identity()["scripts"] == {k:h for k,h in pins.items() if k.startswith("scripts/")}, "Launcher")
    if export:
        need(files(export) == pins, "Different export")


def replay(script, path, switches, log):
    output = subprocess.check_output([sys.executable, "-BS", script, "audit", "--out", path, *switches])
    need(output == log, "Different transcript for "+path.name)


def audit(name, blobs):
    data = gzip.decompress(blobs[name+".json"])
    log = gzip.decompress(blobs[name+".log"])
    restricted = name.endswith("-avx2")
    with TemporaryDirectory() as tmp:
        path = Path(tmp)/(name+".json")
        path.write_bytes(data)
        replay(HERE/"preset.py", path, ["--avx2"] if restricted else ["--reference", REFERENCE], log)
    result = json.loads(data)["requests"][1]
    manual = json.loads(REFERENCE.read_bytes())["turns"][1]
    need(result["prompt"] == manual["prompt"], "Different document length")
    answer = escape(json.dumps(result["answer"],ensure_ascii=False)).replace("|", "&#124;")
    match = "Yes" if result["stdout_sha256"] == manual["stdout_sha256"] else "No"
    return (f'| [{NAMES[name]}](raw/{name}.json.gz) | {result["prompt"]:,} | {result["predicted"]} | '
            f'{len(result["markers"])} | <code>{answer}</code> | {match} | [Log](raw/{name}.log.gz) |')


def generate(blobs, rows, proof):
    lines = ["# Qwen3 0.6B launcher results", "",
             "[Method](README.md) · [Manual switches](../../long/chat/README.md) · [Linux server](../build.json)", "",
             "Each row compares ordinary chat with the same command plus `--tuned-ops`. "
             "The two launches agreed on the answer bytes, finish reason and token counts. "
             "The last comparison uses the earlier manual command’s visible output.", "",
             "| CPU dispatch | Prompt IDs | Generated IDs | Preset markers | Answer | Matches manual | Transcript |",
             "| --- | ---: | ---: | ---: | --- | --- | --- |"]
    lines.extend(rows[k] for k in NAMES if k+".json" in blobs)
    table = ("\n".join(lines)+"\n").encode()
    items = {k:(HERE/k).read_bytes() for k in ("README.md", "collect.py", "preset.py")}
    items.update(proof)
    items["summary.md"] = table
    items.update({"raw/"+k+".gz":v for k,v in blobs.items()})
    return table, ledger({k:digest(v) for k,v in items.items()})


def ingest(path, blobs):
    need(path.suffix == ".json" and path.stem in NAMES and not path.with_suffix(".rejected.json").exists(),
         "Unexpected or rejected report")
    for item in (path, path.with_suffix(".log")):
        data = item.read_bytes()
        if item.name in blobs:
            need(gzip.decompress(blobs[item.name]) == data, "Refusing to replace "+item.name)
        else:
            blobs[item.name] = gzip.compress(data,mtime=0)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--initialize", nargs=2, type=Path, metavar=("STAGE", "PARENT"))
    parser.add_argument("--source", type=Path, help="Also check the complete frozen launcher export")
    parser.add_argument("--add", nargs="+", type=Path, default=[], help="Original JSON files with adjacent logs")
    parser.add_argument("--compare", type=Path, help="Match original JSON and log bytes in this directory")
    parser.add_argument("--complete", action="store_true", help="Require automatic and AVX2 checks")
    args = parser.parse_args()
    need(digest((HERE/"preset.py").read_bytes()) == DRIVER and digest(REFERENCE.read_bytes()) == MANUAL,
         "Driver or reference changed")
    replay(preset.CHAT/"live.py", REFERENCE, [], REFERENCE.with_suffix(".log").read_bytes())
    old = {}
    if args.initialize:
        need(args.add and not RAW.exists() and all(not (HERE/k).exists() for k in SOURCE+GENERATED),
             "Require a fresh archive with a first report")
        proof = prepare(*args.initialize)
    else:
        proof = {k:(HERE/k).read_bytes() for k in SOURCE}
        allowed = {k+ext+".gz" for k in NAMES for ext in (".json", ".log")}
        for path in RAW.iterdir():
            need(path.name in allowed and path.is_file() and not path.is_symlink(), "Unexpected file")
            old[path.stem] = path.read_bytes()
        need(old and all((k+".json" in old) == (k+".log" in old) for k in NAMES), "Incomplete archive")
    source(proof, args.source)
    blobs = old.copy()
    for path in args.add:
        ingest(path, blobs)
    need(not args.complete or len(blobs) == 4, "Both reports required")
    if args.compare:
        for name,blob in blobs.items():
            need(gzip.decompress(blob) == (args.compare/name).read_bytes(), "Raw mismatch "+name)
    rows = {k:audit(k,blobs) for k in NAMES if k+".json" in blobs}
    if old:
        need(generate(old,rows,proof) == tuple((HERE/k).read_bytes() for k in GENERATED), "Archive changed")
    outputs = generate(blobs,rows,proof)
    if blobs != old:
        if args.initialize:
            RAW.mkdir()
            for k,v in proof.items():
                with (HERE/k).open("xb") as f:
                    f.write(v)
        for k in sorted(blobs.keys()-old.keys()):
            with (RAW/(k+".gz")).open("xb") as f:
                f.write(blobs[k])
        for k,v in zip(GENERATED, outputs, strict=True):
            (HERE/k).write_bytes(v)
    need({p.name:p.read_bytes() for p in RAW.iterdir()} == {k+".gz":v for k,v in blobs.items()} and
         proof == {k:(HERE/k).read_bytes() for k in SOURCE} and
         outputs == tuple((HERE/k).read_bytes() for k in GENERATED), "Archive readback")
    print("PASS launcher delta, manual reference and exact transcripts for", ", ".join(rows))


if __name__ == "__main__":
    main()
