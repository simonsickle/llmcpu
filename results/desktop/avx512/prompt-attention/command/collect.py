"""Append original CLI reports and reconstruct their summaries and console transcripts."""
from argparse import ArgumentParser
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess as sp
import sys
from tempfile import TemporaryDirectory

import chat
from chat import need

HERE = Path(__file__).resolve().parent
PHASES = ("cli99-check", "cli99-time")
FIXED = ("README.md","chat.py","collect.py","test_chat.py","test_collect.py")
GENERATED = ("summary.md","captures.json","SHA256SUMS")
PINS = "after.sha256"


def digest(data):
    return sha256(data).hexdigest()


def names(stem):
    return (stem+".json", stem+".log")


def ingest(records, path):
    need(path.stem in PHASES and path.suffix == ".json" and
         not path.with_suffix(".rejected.json").exists(), "Unexpected or rejected capture")
    for name in names(path.stem):
        raw = (path.parent/name).read_bytes()
        if name in records:
            need(gzip.decompress(records[name]) == raw, "Refusing to replace "+name)
        else:
            records[name] = gzip.compress(raw,mtime=0)


def summary(docs, ids):
    features = ["paired long-context decoding with prefetch", "wide prompt products"]
    if ids["pack"]:
        features.append("key transposition")
    if ids["mask"]:
        features.append("uniform mask shortcuts")
    lines = ["# Qwen3 0.6B whole-command comparison", "",
             "[Method](README.md) · [Capture hashes](captures.json) · [Launcher inputs](after.sha256)", "",
             "A uses ordinary chat. B adds `--tuned-ops`. All commands processed 5,242 uncached tokens and "
             "generated four tokens. Each returned `50%` and exited successfully. B enabled "+
             ", ".join(features[:-1])+" and "+features[-1]+".", ""]
    for stem,doc in docs.items():
        title = "Command check" if doc["phase"] == "check" else "Four timed pairs"
        lines += [f"[{title}](raw/{stem}.json.gz) · [Console](raw/{stem}.log.gz)", ""]
    if PHASES[1] in docs:
        lines += ["Each launch starts a new server. Separate medians are in milliseconds. "
                  "Paired ratios divide A by B within each round. Above one favors B. Combined divides total times. "
                  "AB and BA indicate which command ran first.", "",
                  "| Interval | A ms | B ms | Paired median | B wins | AB | BA | Combined |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for key,title in (("command_ms","Launch to process exit"),("stdout_ms","Launch to first stdout byte"),
                          ("prompt_ms","Server prompt processing"),("ttft_ms","Request to first output event"),
                          ("visible_ms","Request to first visible event")):
            r = docs[PHASES[1]]["summary"][key]
            lines.append(f'| {title} | {r["a_ms"]:.2f} | {r["b_ms"]:.2f} | {r["median"]:.4f}× | '
                         f'{r["wins"]}/4 | {r["a_first"]:.4f}× | {r["b_first"]:.4f}× | {r["combined"]:.4f}× |')
        lines += ["", "Command times include interpreter startup, model setup, generation and shutdown. "
                  "The OS can retain model pages. Request and server times exclude setup.", ""]
    return "\n".join(lines).encode()


def generate(records, pins, args):
    need(set(records) in (set(names(PHASES[0])), set(names(PHASES[0])+names(PHASES[1]))), "Missing report or log")
    original = {k:gzip.decompress(v) for k,v in records.items()}
    docs = {k:json.loads(original[k+".json"]) for k in PHASES if k+".json" in original}
    ids = docs[PHASES[0]]["inputs"]
    binary = ids["files"][chat.live.SERVER]
    need(not args.server_sha or binary == args.server_sha, "Server hash")
    need(not args.pins or pins == args.pins.read_bytes(), "Source manifest")
    flags = []
    for key, opt in [("pack","--pack"), ("mask","--uniform-mask")]:
        need(type(ids[key]) is bool, "Non-boolean flag")
        if ids[key]:
            flags.append(opt)
    need((not args.pack or ids["pack"]) and (not args.uniform_mask or ids["mask"]), "Feature selection")
    with TemporaryDirectory() as td:
        temp = Path(td)
        (temp/PINS).write_bytes(pins)
        for stem in docs:
            path = temp/(stem+".json")
            path.write_bytes(original[path.name])
            proof = [] if stem == PHASES[0] else ["--proof",temp/(PHASES[0]+".json")]
            transcript = sp.check_output([sys.executable,"-BS",chat.__file__,"audit","--out",path,
                                          "--pins",temp/PINS,"--server-sha",binary,*flags,*proof])
            need(transcript == original[stem+".log"], "Changed console "+stem)
    index = dict(server=binary, pins=digest(pins), pack=ids["pack"], mask=ids["mask"],
                 earlier=ids["earlier"], manual=ids["manual"], files={k:digest(v) for k,v in original.items()})
    result = {"summary.md":summary(docs,ids), "captures.json":(json.dumps(index,indent=2,sort_keys=True)+"\n").encode()}
    data = {k:(HERE/k).read_bytes() for k in FIXED} | result | {PINS:pins}
    data.update({"raw/"+k+".gz":v for k,v in records.items()})
    result["SHA256SUMS"] = "".join(f"{digest(data[k])}  {k}\n" for k in sorted(data)).encode()
    return result


def main(argv=None):
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--initialize", action="store_true")
    cli.add_argument("--pins", type=Path)
    cli.add_argument("--server-sha")
    cli.add_argument("--pack", action="store_true")
    cli.add_argument("--uniform-mask", action="store_true")
    cli.add_argument("--add", type=Path, nargs="+", default=[])
    cli.add_argument("--compare", type=Path)
    cli.add_argument("--complete", action="store_true")
    args = cli.parse_args(argv)
    raw = HERE/"raw"
    old = {}
    if args.initialize:
        need(args.add and args.pins and args.server_sha and
             all(not (HERE/k).exists() and not (HERE/k).is_symlink() for k in (*GENERATED,"raw",PINS)),
             "Provide inputs for a new archive")
        pins = args.pins.read_bytes()
    else:
        pins = (HERE/PINS).read_bytes()
        for p in raw.iterdir():
            need(p.suffix == ".gz" and p.is_file() and not p.is_symlink(), "Unexpected capture file")
            old[p.stem] = p.read_bytes()
        need(generate(old,pins,args) == {k:(HERE/k).read_bytes() for k in GENERATED}, "Changed archive")
    records = old.copy()
    for path in args.add:
        ingest(records,path)
    if args.complete:
        need("cli99-time.json" in records, "Missing timing")
    if args.compare:
        for stem in PHASES:
            if stem+".json" in records:
                ingest(records,args.compare/(stem+".json"))
    if records != old:
        updates = generate(records,pins,args)
        if args.initialize:
            raw.mkdir()
            with (HERE/PINS).open("xb") as f:
                f.write(pins)
        for key in sorted(records.keys()-old.keys()):
            with (raw/(key+".gz")).open("xb") as f:
                f.write(records[key])
        for key, data in updates.items():
            (HERE/key).write_bytes(data)
        need({p.name:p.read_bytes() for p in raw.iterdir()} == {k+".gz":v for k,v in records.items()} and
             (HERE/PINS).read_bytes() == pins and all((HERE/k).read_bytes() == v for k,v in updates.items()),
             "Archive readback")
    print("PASS",len(records)//2,"whole-command reports and original transcripts")


if __name__ == "__main__":
    main()
