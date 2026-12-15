"""Compare independent Linux Granite builds with both original three-worker score proofs."""
import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
MODEL = next(p/"results/desktop/granite-routing/model" for p in HERE.parents
             if (p/"results/desktop/granite-routing/model/archive.py").is_file())
sys.path.insert(0, str(MODEL))
import archive
import study as s
from study import equal, need


CLOCKS = {"start_ms","ttft_ms","wall_ms","prompt_ms","predicted_ms","predicted_tps","gaps_ms"}
BINS = {"upstream":"build/upstream/bin/check-desktop-logits",
        "server":"build/linux/bin/llama-server", "checker":"build/linux/bin/check-desktop-logits"}
NAMES = tuple(f"rows55-scores-{layout}" for layout in archive.PROOFS)


def signature(doc):
    # Keep the complete request payloads, streams, traces and logits. The
    # parent validator separately checks every clock and binary digest.
    trials = []
    for trial in doc["trials"]:
        row = {k:v for k,v in trial.items() if k not in ("requests","setup_ms")}
        row["requests"] = [{k:v for k,v in item.items() if k not in CLOCKS}
                           for item in trial["requests"]]
        trials.append(row)
    identity = doc["identity"]
    files = {k:v for k,v in identity["files"].items() if k not in BINS}
    return dict(doc, identity=dict(identity, files=files), trials=trials)


def decode(record):
    raw, log = record
    doc = json.loads(raw,object_pairs_hook=s.req.unique)
    need(doc["kind"]=="scores","Need a score proof")
    s.verify(doc)
    need(archive.transcript(doc)==log, "Inconsistent score transcript")
    return doc


def compare(name, original, fresh):
    layout = archive.LABELS[name][1]
    need(archive.digest(original[0])==archive.PROOFS[layout], "Different reference for "+name)
    a, b = decode(original), decode(fresh)
    need(a["identity"]["settings"]["weights"]==layout, "Reference layout")
    equal(signature(b), signature(a), "Changed build inputs, output or dispatch for "+name)
    hashes = b["identity"]["files"]
    bins = {k:hashes[k] for k in BINS}
    need(len(set(bins.values()))==len(BINS), "Use distinct server, checker and upstream executables")
    return bins, dict(original=archive.digest(original[0]),sha256=archive.digest(fresh[0]),
                      console=archive.digest(fresh[1]),
                      fixed_values=b["fixed"]["upstream"]["values"]["logits"],
                      server_values_per_arm=sum(len(v)*s.WIDTH for v in b["trials"][0]["scores"].values()),
                      upstream_continuation_values=sum(v["values"]["logits"] for v in b["replay"].values()))


def files(folder):
    return archive.read([folder/(name+".json") for name in NAMES])


def check(records, source=None):
    old = files(MODEL/"raw")
    need(records.keys()==old.keys(),"Both layouts required")
    builds = {}
    reports = {}
    for name in NAMES:
        binaries, reports[name] = compare(name, old[name], records[name])
        need(not builds or builds==binaries,"Different binaries across layouts")
        builds = binaries
    hashes = json.loads(records[NAMES[0]][0])["identity"]["files"]
    groups = [(MODEL,{"run.py":"run.py","study.py":"study.py"}), (s.DESKTOP,{k:k for k in s.PUBLIC})]
    if source is not None:
        groups.append((source, {**BINS, **{k:k for k in (*s.SOURCE,*s.HELPERS)}}))
    for root, names in groups:
        for key, path in names.items():
            with (root/path).open("rb") as f:
                need(file_digest(f,"sha256").hexdigest()==hashes[key],"Different input "+path)
    manifest = dict(binaries=builds,reports=reports,
                    checks={k:sha256((HERE/k).read_bytes()).hexdigest() for k in ("check.py","test_rebuild.py")})
    return (json.dumps(manifest,indent=2,allow_nan=False)+"\n").encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fresh",type=Path,help="Compare two new JSON and log pairs")
    mode.add_argument("--archive",type=Path,help="Import original Linux rebuild recordings once")
    parser.add_argument("--source",type=Path,help="Verify release sources and executables under this root")
    args = parser.parse_args()
    folder = HERE/"raw"
    manifest = HERE/"manifest.json"
    data = files(args.fresh or args.archive or folder)
    summary = check(data,args.source)
    if args.archive:
        need(not manifest.exists(), "Existing manifest")
        folder.mkdir()
        for name,(raw,log) in data.items():
            for suffix, blob in ((".json",raw),(".log",log)):
                with (folder/(name+suffix)).open("xb") as out:
                    out.write(blob)
        with manifest.open("xb") as out:
            out.write(summary)
        need(files(folder)==data,"Archive round trip")
    if not args.fresh:
        need({p.name for p in folder.iterdir()}=={k+suf for k in NAMES for suf in (".json",".log")},
             "Archive file set")
        need(manifest.read_bytes()==summary,"Rebuild manifest or capture changed")
    print("Mapped and repacked score, delivery and kernel evidence match the two source proofs.")


if __name__=="__main__":
    main()
