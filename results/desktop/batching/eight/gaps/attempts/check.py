"""Replay rejected Granite launches without adding samples to the timing study."""
from argparse import ArgumentParser
from pathlib import Path
import gzip
import re
import sys

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent/"study"
sys.path.insert(0, str(STUDY))
import archive
import clockcheck as ck
import timing
from cases import need, sha
from verify import equal, read

NAME = "gap62-rows-granite-time6-v3"
ERROR = "No overlapping replacement"
EXT = ("json", "log")


def prerequisite():
    for name, pin in archive.TOOLS.items():
        need(sha(archive.read(STUDY/name)) == pin, "Changed controller "+name)
    label = NAME.replace("time6", "full")
    raw, log = archive.contents(label)
    need(sha(raw) == "a0cb2794ea2d0eb3a35082a38b1e843a90fa07c099413891102dbaee53d848d9",
         "Different Granite score gate")
    check, proof = archive.proof(label, raw, log, archive.native(STUDY.parent))
    need(check["verdict"] == "PASS" and check["tag"] == "gapsafe62", "Missing score proof")
    return ck.metadata(sha(raw), proof["meta"], 6), {r["case"]: r for r in proof["launches"][0]["rows"]}


def replay(raw, log, meta, ref):
    doc = read(raw)
    need(set(doc) == {"meta", "launches", "invalid"} and doc["invalid"] == ERROR, "Wrong rejection")
    equal(doc["meta"], meta, "Changed controller, proof or pair count")
    schedule = list(ck.order(6))
    runs = doc["launches"]
    need(1 <= len(runs) <= len(schedule), "Unexpected launch count")
    prefix = []
    for i, run in enumerate(runs):
        pair, arm, layout = schedule[i]
        try:
            ck.check_launch(run, pair, arm, layout, ref, meta["profile"])
        except ValueError as exc:
            need(i == len(runs)-1 and str(exc) == ERROR, "Unexpected failure")
            break
        prefix.append(timing.line(run))
    else:
        raise ValueError("The original checker accepted the final launch")
    lines = log.decode().splitlines()
    need(lines[:len(prefix)+1] == prefix+["Traceback (most recent call last):"] and
         lines[-1] == "ValueError: "+ERROR, "Changed console transcript")
    # Slot 2 serves the short request and its replacement. A different slot
    # must span both the replacement's submission and its first token.
    rows = run["phases"]["refill"]["rows"]
    start, first = rows[-1]["clock_ns"][:2]
    windows = [row["clock_ns"][1:3] for row in rows if row["slot"] != 2]
    need(windows and not any(a < start < first < b for a, b in windows), "Replacement overlapped")
    return pair, arm, len(prefix), start, first, min(a for a,b in windows)


def verify(packed):
    meta, ref = prerequisite()
    names = {int(k.split(".")[0]) for k in packed}
    need(119 in names and set(packed) == {f"{n}.{e}.gz" for n in names for e in EXT}, "Incomplete archive")
    rows = ["# Excluded Granite timings", "",
            "All attempts below failed the replacement overlap check. No launch from these attempts "
            "contributes to the [paired results](../study/summary.md). Times are in milliseconds "
            "from the refill wave’s barrier. The first token in another slot is the earliest among "
            "the three other long requests.", "",
            "| Attempt | Pair | Scheduler | Earlier launches checked | Replacement sent | Replacement first token | First token in another slot |",
            "| --- | ---: | --- | ---: | ---: | ---: | ---: |"]
    for n in sorted(names):
        pair, arm, done, start, first, other = replay(
            *(gzip.decompress(packed[f"{n}.{e}.gz"]) for e in EXT), meta, ref)
        rows.append(f"| [{n}](raw/{n}.json.gz) · [Log](raw/{n}.log.gz) | {pair} | {arm} | {done} "
                    f"| {start/1e6:.3f} | {first/1e6:.3f} | {other/1e6:.3f} |")
    rows += ["", "[Why the attempts were excluded](README.md)"]
    data = {name:archive.read(HERE/name) for name in ("check.py", "README.md")}
    data.update({"raw/"+name:body for name,body in packed.items()})
    data["summary.md"] = ("\n".join(rows)+"\n").encode()
    sums = "".join(f"{sha(data[k])}  {k}\n" for k in sorted(data)).encode()
    return {"summary.md":data["summary.md"], "SHA256SUMS":sums}


def original(folder):
    match = re.fullmatch(r"rejected([1-9][0-9]*)", folder.name)
    need(match, "Expected a rejected series directory")
    data = {ext:archive.read(folder/(NAME+"."+ext)) for ext in EXT}
    equal(read(archive.read(folder/"hash.json")), {k:sha(v) for k,v in data.items()}, "Changed original files")
    return {f"{match[1]}.{k}.gz":v for k,v in data.items()}


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--add", nargs="+", type=Path, default=[])
    p.add_argument("--compare", nargs="+", type=Path, default=[])
    args = p.parse_args()
    root = HERE/"raw"
    old = {k.name:archive.read(k) for k in root.iterdir()} if root.exists() else {}
    if old:
        for k,v in verify(old).items():
            need(archive.read(HERE/k) == v, "Changed archive "+k)
    else:
        need(args.add and not (HERE/"SHA256SUMS").exists(), "Missing rejection records")
    packed = old.copy()
    for folder in args.add:
        for key,body in original(folder).items():
            packed.setdefault(key, gzip.compress(body, mtime=0))
            need(gzip.decompress(packed[key]) == body, "Conflicting rejection "+key)
    for folder in args.compare:
        for key,body in original(folder).items():
            need(gzip.decompress(packed[key]) == body, "Source mismatch "+key)
    files = verify(packed)
    if packed != old:
        root.mkdir(exist_ok=True)
        for name in sorted(packed.keys()-old.keys()):
            with (root/name).open("xb") as f:
                f.write(packed[name])
        for name,body in files.items():
            (HERE/name).write_bytes(body)
    print("PASS", len(packed)//2, "replacement overlap rejections reproduced")


if __name__ == "__main__":
    main()
