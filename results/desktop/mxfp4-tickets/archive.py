"""Audit the portable archive, or import additional completed reports without replacing originals."""
from argparse import ArgumentParser
from pathlib import Path
import re

from evidence import (LABELS, OBSERVED, ROOT, check_sources, database as verified_routes,
                      digest, filename, label_for, need, validated)
from report import render, totals

PUBLIC = ("README.md","build.json","build.sh","derive.py","measure.py","test_measure.py",
          "oracle/graph.cpp","widths.cpp","archive.py","evidence.py","report.py","test_archive.py")
DB = ROOT/"routes/database.json"


def listed(text):
    out = {}
    for line in text.splitlines():
        sha, name = line.split("  ",1)
        need(re.fullmatch("[0-9a-f]{64}",sha) and name not in out, "Bad checksum list")
        out[name] = sha
    return out


def originals(folder, sums):
    need(not folder.is_symlink() and (not folder.exists() or folder.is_dir()), "Unexpected raw directory")
    raw = {}
    for p in folder.iterdir() if folder.is_dir() else ():
        key = label_for(p)
        need(p.is_file() and not p.is_symlink() and key not in raw, "Unexpected raw member")
        raw[key] = p.read_bytes()
        need(sums.get("raw/"+p.name) == digest(raw[key]), "Raw file changed " + p.name)
    need({n for n in sums if n.startswith("raw/")} == {"raw/"+filename(k) for k in raw},
         "Missing original report")
    return raw


def gather(original, incoming, complete):
    result = dict(original)
    visited = set()
    for p in incoming:
        key = label_for(p)
        need(p.is_file() and not p.is_symlink() and key not in visited, "Missing or duplicate input " + key)
        visited.add(key)
        contents = p.read_bytes()
        if key in result:
            need(result[key] == contents, "Refusing to replace original " + key)
        result[key] = contents
    need(result, "Supply one or more completed ticket reports")
    if complete:
        need(set(result) == set(LABELS), "Incomplete study, missing "+", ".join(k for k in LABELS if k not in result))
    return {name: result[name] for name in LABELS if name in result}


def stage(data, database):
    frozen = check_sources()
    need(data and not set(data)-set(LABELS), "Unrecognized input set")
    source = None
    if any(k in OBSERVED for k in data):
        need(database.is_file() and not database.is_symlink(), "Missing original routing trace")
        source = verified_routes(database.read_bytes())
        if DB.exists() and database.resolve()!=DB.resolve():
            need(source == verified_routes(DB.read_bytes()), "Local and supplied traces differ")
    records = [validated(k,data[k],frozen,source) for k in LABELS if k in data]
    outputs = render(records,data,source[0] if source else None)
    hashes = {}
    for name in PUBLIC:
        p = ROOT/name
        need(p.is_file() and not p.is_symlink(), "Unexpected source " + name)
        hashes[name] = digest(p.read_bytes())
    for k, contents in data.items():
        hashes["raw/"+filename(k)] = digest(contents)
    hashes.update({name:digest(body) for name,body in outputs.items()})
    outputs["SHA256SUMS"] = "".join(f"{hashes[k]}  {k}\n" for k in sorted(hashes)).encode()
    return records, outputs


def archive(importing, inputs, database, complete):
    folder = ROOT/"raw"
    sums = ROOT/"SHA256SUMS"
    need(not sums.is_symlink(), "Unexpected checksum path")
    old = originals(folder,listed(sums.read_text()) if sums.exists() else {})
    data = gather(old,inputs,complete)
    # Complete the full audit before exporting a single byte.
    records, results = stage(data,database)
    for name in results:
        dest = ROOT/name
        need(not dest.is_symlink() and (not dest.exists() or (dest.is_file() and dest.stat().st_nlink==1)),
             "Refusing linked or nonregular destination " + name)
    if importing:
        folder.mkdir(exist_ok=True)
        for k in data:
            if k not in old:
                with (folder/filename(k)).open("xb") as handle:
                    handle.write(data[k])
        for name,body in results.items():
            path = ROOT/name
            if not path.exists() or path.read_bytes()!=body:
                path.write_bytes(body)
    for name,body in results.items():
        need((ROOT/name).read_bytes()==body, "Derived report or checksum mismatch " + name)
    need(originals(folder,listed(sums.read_text())) == data,"Raw report set changed")
    t = totals(records)
    print(f"{len(records)}/{len(LABELS)} reports, {t['checked_fp32']:,} checked FP32 values, "
          f"{t['timed_graphs']:,} timed graph calls.")
    if len(records)<len(LABELS):
        print("Missing",", ".join(k for k in LABELS if k not in data))


def main():
    p = ArgumentParser(description=__doc__)
    action = p.add_mutually_exclusive_group()
    action.add_argument("--collect",nargs="+",type=Path,help="Merge named original JSON reports")
    action.add_argument("--import-dir",type=Path,help="Merge present canonical filenames from one source directory")
    p.add_argument("--routes",type=Path,default=DB,help="Singleton route trace when present in another directory")
    p.add_argument("--complete",action="store_true",help="Require the entire 17-report study")
    a = p.parse_args()
    files = a.collect or []
    if a.import_dir is not None:
        need(a.import_dir.is_dir(),"Expected an input directory")
        files = [a.import_dir/filename(k) for k in LABELS if (a.import_dir/filename(k)).exists()]
        need(files, "No recognized ticket reports in input directory")
    archive(bool(files),files,a.routes,a.complete)


if __name__=="__main__":
    main()
