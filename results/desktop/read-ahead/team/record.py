"""Original Linux machine only. Verify and preserve the exact native trial receipts."""
from argparse import ArgumentParser
import gzip
import json
from pathlib import Path
import verify as v

R = v.ROOT/"local-runs/slot106"
STAGE = R/"team106"
WORK = Path("/dev/shm/team106")


def read(path):
    return path.read_bytes().decode()


def capture():
    for k in ("patch.py","raw_team.hpp","trace.cpp","trace.sh"):
        folder = "fixture" if k.startswith("trace.") else "worker"
        v.need((v.HERE/k).read_bytes()==(R/folder/k).read_bytes(),"Different fixture file "+k)
    body = {k:read(R/k) for k in ("stage.log","fixture.log")}
    body["base"] = v.BASE
    body["originals"] = {k:read(STAGE/"originals"/k) for k in v.BEFORE}
    body["counts"] = read(WORK/"trace/counts")
    for mode,h in v.PROGRAMS.items():
        folder = WORK/mode
        body[mode] = {k:read(folder/k) for k in v.LOGS}
        v.need(v.sha((folder/"trace").read_bytes())==h,"Different executable "+mode)
        v.need(body["counts"]==read(folder/"counts"),"Different route counts")
        for line in body[mode]["inputs.sha256"].splitlines():
            digest,name = line.split("  ",1)
            v.need(v.sha((v.ROOT/name).read_bytes())==digest,"Changed input "+name)
    raw = (json.dumps(body,sort_keys=True,indent=2)+"\n").encode()
    items = {"native.json.gz":gzip.compress(raw,mtime=0),
             "after.sha256":(STAGE/"after.sha256").read_bytes(),
             "result.log":(WORK/"trace/result.log").read_bytes()}
    for name in v.PATCHES:
        items[name+".gz"] = gzip.compress((STAGE/name).read_bytes(),mtime=0)
    files = v.verify(items,history=True)
    v.need(all((WORK/"src"/k).read_bytes()==data for k,data in files.items()),"Different source export")
    return items


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record",action="store_true")
    mode.add_argument("--compare",action="store_true")
    args = parser.parse_args()
    items = capture()
    if args.record:
        v.need(all(not (v.HERE/k).exists() for k in (*items,"SHA256SUMS")),"Fresh archive required")
        for k,data in items.items():
            with (v.HERE/k).open("xb") as out:
                out.write(data)
        with (v.HERE/"SHA256SUMS").open("xb") as out:
            out.write(v.sums())
    for k,reference in items.items():
        actual = (v.HERE/k).read_bytes()
        if k.endswith(".gz"):
            actual,reference = gzip.decompress(actual),gzip.decompress(reference)
        v.need(actual==reference,"Original changed "+k)
    v.need((v.HERE/"SHA256SUMS").read_bytes()==v.sums(),"Manifest changed")
    print("PASS all original files, test executables and GCC receipts")
