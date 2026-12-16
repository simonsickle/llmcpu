"""Capture the original schema fixture or compare the published files to the lab records."""
from argparse import ArgumentParser
import gzip
import json
from pathlib import Path
import verify as v

R = v.ROOT/"local-runs/slot108"
STAGE = R/"schema108"
WORK = Path("/dev/shm/schema108")


def text(path):
    return path.read_bytes().decode()


def capture():
    for k in (*v.TOOLS,"schema_forecast.hpp"):
        v.need((R/k).read_bytes()==(v.HERE/k).read_bytes(),"Different tool "+k)
    link = (STAGE/"link.json").read_bytes()
    v.need(link==v.LINK.read_bytes(),"Different link record")
    before = {}
    for name in v.BEFORE:
        source = WORK/"src" if Path(name).name in ("splice.hpp","suffix.hpp") else STAGE/"originals"
        before[name] = text(source/name)
    logs = {k:text(WORK/"trace"/k) for k in v.LOGS}
    for row in logs["inputs.sha256"].splitlines():
        expected,path = row.split("  ",1)
        v.need(v.sha(Path(path).read_bytes())==expected,"Different input "+path)
    for name,h in v.PROGRAMS.items():
        v.need(v.sha((WORK/"trace"/name).read_bytes())==h,"Different native program "+name)
    raw = {"originals":before,"logs":logs,"stage.log":text(R/"stage.log"),"link_sha256":v.sha(link)}
    data = {"after.sha256":(STAGE/"after.sha256").read_bytes(),"result.log":logs["native.log"].encode(),
            "native.json.gz":gzip.compress((json.dumps(raw,indent=2,sort_keys=True)+"\n").encode(),mtime=0)}
    for k in v.PATCHES:
        data[k+".gz"] = gzip.compress((STAGE/k).read_bytes(),mtime=0)
    files = v.verify(data,history=True)
    for k,body in files.items():
        v.need((WORK/"src"/k).read_bytes()==body,"Different source export "+k)
    return data


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    opts = parser.add_mutually_exclusive_group(required=True)
    opts.add_argument("--record",action="store_true")
    opts.add_argument("--compare",action="store_true")
    args = parser.parse_args()
    data = capture()
    if args.record:
        v.need(all(not (v.HERE/k).exists() for k in (*data,"SHA256SUMS")),"New archive required")
        v.export(data,v.HERE)
        v.export({"SHA256SUMS":v.sums()},v.HERE)
    for k,expected in data.items():
        actual = (v.HERE/k).read_bytes()
        if k.endswith(".gz"):
            actual,expected = gzip.decompress(actual),gzip.decompress(expected)
        v.need(actual==expected,"Original record changed "+k)
    v.need((v.HERE/"SHA256SUMS").read_bytes()==v.sums(),"Archive hashes")
    print("PASS original compiler inputs, executables, source export and link record")
