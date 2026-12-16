"""Reconstruct the incremental change and replay the fenced-array fixtures."""
from argparse import ArgumentParser
import gzip
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import re
import subprocess as sp
import sys

import patch as fence

HERE=Path(__file__).resolve().parent
PARENT=HERE.parent
spec=spec_from_file_location("original_forecast",PARENT/"verify.py")
prior=module_from_spec(spec)
spec.loader.exec_module(prior)
need,sha=prior.need,prior.sha
HEADER="src/desktop/row_forecast.hpp"
TOOLS=("patch.py","fence.cpp","trace.sh")
PROGRAMS=("native","sanitized")
DELTA=("candidate.patch","fence.patch","release.patch")
RESULT=("PASS 96 paired prefixes, original learner, partial and unsupported openings\n"
        "PASS six-ID opener, exact literal precedence, trial cap, reset and disabled path\n")
FIXED=("README.md","verify.py","pieces.py","link.py",*TOOLS,"link.json","after.sha256","launch.sha256",
       *(k+".gz" for k in DELTA))


def ledger():
    return prior.ledger({k:sha((HERE/k).read_bytes()) for k in (*FIXED,"native.json")})


def readback(path):
    logs={k:(path/k).read_text() for k in prior.LOGS}
    return dict(logs=logs,programs={k:sha((path/k).read_bytes()) for k in PROGRAMS})


def fixtures(raw,files):
    for row in raw.values():
        need(set(row["programs"])==set(PROGRAMS) and
             all(re.fullmatch("[0-9a-f]{64}",h) for h in row["programs"].values()),"Program hashes")
    old=raw["original"]
    prior.fixture(old["logs"],files,old["programs"])
    data=raw["fence"]
    logs=data["logs"]
    need(logs["native.log"]==logs["sanitized.log"]==RESULT,"Fenced input checks")
    names=("row_forecast.hpp","schema_forecast.hpp","splice.hpp","suffix.hpp")
    expected=[(k,sha((HERE/k).read_bytes())) for k in TOOLS]
    expected.extend((k,sha(files[prior.SRC+k])) for k in names)
    rows=[s.split("  ",1) for s in logs["inputs.sha256"].splitlines()]
    need([(Path(k).name,h) for h,k in rows]==expected,"Fixture input hashes")
    values={"inputs.sha256":sha(logs["inputs.sha256"].encode()),
            "original/SHA256SUMS":sha(old["logs"]["SHA256SUMS"].encode()),
            **{k:data["programs"][k] for k in PROGRAMS},**{k+".log":sha(RESULT.encode()) for k in PROGRAMS}}
    need(logs["SHA256SUMS"]=="".join(v+"  "+k+"\n" for k,v in values.items()),"Nested fixture receipts")


def sources(history):
    need((PARENT/"SHA256SUMS").read_bytes()==prior.sums(),"Parent archive")
    raw={k:(PARENT/k).read_bytes() for k in prior.DATA}
    old=prior.verify(raw,history)
    change={k:gzip.decompress((HERE/(k+".gz")).read_bytes()) for k in DELTA}
    need(fence.change(old[HEADER])==change["candidate.patch"],"Fence generator")
    before={k:v.encode() for k,v in json.loads(gzip.decompress(raw["native.json.gz"]))["originals"].items()}
    files=prior.apply(old,change["candidate.patch"])
    need(files==prior.apply(old,change["fence.patch"])==prior.apply(before,change["release.patch"]),
         "Different incremental or combined patch")
    need(set(files)==set(old) and {k for k in old if old[k]!=files[k]}=={HEADER},"Expected one new matcher")
    hashes={k:sha(v) for k,v in files.items() if v!=before.get(k)}
    need(prior.ledger(hashes)==(HERE/"after.sha256").read_bytes(),"Updated sources")
    link=json.loads((HERE/"link.json").read_bytes())
    need(link["changed"]==hashes and link["patch"]==sha(change["release.patch"]),"Different linked variant")
    sp.run([sys.executable,"-BS",HERE/"link.py",HERE/"link.json"],check=True)
    return files,link["products"]["bin/llama-server"]


def pins(files,server):
    parent=PARENT/"serve"
    manifest={k:h for h,k in (s.split("  ",1) for s in (parent/"launch.sha256").read_text().splitlines())}
    for k in ("run.py","schema_protocol.py"):
        need(manifest["driver/"+k]==sha((parent/k).read_bytes()),"Different controller")
    need(manifest[HEADER]==fence.PARENT,"Unexpected original prefix matcher")
    manifest[HEADER]=sha(files[HEADER])
    manifest["build/linux/bin/llama-server"]=server
    need(prior.ledger(manifest)==(HERE/"launch.sha256").read_bytes(),"Unexpected launch differences")


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--history",action="store_true")
    cli.add_argument("--fresh",type=Path)
    cli.add_argument("--record",action="store_true")
    cli.add_argument("--source",type=Path)
    cli.add_argument("--unpack",type=Path)
    a=cli.parse_args()
    out=HERE/"native.json"
    if not a.record:
        need((HERE/"SHA256SUMS").read_bytes()==ledger(),"Archive check")
    files,server=sources(a.history)
    pins(files,server)
    if a.source:
        need(all((a.source/k).read_bytes()==v for k,v in files.items()),"Different candidate export")
        need(sha((a.source/"build/linux/bin/llama-server").read_bytes())==server,"Different server")
    if a.fresh:
        raw=dict(original=readback(a.fresh/"original"),fence=readback(a.fresh))
        fixtures(raw,files)
    if a.record:
        need(a.fresh and a.source and not (HERE/"SHA256SUMS").exists(),"New recording needs both original inputs")
        with out.open("x") as f:
            f.write(json.dumps(raw,sort_keys=True,indent=2)+"\n")
        with (HERE/"SHA256SUMS").open("xb") as f:
            f.write(ledger())
    saved=json.loads(out.read_bytes())
    fixtures(saved,files)
    if a.source and a.fresh:
        need(raw==saved,"Original receipt changed")
    if a.unpack:
        a.unpack.mkdir()
        prior.export(files,a.unpack)
    print("PASS both matchers, three patch paths, launch manifest and both fixture builds")


if __name__=="__main__":
    main()
