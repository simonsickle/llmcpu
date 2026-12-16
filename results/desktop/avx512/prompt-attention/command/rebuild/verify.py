"""Rebuild the three launcher changes and match the integrated server, script and operator hashes."""
from argparse import ArgumentParser
import gzip
import json
from pathlib import Path
import subprocess as sp
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
RESULTS = next(p/"results/desktop" for p in HERE.parents if (p/"results/desktop/kv-wide/four/preset").is_dir())
FOUR = RESULTS/"kv-wide/four"
W = RESULTS/"avx512/prompt-attention/windows"
sys.path.insert(0,str(FOUR))
from check import need, files, hashes, ledger, digest

DOCS = ["README.md","verify.py","release.patch.gz","source.sha256"]
BINARY = "build/linux/bin/llama-server"


def sums():
    return ledger({k:digest((HERE/k).read_bytes()) for k in DOCS})


def script_pins(patch):
    first = json.loads(gzip.decompress((FOUR/"preset/source.json.gz").read_bytes()))
    sources = first["originals"]
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        for k,body in sources.items():
            (path/k).parent.mkdir(parents=True,exist_ok=True)
            (path/k).write_bytes(body.encode())
        pins = {}
        for study in (FOUR/"preset",FOUR/"launcher",None):
            delta = gzip.decompress((study/"release.patch.gz").read_bytes()) if study else patch
            sp.run(["patch","-p1","-F0","--batch","--forward","-s"],cwd=path,check=True,input=delta)
            if study == FOUR/"preset":
                pins.update(hashes(first["after.sha256"]))
            elif study:
                pins.update(hashes((study/"after.sha256").read_text()))
            else:
                for k in ("scripts/local.py","tests/test_desktop.py"):
                    pins[k] = digest((path/k).read_bytes())
            actual = {str(p.relative_to(path)):digest(p.read_bytes()) for p in path.rglob("*") if p.is_file()}
            need(pins==actual,"Launcher reconstruction")
        return pins


def check(delta):
    for script in (W/"verify.py",W/"graphs/check.py",FOUR/"launcher/collect.py"):
        sp.run([sys.executable,"-BS",script],check=True,stdout=sp.DEVNULL)
    inputs = json.loads((W/"build.json").read_bytes())["sources"]
    compiled = json.loads((W/"graphs/build.json").read_bytes())["servers"]["normal"]
    pins = script_pins(delta)
    inputs.update(pins)
    recorded = hashes((HERE.parent/"after.sha256").read_text())
    native = hashes((W/"after.sha256").read_text())
    updated = {k:pins[k] for k in ("scripts/local.py","tests/test_desktop.py")}
    need(recorded == native | updated, "Command source manifest")
    check = json.loads((HERE.parent/"captures.json").read_bytes())
    need(check["server"]==compiled and check["pack"] is True, "Unexpected server or options")
    report = json.loads(gzip.decompress((HERE.parent/"raw/cli99-check.json.gz").read_bytes()))["inputs"]
    for k,h in inputs.items():
        if k.startswith("scripts/") or k in recorded:
            need(report["files"][k]==h, "Recorded input "+k)
    need(report["files"][BINARY]==compiled, "Linux binary")
    return inputs,compiled


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--source",type=Path,help="Complete command source export")
    cli.add_argument("--record",type=Path,help="Original two-file preset change")
    args = cli.parse_args()
    target = HERE/"release.patch.gz"
    if args.record:
        delta = args.record.read_bytes()
        inputs,compiled = check(delta)
        need(args.source and files(args.source)==inputs and
             digest((args.source/BINARY).read_bytes())==compiled,"Original source or server")
        for k,data in [("release.patch.gz",gzip.compress(delta,mtime=0)),("source.sha256",ledger(inputs))]:
            with (HERE/k).open("xb") as out:
                out.write(data)
        with (HERE/"SHA256SUMS").open("xb") as out:
            out.write(sums())
    need(sums()==(HERE/"SHA256SUMS").read_bytes(), "Source archive changed")
    pins,server = check(gzip.decompress(target.read_bytes()))
    need(ledger(pins)==(HERE/"source.sha256").read_bytes(),"Source hashes")
    if args.source:
        need(files(args.source)==pins and digest((args.source/BINARY).read_bytes())==server,
             "Different source or server")
    print("PASS integrated command and three launcher changes",len(pins),"files",server)


if __name__=="__main__":
    main()
