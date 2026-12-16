"""Read back the native evidence on the original Linux guest and verify every input."""
from argparse import ArgumentParser
import gzip
from pathlib import Path
import re
import verify as v

RUN = v.ROOT/"local-runs/slot107"
STAGE = RUN/"score107"
WORK = Path("/dev/shm/score107")


def text(path):
    return path.read_bytes().decode()


def check_inputs(lines):
    for path,h in v.hashes(lines).items():
        v.need(v.digest((v.ROOT/path).read_bytes())==h,"Changed file "+path)


def capture():
    v.need((STAGE/"link.json").read_bytes()==v.LINK.read_bytes(),"Different server receipt")
    for folder,files in (("score",("patch.py","fa512_scores.inc")),("probe",("probe.sh","probe.cpp")),
                         ("graph",("graph.py",))):
        for k in files:
            v.need((v.HERE/k).read_bytes()==(RUN/folder/k).read_bytes(),"Different program "+k)
    raw = {k:text(RUN/k) for k in ("stage.log","probe.log","compile.log","graphs.log")}
    raw["originals"] = {k:text(STAGE/"originals"/k) for k in v.BEFORE}
    raw["graphs"] = {k:text(WORK/k/"proof.json") for k in v.MODES}
    raw["probes"] = {}
    for k in v.TOOLS:
        folder = WORK/("probe-"+k)
        raw["probes"][k] = row = {f:text(folder/f) for f in ("compiler.log","inputs.sha256","receipts.sha256","run.log")}
        check_inputs(row["inputs.sha256"])
    check_inputs("\n".join(s for s in raw["compile.log"].splitlines() if re.match(r"^[0-9a-f]{64}  /",s)))
    check_inputs(text(STAGE/"server.sha256"))
    items = {k+".gz":gzip.compress((STAGE/k).read_bytes(),mtime=0) for k in v.PATCHES}
    items["after.sha256"] = (STAGE/"after.sha256").read_bytes()
    items["native.json.gz"] = gzip.compress(v.encode(raw),mtime=0)
    info = v.inspect(items,history=True,physical=True)
    v.need(v.digest((WORK/"src/build/linux/bin/llama-server").read_bytes())==info["binary"],"Linked executable")
    items["build.json"] = v.encode(info)
    return items


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--record",action="store_true")
    group.add_argument("--compare",action="store_true")
    args = cli.parse_args()
    items = capture()
    if args.record:
        v.need(all(not (v.HERE/k).exists() for k in (*items,"SHA256SUMS")),"Fresh archive required")
        for k,body in items.items():
            with (v.HERE/k).open("xb") as out:
                out.write(body)
        with (v.HERE/"SHA256SUMS").open("xb") as out:
            out.write(v.sums())
    for k,body in items.items():
        actual = (v.HERE/k).read_bytes()
        if k.endswith(".gz"):
            actual,body = gzip.decompress(actual),gzip.decompress(body)
        v.need(actual==body,"Changed capture "+k)
    v.need((v.HERE/"SHA256SUMS").read_bytes()==v.sums(),"Archive digests")
    print("PASS original probe inputs, both operators and graph programs")
