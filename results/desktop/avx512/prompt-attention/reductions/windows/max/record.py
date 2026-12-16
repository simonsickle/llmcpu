"""Collect or compare the original Linux machine's retained source and test records."""
from argparse import ArgumentParser
import gzip
from io import BytesIO
import json
from pathlib import Path

import checks
from verify import (BASE, CHANGED, DRIVERS, EDIT, HERE, MODES, P, RUNS, SRC, TREE, WORK,
                    digest, hashes, i, inspect, need, read, sums)

LOCAL = Path("local-runs/slot113")
STAGE = LOCAL/"max113"
PREVIOUS = Path("/dev/shm/joint105/src")


def compress(data):
    stream = BytesIO()
    with gzip.GzipFile(filename="",fileobj=stream,mode="wb",compresslevel=9,mtime=0) as f:
        f.write(data)
    return stream.getvalue()


def originals():
    need((STAGE/"base").read_text().strip()==BASE and (STAGE/"tree").read_text().strip()==TREE,
         "Original Git identities")
    need(tuple((STAGE/"names").read_text().splitlines())==CHANGED, "Original source scope")
    read(STAGE/"candidate.patch",EDIT)
    for k in DRIVERS:
        need((HERE/k).read_bytes()==(LOCAL/"max"/k).read_bytes(), "Driver "+k)
    for k,data in checks.inputs().items():
        need((WORK/"checks"/k).read_bytes()==data.encode(), "Generated test "+k)
    old = hashes((STAGE/"before.sha256").read_text())
    after = (STAGE/"after.sha256").read_bytes()
    need(set(old)==set(CHANGED), "Parent file list")
    before = {k:read(PREVIOUS/k,old[k]).decode() for k in CHANGED}
    manifest = read(STAGE/"source.sha256","b0031e883d3c06204ae96e7c2f48a851e990ea1f021c0ceefc335ae25ea67a40")
    need(hashes(manifest.decode())==hashes((P/"variants/source.sha256").read_text()) | hashes(after.decode()),
         "Original 351-file manifest")
    raw = {k:(LOCAL/k).read_bytes().decode() for k in ("cross.log","graphs.log","linux.log")}
    raw["before"] = before
    for name in RUNS:
        raw[name] = {k:(WORK/name/k).read_bytes().decode()
                     for k in ("run.log","receipts.sha256","inputs.sha256","objects.json")}
    graph = WORK/"graphs"
    raw["report.json"] = (graph/"report.json").read_bytes().decode()
    raw["proofs"] = {k:(graph/k/"guard/proof.json").read_bytes().decode() for k in MODES}
    delta = (STAGE/"release.patch").read_bytes()
    report = inspect(raw,delta,hashes(after.decode()),source=SRC,physical=True)
    # Repeat the object reader's checks on the actual COFF and ELF files,
    # both direct probes and the statically linked operator in the graph.
    i.HERE = WORK/"checks"
    linked = (graph/"external/guard/candidate").read_bytes()
    for name,folder in (("fa512","direct"),("kv512","kv")):
        parser,obj,record = i.leaf(name,WORK/folder/"external.o")
        need(record==report["objects"][name], name+" object")
        ref = WORK/"OFF"/(name+"_external.obj")
        read(ref,record["coff_sha256"])
        parser.caller(linked,*parser.elf(obj.read_bytes()))
        if name=="fa512":
            for probe,binary in (("direct","probe"),("maximum","maximum")):
                result = parser.inspect(obj.with_suffix(".obj"),obj,WORK/probe/binary,ref)
                need(result==json.loads(raw[probe]["objects.json"]), probe+" caller")
    return {"native.json.gz":compress(i.encode(raw)), "release.patch.gz":compress(delta),
            "build.json":i.encode(report), "after.sha256":after}


def save(name, data, create):
    if create:
        with (HERE/name).open("xb") as f:
            f.write(data)
    else:
        need((HERE/name).read_bytes()==data, "Changed archive "+name)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument("--create",action="store_true")
    action.add_argument("--compare",action="store_true")
    args = cli.parse_args()
    for k,data in originals().items():
        save(k,data,args.create)
    save("SHA256SUMS",sums(),args.create)
    print("PASS original exports, ABI probes, graph links, Linux operators and compressed records")
