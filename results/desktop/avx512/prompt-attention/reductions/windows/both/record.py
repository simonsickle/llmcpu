"""Collect or compare the original Linux machine's retained build and test files."""
from argparse import ArgumentParser
import gzip
from io import BytesIO
import json
from pathlib import Path
import subprocess as sp

import checks
from graphs import i, need, read
from source import (CHANGED, FIRST, FIRST_OBJ, HERE, MAXIMUM, PARENT, RELOCATION, SOFT, SRC, WORK,
                    digest, hashes)
from verify import CALLERS, DRIVERS, MODES, inspect, sums

LOCAL = Path("local-runs/slot114")
BEFORE = Path("/dev/shm/max113/src")
STAGE = LOCAL/"final114"
TRIAL = LOCAL/"soft114"


def compress(data):
    stream = BytesIO()
    with gzip.GzipFile(filename="",fileobj=stream,mode="wb",compresslevel=9,mtime=0) as f:
        f.write(data)
    return stream.getvalue()


def inputs():
    for k in DRIVERS:
        script = (LOCAL/"softmax"/k).read_bytes()
        if k=="checks.py":
            # The public adapter has exactly one different path to the earlier study.
            script = script.replace(b'Path(__file__).resolve().parents[2]/"slot113/max/checks.py"',
                                    b'Path("results/desktop/avx512/prompt-attention/reductions/windows/max/checks.py")')
        need((HERE/k).read_bytes()==script, "Driver "+k)
    for k,body in checks.inputs().items():
        need((WORK/"checks"/k).read_bytes()==body.encode(), "Generated input "+k)
    for stage in (TRIAL,STAGE):
        need((stage/"base").read_text().strip()==MAXIMUM and tuple((stage/"names").read_text().splitlines())==CHANGED,
             "Parent tree and changed paths")
        need(hashes((stage/"before.sha256").read_text())=={k:digest((BEFORE/k).read_bytes()) for k in CHANGED},
             "Maximum export")
    need((TRIAL/"tree").read_text().strip()==FIRST, "Initial tree")
    read(TRIAL/"candidate.patch","b30c4413a3968e8136798d39c18aa2b1f5b970855ac2969bc93a885a0a60194d")
    first = hashes((TRIAL/"after.sha256").read_text())
    for k,h in first.items():
        read(Path("/dev/shm/soft114/src")/k,h)
    coff = Path("/dev/shm/soft114-leaf/fa512_external.obj")
    read(coff,FIRST_OBJ)
    records = sp.check_output(["objdump","-r","-j",".text",coff],text=True)
    need([s for s in records.splitlines() if "IMAGE_REL_" in s]==[RELOCATION], "Original COFF relocation")
    source = {k:digest((STAGE/(k+".patch")).read_bytes()) for k in ("candidate","release","all")}
    source.update(base=MAXIMUM,tree=(STAGE/"tree").read_text().strip(),
                  manifest=digest((STAGE/"source.sha256").read_bytes()))
    return dict(source=source,first_after=first,original_softmax=(BEFORE/SOFT).read_bytes().decode())


def originals():
    raw = inputs()
    old = Path("/dev/shm/max113-proof/kv/external.obj").read_bytes()
    new = (WORK/"kv/external.obj").read_bytes()
    need(old[:4]==new[:4] and old[8:]==new[8:], "Changed decode object outside timestamp")
    raw["decode_coff"] = dict(object=new.hex(), prior_timestamp=old[4:8].hex())
    for k in ("leaf.log","cross.log","graphs.log","linux.log"):
        raw[k] = (LOCAL/k).read_bytes().decode()
    for name in CALLERS:
        raw[name] = {k:(WORK/name/k).read_bytes().decode()
                     for k in ("run.log","receipts.sha256","inputs.sha256","objects.json")}
    graph = WORK/"graphs"
    raw["report.json"] = (graph/"report.json").read_bytes().decode()
    raw["proofs"] = {k:(graph/k/"guard/proof.json").read_bytes().decode() for k in MODES}
    delta, joint = ((STAGE/k).read_bytes() for k in ("release.patch","all.patch"))
    after = (STAGE/"after.sha256").read_bytes()
    report = inspect(raw,delta,joint,hashes(after.decode()),source=SRC,physical=True)
    i.HERE = WORK/"checks"
    linked = (graph/"external/guard/candidate").read_bytes()
    for name,folder in (("fa512","direct"),("kv512","kv")):
        parser,obj,record = i.leaf(name,WORK/folder/"external.o")
        need(record==report["objects"][name], name+" object")
        ref = WORK/"OFF"/(name+"_external.obj")
        read(ref,record["coff_sha256"])
        parser.caller(linked,*parser.elf(obj.read_bytes()))
        if name=="fa512":
            for probe,binary in CALLERS.items():
                actual = parser.inspect(obj.with_suffix(".obj"),obj,WORK/probe/binary,ref)
                need(actual==json.loads(raw[probe]["objects.json"]), probe+" executable")
    return {"native.json.gz":compress(i.encode(raw)), "release.patch.gz":compress(delta),
            "all.patch.gz":compress(joint), "build.json":i.encode(report), "after.sha256":after}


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
    print("PASS original six-entry objects, linked callers, source exports and compressed records")
