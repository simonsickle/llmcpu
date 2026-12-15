"""Pin local build outputs in a new disposable copy and compare a fresh replay."""
import argparse
from pathlib import Path
import subprocess
import sys

import archive as a
from archive import r,eq,need


def substitute(raw,old,new):
    need(raw.count(old.encode())==1,"Expected a single measured pin")
    return raw.replace(old.encode(),new.encode())


def payload():
    source,_=a.check_inputs()
    need(r.digest(Path("results/desktop/document-alignment/staff.csv"))==source["staff"],"Wrong staff source")
    for name,h in r.hashes(r.HERE/"source.sha256").items():
        need(r.digest(Path(name))==h,"Checkout source differs "+name)
    names=r.hashes(r.HERE/"static.sha256")
    current="".join(f"{r.digest(Path(f))}  {f}\n" for f in names).encode()
    reference=r.digest(Path("build/upstream/bin/check-desktop-logits"))
    files={k:(a.HERE/k).read_bytes() for k in source["files"] if k.startswith(("probe/","native/"))}
    files["probe/static.sha256"]=current
    raw=substitute(files["probe/run.py"],r.PINS["static.sha256"],r.sha(current))
    files["probe/run.py"]=substitute(raw,r.UPSTREAM,reference)
    return files


def prepare(dest):
    files=payload()
    dest.mkdir()
    for key,raw in files.items():
        path=dest/key
        path.parent.mkdir(exist_ok=True)
        with path.open("xb") as f:
            f.write(raw)
    print("Prepared",dest,"with the local library and upstream checker identities")


def compare(source,output):
    for name,expected in payload().items():
        need((source/name).read_bytes()==expected,"Changed fresh driver "+name)
    actual,stats=a.update([])
    for label in stats:
        phase,alias=a.LABELS[label]
        via_direct=phase.startswith("kvdirect")
        timed=phase.endswith("time")
        script="direct/control.py" if via_direct else "run.py"
        path=output/(label+".json")
        primary=output/(a.PHASES[0]+"-"+alias+".json")
        args=[sys.executable,"-BS",source/"probe"/script,"audit",path]
        if via_direct:
            args.extend(("--primary",primary))
        if timed:
            args.extend(("--proof",output/(a.PHASES[int(via_direct)]+"-"+alias+".json")))
        subprocess.run(args,check=True)
        observed=r.read(path.read_bytes())
        archived=r.read(actual[label][0])
        eq(observed["settings"],archived["settings"],"Wrong replay configuration")
        need(path.with_suffix(".log").read_bytes()==a.transcript(observed,via_direct),"Changed replay console")
        if phase==a.PHASES[0]:
            for key in ("header","rows"):
                eq(observed["phases"]["plain"][key],archived["phases"]["plain"][key],
                   "Rebuilt default changed input, scores or winners")
            eq([row["stream_sha256"] for row in observed["upstream"]],
               [row["stream_sha256"] for row in archived["upstream"]],"Changed b13171 score stream")
    print("PASS rebuilt default vectors, independent score streams and matched grouped paths")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination",type=Path,help="Create or check this disposable driver copy")
    parser.add_argument("--compare",type=Path,help="Verify the replay in this output directory")
    args=parser.parse_args()
    if args.compare:
        compare(args.destination,args.compare)
    else:
        prepare(args.destination)


if __name__=="__main__":
    main()
