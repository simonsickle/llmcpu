"""Keep a read-only view open while running the unchanged resident benchmark."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import mmap
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve()
ROOT = next(p for p in HERE.parents if (p/"results/desktop/mxfp4-panel/triple/prompt/resident/resident.py").is_file())
sys.path.insert(0, str(ROOT/"results/desktop/mxfp4-panel/triple/prompt/resident"))
import resident as r


def checked(path):
    trial = path
    report = r.validate(trial.read_bytes())
    sidecar = path.with_suffix(".mapping.json")
    record = json.loads(sidecar.read_bytes())
    r.need(r.encode(record)==sidecar.read_bytes() and record["report"]==r.digest(trial.read_bytes())
           and record["driver"]==r.digest(HERE.read_bytes()),"Observation identity")
    first,last = report["observations"][0]["before"],report["observations"][-1]["after"]
    r.need(record["sha256"]==r.p.GGUF and record["bytes"]==r.p.SIZE and
           record["start"]<first["ns"]<last["ns"]<record["end"],"Mapping or sample coverage")
    for key in ("before","after"):
        r.need(0<=record[key]<=r.PAGES,"Outer page count")
    return report


def run(root,trial):
    p = root/"models"/r.p.MODEL/r.p.FILE
    sidecar = trial.with_suffix(".mapping.json")
    r.need(trial.suffix==".json" and not os.path.lexists(sidecar),"New observation path")
    with p.open("rb") as f, mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as view:
        r.need(len(view)==r.p.SIZE and os.fstat(f.fileno()).st_uid==os.geteuid(),"Wrong model")
        # SHA-256 walks every mapped page before either server starts.
        digest = sha256(view).hexdigest()
        r.need(digest==r.p.GGUF,"Unexpected GGUF")
        memo = dict(sha256=digest,bytes=len(view),driver=r.digest(HERE.read_bytes()),
                    before=r.resident(f),start=r.perf_counter_ns())
        r.collect(root,trial)
        memo.update(end=r.perf_counter_ns(),after=r.resident(f),report=r.digest(trial.read_bytes()))
        r.need(not view.closed and os.path.samestat(p.stat(),os.fstat(f.fileno())),"Model changed")
        with sidecar.open("xb") as w:w.write(r.encode(memo))
    checked(trial)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=["time","audit"])
    cli.add_argument("--source",type=Path)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    if args.action=="time":
        run(args.source.resolve(strict=True),args.out)
    else:
        sys.stdout.buffer.write(r.console(checked(args.out)))
