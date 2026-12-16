"""Capture the checked prompt sources and native transcripts from the original run."""
from argparse import ArgumentParser
import gzip
from pathlib import Path
import verify as v


def record(parent, work, run):
    direct = work/"direct"
    delta = (run/"win99/release.patch").read_bytes()
    data = {
        "before":{k:(parent/k).read_bytes().decode() for k in [v.prev.old.CMAKE,v.prev.old.KERNEL]},
        "direct":{k:(direct/k).read_bytes().decode() for k in
                  ("inputs.sha256","objects.json","run.log","receipts.sha256")},
        "coff":{k:v.sha(work/"OFF"/(k+"_external.obj")) for k in ("fa512","kv512")},
        "callers":{k:v.sha(work/k/"desktop-ops-consumer.obj") for k in ("ON","OFF")},
        "logs":{k:(run/(k+".log")).read_bytes().decode() for k in
                ("stage","cross","consumer","direct","object-check")},
    }
    for log, root in [("inputs.sha256",v.ROOT),("receipts.sha256",direct)]:
        for path,h in v.hashes(data["direct"][log]).items():
            v.need(v.sha(root/path) == h, "Original probe file "+path)
    info = v.inspect(data,delta)
    v.need(v.files(work/"src") == info["sources"], "Complete input manifest")
    outputs = {
        "native.json.gz":gzip.compress(v.encode(data),mtime=0),
        "release.patch.gz":gzip.compress(delta,mtime=0),
        "build.json":v.encode(info),
    }
    v.need(all(not (v.HERE/k).exists() for k in [*outputs,"SHA256SUMS"]), "Use fresh archive")
    for k,body in outputs.items():
        (v.HERE/k).write_bytes(body)
    (v.HERE/"SHA256SUMS").write_bytes(v.sums())
    v.need(v.verify() == info,"Archive readback")
    print("PASS prompt source, caller flags and direct Windows object archive")


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("parent",type=Path,help="row-bound source export")
    cli.add_argument("work",type=Path,help="Windows build and probe root")
    cli.add_argument("run",type=Path,help="original stage, build and probe logs")
    args = cli.parse_args()
    record(args.parent,args.work,args.run)
