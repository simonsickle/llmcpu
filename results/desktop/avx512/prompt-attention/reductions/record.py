"""Verify the physical files on the original Linux machine before storing a trial."""
from argparse import ArgumentParser
import gzip
import json
from pathlib import Path
import verify as v

LOCAL = v.ROOT/"local-runs/slot100"
OLD = Path("/dev/shm/full95/src/build")
SOURCE = Path("/dev/shm/prompt99/src")
TRIAL = {"max":("max100","max","maximum"), "softmax":("softmax101","softmax101","direct")}


def text(path):
    return path.read_bytes().decode()


def capture(name):
    trial,tag,probe = TRIAL[name]
    work = Path("/dev/shm")/trial
    stage = LOCAL/trial
    folder = v.HERE/name
    delta = (stage/"release.patch").read_bytes()
    changed = (stage/"after.sha256").read_bytes()
    data = dict(before={k:text(SOURCE/k) for k in v.ORIGINAL}, patch=v.digest(delta),
                stage=text(LOCAL/f"{tag}-stage.log"),link_log=text(LOCAL/f"link-{tag}.log"),
                servers=text(stage/"server.sha256"),links={},graphs={},console={})
    for mode,build in v.MODES.items():
        data["links"][mode] = text(work/mode/"link.json")
        data["graphs"][mode] = text(work/mode/"guard/proof.json")
        variant = "wide" if mode=="normal" else "restricted"
        data["console"][mode] = text(LOCAL/f"{tag}-{variant}-graphs.log")
        link = json.loads(data["links"][mode])
        for root,side in [(OLD/build,"control"),(work/"src/build"/build,"candidate")]:
            for k,h in link[side].items():
                v.need(v.sha(root/k)==h, "Changed link input or output "+k)
        v.need(v.sha(work/mode/"control")==link["control"][v.SERVER], "Replayed control executable")
    data["direct"] = {k:text(work/probe/k) for k in ("inputs.sha256","receipts.sha256","run.log")}
    for record in (data["direct"]["inputs.sha256"],data["servers"]):
        for file,h in v.hashes(record).items():
            v.need(v.sha(v.ROOT/file)==h, "Recorded input "+file)
    info = v.inspect(folder,data,delta,changed,physical=True)
    v.need(v.digest(v.ledger(v.files(work/"src")))==info["sources_sha256"], "Full source export")
    return {"release.patch.gz":gzip.compress(delta,mtime=0), "after.sha256":changed,
            "native.json.gz":gzip.compress(v.encode(data),mtime=0), "build.json":v.encode(info)}


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("name",choices=TRIAL)
    cli.add_argument("--compare",action="store_true",help="Compare the existing archive to physical files")
    args = cli.parse_args()
    folder = v.HERE/args.name
    items = capture(args.name)
    shared = v.HERE/"SHA256SUMS"
    if not args.compare:
        v.need(all(not (folder/k).exists() for k in (*items,"SHA256SUMS")), "Fresh output required")
        if shared.exists():
            v.need(shared.read_bytes()==v.shared(), "Shared code changed")
        else:
            with shared.open("xb") as out:
                out.write(v.shared())
        for key,body in items.items():
            with (folder/key).open("xb") as out:
                out.write(body)
        with (folder/"SHA256SUMS").open("xb") as out:
            out.write(v.sums(folder))
    for k,body in items.items():
        raw = (folder/k).read_bytes()
        if k.endswith(".gz"):
            raw, body = gzip.decompress(raw),gzip.decompress(body)
        v.need(raw==body, "Changed archived bytes "+k)
    info = v.verify(args.name)
    print("PASS original files and native archive",args.name,info["binary"])


if __name__=="__main__":
    main()
