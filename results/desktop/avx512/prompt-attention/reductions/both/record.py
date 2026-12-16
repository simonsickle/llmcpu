"""Capture the successful joint build or compare the archive to the original Linux files."""
from argparse import ArgumentParser
import gzip
import json
from pathlib import Path
import verify as v

RUN = v.single.ROOT/"local-runs/slot102"
STAGE = RUN/"reduce102"
WORK = Path("/dev/shm/reduce102")
CONTROL = Path("/dev/shm/full95/src/build")


def text(path):
    return path.read_bytes().decode()


def capture():
    delta = (STAGE/"release.patch").read_bytes()
    changed = (STAGE/"after.sha256").read_bytes()
    raw = dict(stage=text(RUN/"stage.log"),link_log=text(RUN/"link.log"),servers=text(STAGE/"servers.sha256"),
               direct={},graphs={},console={},links={})
    for mode,build in v.single.MODES.items():
        folder = WORK/mode
        tag = "wide" if mode=="normal" else "restricted"
        raw["links"][mode] = text(folder/"link.json")
        raw["graphs"][mode] = text(folder/"guard/proof.json")
        raw["console"][mode] = text(RUN/(tag+"-graphs.log"))
        link = json.loads(raw["links"][mode])
        for root,side in ((CONTROL/build,"control"),(WORK/"src/build"/build,"candidate")):
            for k,h in link[side].items():
                v.need(v.sha(root/k)==h,"Changed link input or output "+k)
        v.need(v.sha(folder/"control")==link["control"][v.SERVER],"Original server replay")
    for name in v.NAMES:
        probe = WORK/("probe-"+name)
        raw["direct"][name] = {k:text(probe/k) for k in ("inputs.sha256","receipts.sha256","run.log")}
        for path,h in v.hashes(raw["direct"][name]["inputs.sha256"]).items():
            v.need(v.sha(v.single.ROOT/path)==h,"Changed direct input "+path)
    for path,h in v.hashes(raw["servers"]).items():
        v.need(v.sha(Path(path))==h,"Changed server "+path)
    info = v.inspect(raw,delta,changed,physical=True)
    v.need(v.digest(v.ledger(v.files(WORK/"src")))==info["sources_sha256"],"Source export")
    return {"release.patch.gz":gzip.compress(delta,mtime=0),"after.sha256":changed,
            "native.json.gz":gzip.compress(v.encode(raw),mtime=0),"build.json":v.encode(info)}


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--compare",action="store_true")
    args = cli.parse_args()
    items = capture()
    if not args.compare:
        v.need(all(not (v.HERE/k).exists() for k in (*items,"SHA256SUMS")),"Fresh archive required")
        for k,body in items.items():
            with (v.HERE/k).open("xb") as out:
                out.write(body)
        with (v.HERE/"SHA256SUMS").open("xb") as out:
            out.write(v.sums())
    for k,body in items.items():
        raw = (v.HERE/k).read_bytes()
        if k.endswith(".gz"):
            raw, body = gzip.decompress(raw),gzip.decompress(body)
        v.need(raw==body,"Record mismatch "+k)
    print("PASS original native files and combined archive",v.verify()["binary"])
