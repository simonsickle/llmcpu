"""Seal the original local build inputs and graph receipts once."""
from argparse import ArgumentParser
from pathlib import Path
import gzip
import json
import verify as v


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--pack", action="store_true")
    packed = parser.parse_args().pack
    tag = "pack97" if packed else "fa97"
    work = Path("/dev/shm")/tag
    base = Path("/dev/shm/full95/src")
    local = v.ROOT/"local-runs/slot97"
    stage = local/tag
    folder = v.HERE/"pack" if packed else v.HERE
    log = local/"pack-stage.log" if packed else v.ROOT/"local-runs/slot96/fa-stage.log"
    raw = dict(cmake=(base/v.CMAKE).read_text(), stage=log.read_text(), links={}, graphs={})
    v.need((stage/"tested").is_file(), "Missing tests")
    for mode, build in v.rebuild.BUILDS.items():
        link = json.loads((work/mode/"link.json").read_bytes())
        graph = json.loads((work/("guard-"+("wide" if mode=="normal" else "restricted"))/"proof.json").read_bytes())
        v.guard.audit(graph, True)
        for src, arm in [(base,"control"),(work/"src","candidate")]:
            for k,h in link[arm].items():
                v.need(v.digest((src/"build"/build/k).read_bytes()) == h, k)
        v.need(v.digest((work/mode/"control").read_bytes()) == link["control"][v.SERVER], "Control bytes")
        raw["graphs"][mode], raw["links"][mode] = graph, link
    if packed:
        raw["direct"] = {k:(work/"direct"/k).read_text() for k in ("run.log","inputs.sha256","receipts.sha256")}
        for path, h in v.hashes(raw["direct"]["inputs.sha256"]).items():
            v.need(v.digest(Path(path).read_bytes()) == h, path)
    def emit(name, body):
        with (folder/name).open("xb") as stream:
            stream.write(body)
    delta = (stage/"release.patch").read_bytes()
    v.need(v.digest(delta) == v.PATCHES[packed], "Wrong patch")
    emit("after.sha256", (stage/"after.sha256").read_bytes())
    emit("release.patch.gz", gzip.compress(delta,mtime=0))
    info = v.inspect(folder, raw, packed)
    v.need(info["sources_sha256"] == v.digest(v.ledger(v.files(work/"src"))), "Different source snapshot")
    v.need(info["binary"] == (stage/"server.sha256").read_text().split()[0], "Server digest")
    emit("native.json.gz", gzip.compress(v.encode(raw),mtime=0))
    emit("build.json", v.encode(info))
    emit("SHA256SUMS", v.sums(folder,packed))
    v.verify(packed)
    print("PASS original source, compiler inputs, controls, links and graphs")


if __name__ == "__main__":
    main()
