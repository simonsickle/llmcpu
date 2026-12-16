"""Compare the original files on the recording machine and seal the native results."""
from argparse import ArgumentParser
import gzip
import json
from pathlib import Path
import verify as v


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--rows", action="store_true")
    args = cli.parse_args()
    trial = "rows98" if args.rows else "mask98"
    folder = v.HERE/"rows" if args.rows else v.HERE
    local = v.ROOT/"local-runs/slot98"
    work = Path("/dev/shm")/trial
    stage = local/trial
    log = (local/(trial[:-2]+"-stage.log")).read_text()
    doc = dict(stage=log, links={}, graphs={})
    for mode, flavour in v.FOLDERS.items():
        a = Path("/dev/shm/full95/src/build")/flavour
        b = work/"src/build"/flavour
        link = json.loads((work/mode/"link.json").read_bytes())
        graph = work/("guard-wide" if mode=="normal" else "guard-restricted")/"proof.json"
        for prefix, kind in [(a,"control"),(b,"candidate")]:
            for name,h in link[kind].items():
                v.need(v.sha(prefix/name) == h, "Changed "+name)
        v.need(v.sha(work/mode/"control") == v.sha(a/v.SERVER), "Changed parent server")
        doc["links"][mode] = link
        doc["graphs"][mode] = json.loads(graph.read_bytes())
        v.guard.audit(doc["graphs"][mode], True)
    direct = doc["direct"] = {k:(work/"direct"/k).read_text() for k in ("inputs.sha256","receipts.sha256","run.log")}
    for k,h in v.hashes(direct["inputs.sha256"]).items():
        v.need(v.sha(Path(k)) == h, k)
    def emit(k, data):
        with (folder/k).open("xb") as f:
            f.write(data)
    emit("after.sha256", (stage/"after.sha256").read_bytes())
    emit("release.patch.gz", gzip.compress((stage/"release.patch").read_bytes(), mtime=0))
    info = v.inspect(folder, trial, doc)
    v.need(v.digest(v.ledger(v.files(work/"src"))) == info["sources_sha256"], "Source export")
    v.need((stage/"server.sha256").read_text().split()[0] == info["binary"], "Server identity")
    emit("native.json.gz", gzip.compress(v.encode(doc), mtime=0))
    emit("build.json", v.encode(info))
    emit("SHA256SUMS", v.sums(folder))
    v.verify(args.rows)
    print("PASS original files and captured comparisons")


if __name__ == "__main__":
    main()
