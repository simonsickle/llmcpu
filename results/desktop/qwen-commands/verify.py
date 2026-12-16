"""Replay the original CPU transcript and exercise rejection of changed results."""
from argparse import ArgumentParser
import gzip
import json
from pathlib import Path
import subprocess as sp
import sys
from tempfile import TemporaryDirectory

import check as c
from check import b, q, require

HERE = Path(__file__).resolve().parent
BASE = "546928c0073fa4e9a1a1e464a2504470ba46da16ddaeb1fcc53edf2f3b647113"
NATIVE = c.CMD.parent/"fence"
PATCHES = {
    NATIVE:"82d3e58dd04ce3b603471a0b004f204388cbbbea45f4a3a5201b56cfd92c5268",
    c.CMD:"953fb45c9830315967fd9c18009f9520529426c636af5f20e7dd402e46111706",
    c.BATCH:"b7664c9edcca7ede5233f4ac7c466c812d14d205309d9e4ac4587f38d9a46691",
}


def history(pins):
    """Replay both application orders from the original eight source paths."""
    prior = b.table(c.pinned(b.SOURCE,b.PARENT))
    expected = b.table(pins)
    files = {k:h for k,h in expected.items() if not k.startswith("driver/") and
             k!=b.BINARY and h!=prior.get(k)}
    require(len(files)==8 and c.LOCAL in files,"Unexpected patch targets")
    patches = {d:gzip.decompress(c.pinned(d/"release.patch.gz",h)) for d,h in PATCHES.items()}
    for order in ((NATIVE,c.CMD,c.BATCH),(c.BATCH,NATIVE,c.CMD)):
        with TemporaryDirectory() as work:
            root = Path(work)
            for k in files:
                if k not in prior:
                    continue
                body = sp.check_output(["git","show",BASE+":"+k],cwd=c.D)
                require(b.digest(body)==prior[k],"Different historical input "+k)
                path = root/k
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_bytes(body)
            for folder in order:
                sp.run(["patch","-p1","-F0","--batch","--forward","--no-backup-if-mismatch","-s"],
                       input=patches[folder],cwd=root,check=True)
            actual = {str(p.relative_to(root)):q.runner.sha(p) for p in root.rglob("*") if p.is_file()}
            require(actual==files,"Different output of combined patches")
    print("PASS both orders of the three patches")


def negative(raw,pins):
    cases = [
        (("manifest",),"0"*64),
        (("lists","qwen3-0.6b","cli","stdout"),"[]\n"),
        (("lists","qwen2.5-1.5b","cli","report","chat","finish"),"length"),
        (("lists","qwen3-0.6b","cli","report","evidence"),[]),
        (("lists","qwen2.5-1.5b","diagnostic","events"),[]),
        (("batch","rows",1,"cache_n"),0),
        (("batch","rows",2,"scores",3),"0"*64),
        (("batch","events"),[]),
        (("queue","stdout"),"{}\n"),
        (("queue","stderr"),""),
    ]
    for path,new in cases:
        doc = json.loads(raw)
        parent = doc
        for key in path[:-1]:
            parent = parent[key]
        parent[path[-1]] = new
        try:
            c.audit(b.encode(doc),pins)
        except ValueError:
            continue
        raise ValueError("Accepted change at "+repr(path))
    print("PASS",len(cases),"corrupted results rejected")


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--history",action="store_true")
    cli.add_argument("--compare",type=Path)
    args = cli.parse_args()
    files = ("README.md","check.py","verify.py","launch.sha256","combined.json.gz","combined.log")
    require((HERE/"SHA256SUMS").read_bytes()==b.ledger({k:q.runner.sha(HERE/k) for k in files}),
            "Archive checksums differ")
    pins = (HERE/"launch.sha256").read_bytes()
    raw = gzip.decompress((HERE/"combined.json.gz").read_bytes())
    transcript = (HERE/"combined.log").read_bytes()
    require(pins==c.manifest(b.table(pins)[c.LOCAL],b.table(c.Q_PINS)[b.BINARY]),"Changed launch inputs")
    if args.compare:
        for name,body in (("launch.sha256",pins),("combined.json",raw),("combined.log",transcript)):
            require((args.compare/name).read_bytes()==body,"Changed original "+name)
        require(not (args.compare/"combined.rejected.json").exists(),"Rejected original")
    with TemporaryDirectory() as work:
        path = Path(work)/"combined.json"
        path.write_bytes(raw)
        output = sp.check_output([sys.executable,"-BS",HERE/"check.py","audit",
                                 "--pins",HERE/"launch.sha256","--out",path])
    require(output==transcript,"Console output differs")
    print(output.decode(),end="")
    if args.history:
        history(pins)
    negative(raw,pins)


if __name__=="__main__":
    main()
