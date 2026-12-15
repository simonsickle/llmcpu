"""Prepare a separate replay directory for freshly built static library hashes."""
import argparse
from hashlib import file_digest
from pathlib import Path

import single as s


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def prepare(dest):
    dest = dest.resolve()
    s.require(Path.cwd().resolve()==s.ROOT and s.ROOT in dest.parents,"Use a fresh directory in the checkout")
    s.require(not dest.exists() and not dest.is_symlink(),"Destination exists")
    s.reference()
    s.archives()
    for line in (s.HERE/"sources.sha256").read_text().splitlines():
        digest,name = line.split("  ",1)
        s.require(sha(s.ROOT/name)==digest,"Source drift "+name)
    hashes = []
    for line in (s.HERE/"archives.sha256").read_text().splitlines():
        name = line.split("  ",1)[1]
        hashes.append(sha(s.ROOT/name)+"  "+name+"\n")
    registry = "".join(hashes).encode()
    body = (s.HERE/"single.py").read_bytes()
    s.require(body.count(s.STATIC.encode())==1,"Missing original static receipt")
    dest.mkdir()
    for name in ("replay.cpp","build.sh","sources.sha256","run.py","test_single.py"):
        (dest/name).write_bytes((s.HERE/name).read_bytes())
    (dest/"archives.sha256").write_bytes(registry)
    (dest/"single.py").write_bytes(body.replace(s.STATIC.encode(),s.digest(registry).encode()))
    print("New replay directory",dest,"with static receipt",s.digest(registry))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    prepare(parser.parse_args().output)
