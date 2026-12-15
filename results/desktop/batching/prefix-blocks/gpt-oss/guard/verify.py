"""Validate original metadata proof and independently count the queue's expected work."""
from argparse import ArgumentParser
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
SEAL = "2eb508ef0e9031f0e95bc84c941edeb79625a83bf1dc2e3261972ed549c321b5"
PATCH = HERE.parent / "integrated/build-inputs/release.patch.gz"
CONTROL = "CONTROL synthetic stale cursor breaks modulo placement outside the queue contract"


def need(cond, what):
    if not cond:
        raise ValueError(what)


def digest(raw):
    return sha256(raw).hexdigest()


def manifest():
    raw = (HERE / "manifest.json").read_bytes()
    need(digest(raw) == SEAL, "Changed guard manifest")
    return json.loads(raw)


def archive(m, patch=PATCH, source=None):
    body = gzip.decompress(patch.read_bytes())
    need(digest(body) == m["patch_sha256"], "Unexpected candidate patch")
    changed = re.findall(r"^diff --git a/(\S+) b/(\S+)$", body.decode(), re.M)
    need(changed == [(k, k) for k in sorted(m["after"])], "Unexpected candidate files")
    for filename, h in m["inputs"].items():
        need(digest((HERE/filename).read_bytes()) == h, "Changed " + filename)
    report = json.loads((HERE/"raw/source.json").read_bytes())
    need(len(report["sections"]) == 17, "Extraction section count")
    for item, h in report["inputs"].items():
        if item.startswith("test/"):
            need(m["inputs"][item[5:]] == h, "Harness source " + item)
        elif item in m["after"]:
            need(m["after"][item] == h, "Captured candidate " + item)
    if source is not None:
        for item, h in {**m["after"], **report["inputs"]}.items():
            if not item.startswith(("test/", "llama.cpp/")):
                need(digest((source/item).read_bytes()) == h, "Source mismatch " + item)
    return report


def history():
    # Independent list of (prompt, sampled, optional intervention). A fresh
    # request still becomes the candidate for the following request.
    yield 256,1,"fresh"
    for n,k in ((257,1),(257,1),(512,1),(513,1),(513,1),(510,2),(510,3),(510,4),(257,1),
                (1022,2),(1022,3),(1022,4),(769,1),(769,1),(513,1),(512,1),(257,1),
                (257,2),(257,256)):
        yield n,k,None
    yield 513,1,"copy"
    yield 513,1,None
    for cut in range(256,1793,256):
        for change in ("fresh",None,cut,cut-1,None):
            yield cut+1,1,change
        if cut < 1792:
            yield cut+255,2,None
            yield cut+255,3,None
            yield cut+1,1,None
        else:
            yield 2045,1,None
            yield 1793,1,None
    yield 2045,1,"fresh"
    yield 257,1,None
    yield 2045,1,None
    yield 2045,1,None
    yield 769,1,"fresh"
    yield 769,1,"swapped"
    yield 769,1,None
    yield 769,1,"clear"


def expected():
    legal = sum(0 < t-c <= 256 for c in range(256,1793,256) for t in range(1,2049))
    counts = dict(cuts=7*2048, legal=legal, malformed=2*6+1, sparse=6, geometry=33, credit=18,
                  requests=0, hits=0, misses=0, clears=0, batches=0, writes=0, columns=0)
    prev, committed = [], []
    for n,k,change in history():
        need(n+k+2 <= 2048, "Queue overflow")
        ids = list(range(n))
        if change == "copy":
            ids[:len(committed)] = committed
        if type(change) is int:
            ids[change] += 9000
        # Compare complete non-final blocks of actual prompt IDs only.
        cut = 0
        while cut+256 < min(n,len(prev)) and prev[cut:cut+256] == ids[cut:cut+256]:
            cut += 256
        if change in ("fresh","swapped","clear") or len(committed)-cut > 256:
            cut = 0
        counts["requests"] += 1
        counts["hits" if cut else "misses"] += 1
        counts["clears"] += int(cut == 0)
        for start in range(cut,n,256):
            end = min(n,start+256)
            counts["batches"] += 1
            counts["writes"] += 2*(end-start)
            counts["columns"] += end + (end - max(0,start-127))
        for pos in range(n,n+k-1):
            counts["batches"] += 1
            counts["writes"] += 2
            counts["columns"] += pos+1 + min(128,pos+1)
        prev, committed = ids, ids + list(range(8000,8000+k-1))
    return counts


def transcript(m, run, metadata):
    totals = expected()
    wanted = (CONTROL + "\nPASS " + " ".join(f"{k}={v}" for k,v in totals.items()) + "\n").encode()
    need(run == wanted, "Unexpected C++ controls or transition counts")
    folder = "local-runs/oss-rewind58/source-v1/"
    receipt = (folder+"state.cpp: OK\n"+m["executable"]+"  "+folder+"state\n").encode()
    need(metadata == receipt + run, "Changed original build or run receipt")
    return totals


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--patch", type=Path, default=PATCH)
    p.add_argument("--source", type=Path, help="Pinned patched source tree")
    p.add_argument("--fresh", type=Path, help="Directory with newly generated source, receipt and run.log")
    args = p.parse_args()
    m = manifest()
    report = archive(m, args.patch, args.source)
    run = (HERE/"raw/run.txt").read_bytes()
    totals = transcript(m, run, (HERE/"raw/metadata.txt").read_bytes())
    if args.fresh:
        need(json.loads((args.fresh/"source.json").read_bytes()) == report, "Generated source receipt")
        need(digest((args.fresh/"state.cpp").read_bytes()) == report["cpp_sha256"], "Generated source bytes")
        need((args.fresh/"run.log").read_bytes() == run, "New native transcript")
        print("Validated fresh generated source and native transcript")
    print(json.dumps(totals, sort_keys=True))


if __name__ == "__main__":
    main()
