"""Audit a Linux replay of each paired KV implementation and archive original captures."""
from argparse import ArgumentParser
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
BASE = next(p/"results/desktop/avx512/windows-paired" for p in HERE.parents
            if (p/"results/desktop/avx512/windows-paired/build.json").is_file())
RAW = HERE/"raw"
TABLE = HERE/"summary.md"
SEAL = HERE/"SHA256SUMS"
HOSTS = {"external":"Linux with Windows x64 functions", "normal":"Linux with GCC functions"}


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def names(host):
    return [f"windows94-{host}-check.{ext}" for ext in ("json","log")]


def digest(data):
    return sha256(data).hexdigest()


def audit(host, server, blobs):
    report, console = names(host)
    data = gzip.decompress(blobs[report])
    with TemporaryDirectory() as work:
        path = Path(work)/report
        path.write_bytes(data)
        output = subprocess.check_output([sys.executable,"-BuS",BASE/"linked.py","audit",
                                          "--server-sha",server,"--out",path])
    need(output == gzip.decompress(blobs[console]), "Different transcript for "+host)
    doc = json.loads(data)
    s = doc["summary"]
    exits = " / ".join(str(doc["launches"][k]["exit_status"]) for k in ("paired","long"))
    return (f"| [{HOSTS[host]}](raw/{report}.gz) | [{server[:12]}](../build.json) | "
            f"{s['requests_per_arm']} | {s['vectors_per_arm']} | {s['compared_fp32']:,} | "
            f"{exits} | [Log](raw/{console}.gz) | `{digest(data)}` |")


def generated(blobs, rows):
    lines = ["# Qwen3 0.6B long-context checks on Linux","",
             "[Method](README.md) · [Original Linux scores](../../../kv-wide/long/serve/summary.md)","",
             "Each row matched the original tokens, text, cache work, process status and FP32 score digests. "
             "Counts are per arm. Exit codes list paired first and extended second.","",
             "| Linux caller | Server SHA-256 prefix | Requests | Vectors | FP32 values | Exits | Transcript | JSON SHA-256 |",
             "| --- | --- | ---: | ---: | ---: | --- | --- | --- |"]
    for host in HOSTS:
        if names(host)[0] in blobs:
            lines.append(rows[host])
    table = ("\n".join(lines)+"\n").encode()
    files = {k:(HERE/k).read_bytes() for k in ("README.md","collect.py")}
    files[TABLE.name] = table
    files.update({"raw/"+name+".gz":data for name,data in blobs.items()})
    seal = "".join(f"{digest(data)}  {k}\n" for k,data in sorted(files.items())).encode()
    return table,seal


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--add",type=Path,nargs="+",default=[],help="Original JSON files with adjacent logs")
    parser.add_argument("--compare",type=Path,help="Require exact bytes in this source directory too")
    parser.add_argument("--complete",action="store_true",help="Require both Linux executables")
    args = parser.parse_args()
    need(digest((BASE/"SHA256SUMS").read_bytes())==
         "aaba6c91899dbf837a0a1ce312e897d50cb72ad48bc5fe4094d5a6c6c08c12be","Native receipt changed")
    subprocess.run([sys.executable,"-BS",BASE/"check.py"],check=True)
    servers = json.loads((BASE/"build.json").read_bytes())["servers"]
    known = {names(h)[0]:h for h in HOSTS}
    old = {}
    if RAW.exists():
        allowed = {name+".gz" for h in HOSTS for name in names(h)}
        for path in RAW.iterdir():
            need(path.name in allowed and path.is_file(), "Unexpected file "+path.name)
            old[path.stem] = path.read_bytes()
        need(old and all((a in old)==(b in old) for a,b in map(names,HOSTS)), "Incomplete archive")
    else:
        need(args.add and not TABLE.exists() and not SEAL.exists(), "Missing archive")
    blobs = old.copy()
    for path in args.add:
        need(path.name in known and not path.with_suffix(".rejected.json").exists(),"Unexpected or rejected capture")
        for name in names(known[path.name]):
            raw = (path.parent/name).read_bytes()
            if name in blobs:
                need(gzip.decompress(blobs[name])==raw,"Refusing to overwrite "+name)
            else:
                blobs[name] = gzip.compress(raw,mtime=0)
    need(not args.complete or len(blobs)==4,"Both hosts required")
    rows = {h:audit(h,servers[h],blobs) for h in HOSTS if names(h)[0] in blobs}
    if old:
        need(generated(old,rows)==(TABLE.read_bytes(),SEAL.read_bytes()),"Existing archive changed")
    if args.compare:
        for name,blob in blobs.items():
            need(gzip.decompress(blob)==(args.compare/name).read_bytes(),"Different source "+name)
    table,seal = generated(blobs,rows)
    if blobs.keys()!=old.keys():
        RAW.mkdir(exist_ok=True)
        for name in sorted(blobs.keys()-old.keys()):
            with (RAW/(name+".gz")).open("xb") as f:
                f.write(blobs[name])
        TABLE.write_bytes(table)
        SEAL.write_bytes(seal)
    need((TABLE.read_bytes(),SEAL.read_bytes())==(table,seal) and
         {p.name:p.read_bytes() for p in RAW.iterdir()}=={k+".gz":v for k,v in blobs.items()},"Readback")
    print("PASS original Qwen3 scores, answers and exact transcripts for",", ".join(rows))


if __name__=="__main__":
    main()
