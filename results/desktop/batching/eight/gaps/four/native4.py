"""Verify the exact four-slot patch, native receipts, scope controls and Git ancestry."""
import argparse
import gzip
from io import BytesIO
import json
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
GAPS = next(p for p in HERE.parents if (p/"gapsafe62/build.json").is_file() or
            (p/"results/desktop/batching/eight/gaps/gapsafe62/build.json").is_file())
if not (GAPS/"gapsafe62/build.json").is_file():
    GAPS = GAPS/"results/desktop/batching/eight/gaps"
sys.path.insert(0, str(GAPS))
import native
from native import digest, need, read, exported
from trees import apply, oid

PIN = "7d90db774c31f30e55f1ea666db73fe08153dfe9013e44f22eb171b8cdda5774"


def receipts(meta, logs):
    need({k:digest(v.encode()) for k,v in logs.items()} == meta["logs"], "Log hash")
    need(logs["base"] == meta["base"]+"\n" and logs["tree"] == meta["tree"]+"\n", "Git ancestry")
    need(logs["binaries.sha256"] == meta["binary"]+"  build/fourgap64/llama-server\n" and
         logs["binaries.log"] == "build/fourgap64/llama-server: OK\n", "Server binary")
    need("build 13171, commit "+native.UPSTREAM[:9] in logs["version.log"] and
         "GNU 14.2.0 for Linux x86_64" in logs["version.log"], "Upstream or compiler")
    need(logs["hash.log"] == "Verified 335 private export files for fourgap64\n" and
         set(meta["after"]) <= set(logs["sync.log"].splitlines()), "Incomplete export")
    need(all(line in logs["compile.log"] for line in ("CMAKE_BUILD_TYPE=Release", "Including CPU backend",
         "ggml commit:  "+native.UPSTREAM[:7], "Linking CXX executable bin/llama-server")), "Compile")
    need(logs["suite.log"].endswith(logs["python.log"]) and
         re.search(r"Ran 353 tests in [0-9.]+s\n\nOK \(skipped=4\)\n\Z", logs["python.log"]), "Python suite")
    need(not logs["window-build.log"] and all(logs[k+".log"] == "window checks passed\n"
         for k in ("window", "gapped-window", "gapped-bad")), "Native controls")
    need(logs["guard.log"] == "pool8\nllmcpu independent eight rows\n" and
         logs["gapped-marker.log"] == "LLMCPU_SLOT_GAPS\nllmcpu gaps rows %d\n", "Marker strings")
    lines = iter(logs["driver.log"].splitlines())
    for step in native.STEPS:
        need(re.fullmatch(r"\d\d:\d\d:\d\d fourgap64 "+step, next(lines,"")), "Step "+step)
        if step != "complete":
            for line in logs[step+".log"].splitlines()[-2:]:
                need(next(lines,None) == line[:153], "Transcript mismatch "+step)
    need(next(lines, None) is None, "Extra transcript lines")


def history(repo, stages):
    """Each stage takes the preceding postimages as its input. No index is written."""
    def git(*args, data=None):
        return subprocess.check_output(["git", "-C", str(repo), *args], input=data)

    # Replacing a leaf changes only the directories on its path to the root.
    folders = {}
    for path in ("src/desktop", "src", "scripts", "tests", ""):
        entries = {}
        rev = native.BASE+":"+path if path else native.BASE
        for item in git("ls-tree","-z",rev).split(b"\0")[:-1]:
            attrs,name = item.split(b"\t",1)
            mode,_,value = attrs.split()
            entries[name] = mode.lstrip(b"0"), bytes.fromhex(value.decode())
        folders[path] = entries
    blobs = {}
    for key in sorted(set().union(*(m["before"] for m,_ in stages))):
        path,_,leaf = key.rpartition("/")
        if leaf.encode() in folders[path]:
            mode,blob = folders[path][leaf.encode()]
            need(mode == b"100644", "Unexpected mode "+key)
            blobs[key] = blob
    stream = BytesIO(git("cat-file", "--batch", data=b"".join(b.hex().encode()+b"\n" for b in blobs.values())))
    files = {}
    for key,blob in blobs.items():
        obj,kind,size = stream.readline().split()
        files[key] = stream.read(int(size))
        need(kind == b"blob" and oid(kind,files[key]) == blob and obj == blob.hex().encode() and
             stream.read(1) == b"\n", "Source object "+key)
    parent = native.BASE
    for meta,patch in stages:
        need(meta["base"] == parent, "Broken stage order")
        files = apply(meta,patch,files)
        edits = {key:(b"100644",oid(b"blob",data)) for key,data in files.items()}
        for path,original in folders.items():
            entries = original.copy()
            for key,value in edits.items():
                folder,_,leaf = key.rpartition("/")
                if folder == path:
                    entries[leaf.encode()] = value
            order = sorted(entries,key=lambda k:k+b"/" if entries[k][0] == b"40000" else k)
            data = b"".join(entries[n][0]+b" "+n+b"\0"+entries[n][1] for n in order)
            edits[path] = b"40000",oid(b"tree",data)
        parent = edits[""][1].hex()
        need(parent == meta["tree"], "Unexpected reconstructed tree "+parent)


def check(repo=None, source=None):
    _, builds = native.check()
    prior = builds["gapsafe62"]
    meta = json.loads(read(HERE/"build.json",PIN))
    need(meta["tag"] == "fourgap64" and meta["base"] == prior["tree"] and
         meta["parent_build_sha256"] == native.BUILDS["gapsafe62"] and
         meta["upstream"] == prior["upstream"], "Wrong previous build")
    need(exported(prior) == (exported(meta) | meta["before"]), "Different parent files")
    need(digest(gzip.decompress((HERE/"session.sh.gz").read_bytes())) == meta["driver_sha256"], "Driver")
    patch = native.patch_bytes(HERE/"release.patch.gz", meta["patch_gzip_sha256"], meta["release"], meta)
    logs = json.loads(gzip.decompress(read(HERE/"logs.json.gz",meta["logs_gzip_sha256"])))
    receipts(meta,logs)
    scope = {k:read(HERE/k,v) for k,v in meta["scope"].items()}
    need(scope["scope4.txt"].decode().splitlines() ==
         ["Passed fourgap64 scope and pitch checks with LLMCPU_SLOT_GAPS "+v for v in ("unset","01","1")],
         "Missing scope controls")
    if source is not None:
        native.check_export(source, exported(meta))
    if repo is not None:
        release = json.loads(read(native.PARENT/"build.json",native.BASE_BUILD))
        initial = native.patch_bytes(native.PARENT/"candidate.patch.gz",release["patch"]["gzip_sha256"],
                                     release["patch"]["sha256"],release)
        v3 = native.patch_bytes(GAPS/"gapsafe62/release.patch.gz",prior["patch_gzip_sha256"],prior["release"],prior)
        history(repo, ((release,initial), (prior,v3), (meta,patch)))
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, help="Reconstruct the three Git trees from this checkout")
    parser.add_argument("--source", type=Path, help="Check files after all three patches")
    args = parser.parse_args()
    result = check(args.history,args.source)
    print("Verified",result["tag"],result["tree"],result["binary"])
