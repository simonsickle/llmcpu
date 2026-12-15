"""Check three independent experimental server builds against the eight-slot release."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent/"release"
BASE = "16acdd0e92cbfbad84db082af128b3660edfa7e621400ada35d5638a1afe9517"
TREE = "21e7e48690c9399d4f9f18d668fa273fda9c19f2bd9741b71745b1083d94d502"
UPSTREAM = "88405c1afe4557e6e90e078650d94d61a3a568aa"
BASE_BUILD = "b3761c10d12388f3c2dc286ac6bdb9c476e740c13420b65dc556317add709092"
BUILDS = {
    "gaprows62": "ff3f249202a6518dad7cdb1cb84b898e20c0cba39017aa452270d29b625b2a40",
    "strides62": "200ded3a883db0fc9b1ab43016d81a0a507bdfe982c7a4ec931d908a3cfd1d53",
    "gapsafe62": "867a0f08a78d79e242e0411c44a2cf0df92e5a304c69468a1da57a9a949da822",
}
STEPS = ("python", "hash", "park", "sync", "compile", "version", "guard", "window-build",
         "window", "gapped-window", "gapped-bad", "gapped-marker", "binaries", "complete")


def need(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def read(path, pin):
    data = path.read_bytes()
    need(digest(data) == pin, "Changed "+str(path))
    return data


def patch_bytes(path, compressed, release, meta):
    data = gzip.decompress(read(path, compressed))
    need(digest(data) == release, "Changed release "+path.name)
    paths = re.findall(rb"(?m)^diff --git a/(\S+) b/\1$", data)
    need([p.decode() for p in paths] == sorted(meta["before"]) == sorted(meta["after"]) and
         len(paths) == data.count(b"diff --git "), "Unexpected patch path")
    return data


def check_logs(meta, logs):
    tag = meta["tag"]
    stride = tag == "strides62"
    exe = "build/"+tag+"/llama-server"
    need({k:digest(v.encode()) for k,v in logs.items()} == meta["logs"], "Receipt digest")
    need(logs["base"] == TREE+"\n" and logs["tree"] == meta["tree"]+"\n", "Candidate tree")
    need(logs["binaries.sha256"] == meta["binary"]+"  "+exe+"\n" and
         logs["binaries.log"] == exe+": OK\n", "Server identity")
    need("build 13171, commit "+UPSTREAM[:9] in logs["version.log"] and
         "GNU 14.2.0 for Linux x86_64" in logs["version.log"], "Upstream version")
    need(all(k in logs["compile.log"] for k in ("CMAKE_BUILD_TYPE=Release", "Including CPU backend",
              "ggml commit:  "+UPSTREAM[:7], "Linking CXX executable bin/llama-server")), "Compiler output")
    need(logs["suite.log"].endswith(logs["python.log"]) and
         re.search(r"Ran 353 tests in [0-9.]+s\n\nOK \(skipped=4\)\n\Z", logs["python.log"]),
         "Python tests")
    count = 332 if stride else 335
    need(logs["hash.log"] == f"Verified {count} private export files for {tag}\n", "Private source")
    need(not logs["window-build.log"] and all(logs[k+".log"] == "window checks passed\n"
         for k in ("window", "gapped-window", "gapped-bad")), "Window checks")
    marker = "stride %d%s" if stride else "rows %d"
    need(logs["guard.log"] == "pool8\nllmcpu independent eight rows\n" and
         logs["gapped-marker.log"] == "LLMCPU_SLOT_GAPS\nllmcpu gaps "+marker+"\n", "Server strings")
    # The original shell launcher printed the last two lines of each step.
    lines = iter(logs["driver.log"].splitlines())
    for step in STEPS:
        need(re.fullmatch(r"\d\d:\d\d:\d\d "+tag+" "+step, next(lines, "")), "Missing step "+step)
        if step != "complete":
            for tail in logs[step+".log"].splitlines()[-2:]:
                need(next(lines, None) == tail[:153], "Transcript mismatch for "+step)
    need(next(lines, None) is None, "Trailing driver output")


def exported(meta):
    files = meta["sources"] | meta["extra"] | meta["after"]
    for group in ("sources", "extra", "after"):
        need(all(files[k] == v for k,v in meta[group].items()), "Conflicting postimage")
    return files


def check_export(source, files):
    for key,pin in files.items():
        path = source/key
        if pin is None:
            need(not path.exists(), "Unexpected "+key)
        else:
            read(path, pin)


def check(baseline=PARENT, history=None):
    parent = json.loads(read(baseline/"build.json", BASE_BUILD))
    need((parent["base"], parent["tree"], parent["upstream"]) == (BASE, TREE, UPSTREAM), "Eight-slot base")
    receipt = parent["patch"]
    first = patch_bytes(baseline/"candidate.patch.gz", receipt["gzip_sha256"], receipt["sha256"], parent)
    driver = gzip.decompress((HERE/"session.sh.gz").read_bytes())
    state = {}
    jobs = {}
    prev_tag = "eight60"
    previous = {}
    for tag,pin in BUILDS.items():
        directory = HERE/tag
        meta = json.loads(read(directory/"build.json", pin))
        need((meta["tag"], meta["base"], meta["upstream"]) == (tag, TREE, UPSTREAM), "Build ancestry")
        need(digest(driver) == meta["driver_sha256"] and
             meta["invocation"][2:5] == [tag,prev_tag,TREE], "Original launcher")
        patch = patch_bytes(directory/"release.patch.gz", meta["patch_gzip_sha256"], meta["release"], meta)
        logs = json.loads(gzip.decompress(read(directory/"logs.json.gz", meta["logs_gzip_sha256"])))
        check_logs(meta, logs)
        current = exported(meta)
        before = current | meta["before"]
        for k,v in before.items():
            need(state.setdefault(k,v) == v and parent["source"].get(k,v) == v, "Different parent "+k)
        # Each build used a private incremental stage, with superseded headers parked.
        if not previous:
            previous = before
        need(previous.keys() == current.keys(), "Inconsistent export coverage")
        changed = {k for k in current if previous[k] != current[k]}
        synced = {k for k in changed if current[k] is not None}
        need(set(logs["sync.log"].splitlines()) == synced and
             set(logs["park.log"].splitlines()) == {"Parked verified prior export "+k for k in changed-synced},
             "Unexpected incremental inputs")
        previous, prev_tag = current, tag
        jobs[tag] = meta,patch
    safe = jobs["gapsafe62"][0]
    controls = {k:read(HERE/k, pin) for k,pin in safe["scope"].items()}
    need(controls["scope.txt"].decode().splitlines() ==
         ["Passed v3 scope checks with LLMCPU_SLOT_GAPS "+v for v in ("unset","01","1")], "Missing v3 controls")
    if history is not None:
        from trees import reproduce
        reproduce(history, parent, first, jobs)
    return state, {tag:meta for tag,(meta,_) in jobs.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=PARENT, help="Path to the eight-slot release archive")
    parser.add_argument("--history", type=Path, help="Reconstruct all four Git trees from this checkout")
    parser.add_argument("--parent", type=Path, help="Inspect the source after applying the eight-slot patch")
    parser.add_argument("--tag", choices=BUILDS)
    parser.add_argument("--source", type=Path, help="Inspect one patched candidate export, requires --tag")
    args = parser.parse_args()
    if bool(args.source) != bool(args.tag):
        parser.error("--source and --tag go together")
    base, builds = check(args.baseline, args.history)
    if args.parent:
        check_export(args.parent, base)
    if args.source:
        check_export(args.source, exported(builds[args.tag]))
    for tag,item in builds.items():
        print("Verified", tag, item["tree"], item["binary"])
