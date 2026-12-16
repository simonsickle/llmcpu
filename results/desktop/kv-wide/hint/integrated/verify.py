"""Verify the source, linked Linux tests, original command bytes and streamed score checks."""
from argparse import ArgumentParser
from gzip import decompress
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
NATIVE = HERE / "native"
TREE = "63e6d179091bf5371f8b6660729d8d78164b63c34344bf91946f1aa6338deb96"
EXPORT = "04492674cf0365f4acc8804513722d96c0dc92839de50077f20dc9cc9cbf4bbb"
MANIFEST = "f8703e3c27ae02afc70dc6605975608cd5cd6d91de85b0a978aa48432b58226f"
CLI = ("q3-fresh", "q3-window", "q3-fields", "q3-eight", "granite-eight", "oss-final", "q3-4096", "q3-window-avx2")
SCORES = ("3-mapped-check", "3-mapped-avx2-check")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def source(root):
    files = {p.relative_to(root).as_posix(): p
             for name in ("src", "scripts", "tests")
             for p in (root / name).rglob("*") if p.is_file() and "__pycache__" not in p.parts}
    for name in ("Makefile", "README.md", "DESKTOP.md", "llmcpu.ps1", "examples/gpt-oss-fact.jsonl"):
        files[name] = root / name
    data = "".join(f"{digest(files[name].read_bytes())}  {name}\n" for name in sorted(files))
    require(len(files) == 344 and digest(data.encode()) == EXPORT, "Different build source")
    print("Verified 343 exported files and one example")


def native():
    require((HERE / "tree").read_text() == TREE + "\n", "Wrong source tree")
    require(digest((HERE / "release.sha256").read_bytes()) == MANIFEST, "Different patch inputs")
    def read(name):
        return decompress((NATIVE / (name + ".log.gz")).read_bytes()).decode()
    stage = read("stage")
    log = read("build")
    require(digest(stage.encode()) == "2dd813b296fed3e4914ae543e18c102c1db369036f68f3ea43d0e1226400442c" and
            digest(log.encode()) == "9af51446d2faea952454016864d9e64a79ed1a9413dd37324726671a12a4ef29",
            "Changed build transcript")
    require(TREE in stage and "Ran 385 tests" in stage and "OK (skipped=4)" in stage and
            (HERE / "release.sha256").read_text() in stage, "Staging")
    binaries = (HERE / "binaries.sha256").read_text()
    require(binaries in log and "ggml commit:  88405c1" in log and
            "Stock dispatch and single-column replay references passed." in log and
            "PASS 18 isolated processes, 945 worker chunks" in log and
            "full native tests and isolated guard passed" in log, "Native suite")
    guard = json.loads(decompress((NATIVE / "guard.json.gz").read_bytes()))
    require(digest(guard["receipts.sha256"].encode()) == "7895c8d60dd2ee4bb05d3c707f15575bf85baed561febcc156ceab3ae48ede59",
            "Changed guard records")
    hashes = guard.pop("receipts.sha256").splitlines()
    require({name: h for h, name in (line.split("  ") for line in hashes)} ==
            {k: digest(v.encode()) for k, v in guard.items()}, "Guard digests")
    names = [s for s in log.splitlines() if s.startswith("PASS ") and " prefetch=" in s]
    require(len(names) == 18 and len(guard) == 20, "Dispatch checks")
    for row in names:
        _, key, wide, hint = row.split()
        trace = guard[key + ".log"].splitlines()
        require(trace.count("llmcpu paired KV AVX-512") == int(wide == "wide=1") and
                trace.count("llmcpu paired KV prefetch AVX-512") == int(hint == "prefetch=1"), key)
    require(guard["kernels.txt"].count("prefetcht0") >= 8, "Missing prefetch instructions")
    for name, wide in (("wide", True), ("hinted", True), ("fallback", False)):
        record = read(name).splitlines()
        expected = [f"Paired KV matched all 180 chunks, {50 if wide else 0} used AVX-512."]
        expected += [f"KV layout {i} matched all 15 chunks, {10 if wide else 0} used AVX-512." for i in range(4)]
        require(all(record.count(line) == 1 for line in expected), name)
    pins = {name: h for h, name in (s.split("  ") for s in binaries.splitlines())}
    require(len(pins) == 6, "Binary list")
    print("Verified build and native suites", pins["bin/llama-server"])
    return pins["bin/llama-server"]


def check_case(name, binary, work):
    label = ("release92-" if name.startswith("cli-") else "release90-") + name
    raw = decompress((RAW / (label + ".json.gz")).read_bytes())
    receipt = json.loads(raw)
    cmd = [sys.executable, "-BS"]
    if name.startswith("cli-"):
        cmd += [HERE / "cli.py", "check", name[4:]]
    else:
        cmd += [HERE / "live.py", "audit"]
        if "avx2" in name:
            cmd += ["--avx2"]
    path = work / (label + ".json")
    path.write_bytes(raw)
    log = subprocess.check_output([*cmd, "--out", path, "--server-sha", binary])
    require(log == (RAW / (label + ".log")).read_bytes(), label + " transcript")
    print("Verified", label, digest(raw))
    if name.startswith("cli-"):
        return f"| [{name[4:]}](raw/{label}.log) | {receipt['rows']} | [{receipt['reference']}](raw/{label}.json.gz) | `{receipt['stdout_sha256'][:16]}` |"
    summary = receipt["summary"]
    return f"| [{name}](raw/{label}.log) | {summary['requests_per_arm']} | {summary['vectors_per_arm']} | [{summary['compared_fp32']:,}](raw/{label}.json.gz) |"


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source-only", type=Path)
    parser.add_argument("--complete", action="store_true")
    parser.add_argument("--render", action="store_true", help="Regenerate the summary after adding a verified capture")
    args = parser.parse_args()
    if args.source_only:
        return source(args.source_only)
    rejected = HERE / "rejected"
    prior = {"release90-cli-" + name + ".log" for name in CLI[:3]}
    require({p.name for p in rejected.iterdir()} == prior, "Original rejected commands")
    for name in prior:
        require((rejected / name).read_bytes() == b"REJECT no matching local server observed\n", name)
    text = ["# Combined Linux CPU build", "", "[Method](README.md) · [Binary hashes](binaries.sha256) · [Release files](release.sha256)",
            "", "The [Linux build](native/build.log.gz) passed its native suites and 18 isolated attention checks.",
            "The [Python suite](native/index-release90.log.gz) ran 385 tests with four skips. The tables include completed live checks only."]
    expected = set()
    with TemporaryDirectory() as temporary:
        binary = native()
        for names, heading in [
                (["cli-" + s for s in CLI], "Command | Requests | Reference | Output SHA-256 prefix"),
                (SCORES, "Score check | Requests per arm | Score rows per arm | FP32 values per arm")]:
            rows = []
            for name in names:
                label = ("release92-" if name.startswith("cli-") else "release90-") + name
                if not (RAW / (label + ".log")).is_file():
                    require(not args.complete, "Missing " + name)
                    continue
                rows.append(check_case(name, binary, Path(temporary)))
                expected.update((label + ".log", label + ".json.gz"))
            if rows:
                text.extend(["", "| " + heading + " |", "| --- | ---: | --- | --- |", *rows])
    found = {p.name for p in RAW.iterdir()} if RAW.is_dir() else set()
    require(expected == found, "Capture inventory")
    summary = ("\n".join(text) + "\n").encode()
    if args.render:
        (HERE / "summary.md").write_bytes(summary)
    require((HERE / "summary.md").read_bytes() == summary, "Different summary")


if __name__ == "__main__":
    main()
