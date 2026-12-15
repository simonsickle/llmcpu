"""Verify the two archived console transcripts, raw records and optional Git source."""
import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess

import audit

HERE = Path(__file__).resolve().parent
COMMIT = "25e0f88b508669a231b210d15ce470ad8233fef2c20b171c51ac450b29036178"
TREES = {
    "scripts": "d4d0e84af580fed357285571069296f8cf4a18f2922c22771efffd98418bc8e9",
    "src/desktop": "066500e3895008602cc084b9030f68dd69d8449e4fd19e7a6a99e05678c9902b",
    "tests": "0969c09bd0a9ccec11c419e860824cc9fab903869e480e72b041fd7a210ab9df",
}
MODES = ("quick", "long")


def git_source(repo, manifest):
    """Read only the pinned tree entries and small study inputs."""
    def git(*args, data=b""):
        return subprocess.check_output(["git", "-C", str(repo), *args], input=data)

    raw = git("ls-tree", COMMIT, "--", *TREES).decode("ascii").splitlines()
    audit.need(raw == [f"040000 tree {h}\t{name}" for name, h in TREES.items()], "Unexpected Git trees")
    files = {**manifest["helper_sha256"], "scripts/local.py": manifest["source_edits"]["scripts/local.py"]["after"],
             str(audit.FIXTURE): audit.STAFF, str(audit.SOURCES): audit.SOURCE_PIN}
    query = "".join(f"{COMMIT}:{path}\n" for path in files).encode()
    blobs = io.BytesIO(git("cat-file", "--batch", data=query))
    for path, pin in files.items():
        _, kind, size = blobs.readline().split()
        audit.need(kind == b"blob" and sha256(blobs.read(int(size))).hexdigest() == pin and blobs.read(1) == b"\n",
                   "Unexpected Git blob " + path)
    audit.need(blobs.read() == b"", "Unexpected Git output")


def verify_record(mode, fixture):
    raw = (HERE / "raw" / f"{mode}.json").read_bytes()
    report = audit.parse(raw)
    audit.keys(report, "meta tokenization launches result")
    meta = report["meta"]
    audit.need(meta["mode"] == mode and meta["steps"] == 4, "Wrong mode or step count")
    result = audit.evaluate(report, fixture)
    audit.equal(result, report["result"], "Different comparison result")
    transcript = [f"Pinned {meta}"]
    for launch in report["launches"]:
        audit.equal(launch["affinity"], [[0, 2, 4]], "Different observed Linux masks")
        for i, row in enumerate(launch["rows"]):
            transcript.append(f"{launch['arm']} {i} {len(row['payload']['prompt'])} "
                              f"{row['counts']} {row['text_sha256'][:12]}")
    label = "PASS" if result["passed"] else "REJECT"
    out = f"local-runs/mx18/oss-prefix57-{mode}.json"
    transcript.append(f"{label} {out} {sha256(raw).hexdigest()} {json.dumps(result, sort_keys=True)}")
    actual = (HERE / "raw" / f"{mode}.txt").read_bytes()
    audit.need(actual == ("\n".join(transcript) + "\n").encode(), "Different console record " + mode)
    print(mode, label, result["lengths"], "cached", result["cache_n"], "scores per arm", result["scores_per_arm"])
    return result


def checksums():
    names = ["README.md", "run.py", "audit.py", "test_gate.py", "verify.py"]
    for mode in MODES:
        names += [f"raw/{mode}.json", f"raw/{mode}.txt"]
    return "".join(f"{sha256((HERE / name).read_bytes()).hexdigest()}  {name}\n" for name in sorted(names)).encode()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=Path("."), help="Checkout containing the public fixture and release manifest")
    p.add_argument("--git-source", action="store_true", help="Check release inputs in the original Git commit")
    p.add_argument("--source", type=Path, help="Check the pinned launcher helpers in a matching source export")
    args = p.parse_args()
    audit.need(checksums() == (HERE / "SHA256SUMS").read_bytes(), "Archive checksums differ")
    manifest = (args.repo / audit.SOURCES).read_bytes()
    audit.need(sha256(manifest).hexdigest() == audit.SOURCE_PIN, "Wrong release manifest")
    if args.git_source:
        git_source(args.repo, audit.parse(manifest))
    if args.source:
        audit.check_sources(args.source)
    for mode in MODES:
        verify_record(mode, args.repo / audit.FIXTURE)


if __name__ == "__main__":
    main()
