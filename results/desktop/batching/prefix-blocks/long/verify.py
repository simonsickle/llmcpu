"""Check the 4K and 8K candidate against the export used for the live comparisons."""
import argparse
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent


def require(value, message):
    if not value:
        raise ValueError(message)


def checked(path, expected):
    data = path.read_bytes()
    require(sha256(data).hexdigest() == expected, "Wrong SHA-256 for " + str(path))
    return data


def check_export(path, files):
    for name, fingerprint in files.items():
        checked(path / name, fingerprint)


def history(root, build, patch, files):
    # Keep index entries and newly constructed Git objects entirely in scratch space.
    def git(*args, data=None, env=None):
        return subprocess.check_output(["git", "-C", root, *args], input=data, env=env)

    objects = git("rev-parse", "--path-format=absolute", "--git-path", "objects").decode().strip()
    with tempfile.TemporaryDirectory() as scratch:
        env = dict(os.environ, GIT_INDEX_FILE=str(Path(scratch) / "index"),
                   GIT_OBJECT_DIRECTORY=scratch, GIT_ALTERNATE_OBJECT_DIRECTORIES=objects)
        git("read-tree", build["base"], env=env)
        git("apply", "--cached", "--whitespace=error", "-", data=patch, env=env)
        require(git("write-tree", env=env).decode().strip() == build["tree"], "Different source tree")
        names = git("diff", "--cached", "--name-only", build["base"], env=env).decode().splitlines()
        require(names == build["edits"], "Different edit set")
        # Use the reconstructed tree to check every exported file, including unchanged helpers.
        batches = "".join(build["tree"] + ":" + name + "\n" for name in files).encode()
        blobs = git("cat-file", "--batch", data=batches, env=env)
        offset = 0
        for name, expected in files.items():
            end = blobs.index(b"\n", offset)
            _, kind, size = blobs[offset:end].split()
            offset = end + 1
            end = offset + int(size)
            require(kind == b"blob" and sha256(blobs[offset:end]).hexdigest() == expected and
                    blobs[end:end+1] == b"\n", "Different exported file " + name)
            offset = end + 1
        require(offset == len(blobs), "Unexpected Git objects")


def verify(source=None, repo=None, server=None):
    build = json.loads((HERE / "build.json").read_bytes())
    request = json.loads((HERE / "requests/sources.json").read_bytes())
    for key in ("base", "tree", "patch", "server"):
        require(build[key] == request[key], "Different request study " + key)
    patch = gzip.decompress((HERE / "long.patch.gz").read_bytes())
    require(sha256(patch).hexdigest() == build["patch"], "Changed source patch")
    require(re.findall(r"^diff --git a/(\S+) b/\1$", patch.decode(), flags=re.M) == build["edits"],
            "Unexpected patch paths")
    receipts = {n: checked(HERE / "receipts" / n, h) for n, h in build["receipts"].items()}
    for key in ("base", "tree"):
        require(receipts[key].decode().strip() == build[key], "Different private " + key)
    require(receipts["binaries.sha256"].decode() == build["server"] + "  build/long64/llama-server\n"
            and receipts["binaries.log"] == b"build/long64/llama-server: OK\n", "Changed server")
    require(b"build 13171, commit 88405c1af" in receipts["version.log"]
            and build["compiler"].encode() in receipts["version.log"]
            and b"Linking CXX executable bin/llama-server" in gzip.decompress(receipts["compile.log.gz"]),
            "Missing compiler or revision")
    require(receipts["blocks.log"] == b"Prefix context and block boundaries passed\n"
            and receipts["window.log"] == b"window checks passed\n"
            and b"Ran 355 tests" in receipts["python.log"]
            and receipts["python.log"].endswith(b"OK (skipped=4)\n"), "Incomplete tests")
    records = checked(HERE / "export.sha256", build["export"]).decode().splitlines()
    files = {}
    for line in records:
        value, name = line.split("  ", 1)
        require(not Path(name).is_absolute() and ".." not in Path(name).parts and name not in files,
                "Unexpected export path")
        files[name] = value
    require(len(files) == 333 and set(build["edits"]) <= files.keys(), "Export count")
    for key, value in request["scripts"].items():
        require(files["scripts/" + key + ".py"] == value, "Wrong client file " + key)
    if source:
        check_export(source, files)
    if repo:
        history(repo, build, patch, files)
    if server:
        checked(server, build["server"])
    print("Verified long-context source, build and request identities", build["tree"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Patched source export")
    parser.add_argument("--history", dest="repo", type=Path, help="Repository with the measured base commit")
    parser.add_argument("--server", type=Path, help="Original measured executable")
    verify(**vars(parser.parse_args()))
