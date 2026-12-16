"""Check the historical KV release from Git without rebuilding or running a model.

From the repository root, use the commit where the four-file KV update landed.
Later working trees can use that same --revision. Set --repo only to compare a
local source export with the selected Git tree. The optional --binary check
requires the exact measured Linux executable. For a different build, use
promote.py and fresh score captures instead.
"""
import argparse
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
# Permit an adjacent preparation directory before publishing with the archive.
SERVER = HERE if (HERE / "buildproof.py").is_file() else HERE.parent / "release"
sys.path.insert(0, str(SERVER))
import archive
import buildproof
from protocol import digest, eq, need, read, sha, valid

SCOPE = ("src", "scripts", "tests", "Makefile", "llmcpu.ps1")
FIRST = ("smoke", "check-mapped", "check-mapped-avx2", "time-mapped")
FIRST_INDEX = "9c78180eaf719295032b4388cd76f468e5c234493b448d5abba47292cc1cb6bb"


def git(*args, data=None):
    return subprocess.check_output(["git", *args], input=data)


def entries(tree):
    result = {}
    for item in git("ls-tree", "-rz", tree, "--", *SCOPE).split(b"\0")[:-1]:
        attrs, path = item.decode().split("\t", 1)
        mode, kind, oid = attrs.split()
        need(path not in result and mode in ("100644", "100755") and
             kind == "blob" and valid(oid), "Unexpected tree entry " + path)
        result[path] = (mode, oid)
    return result


def blob(data):
    return sha256(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def verify_blobs(files, repo=None):
    # Read bytes and modes directly from Git, including both launchers and all
    # native sources. No existing local private tree or index is required.
    ids = b"".join(oid.encode() + b"\n" for _, oid in files.values())
    stream = BytesIO(git("cat-file", "--batch", data=ids))
    contents = {}
    for name, (mode, oid) in files.items():
        actual, kind, length = stream.readline().decode().split()
        need(actual == oid and kind == "blob", "Unexpected Git object " + name)
        data = stream.read(int(length))
        need(stream.read(1) == b"\n" and blob(data) == oid, "Wrong bytes " + name)
        if repo is not None:
            path = repo / name
            need(path.resolve() == path and path.is_file() and path.read_bytes() == data,
                 "Different local file " + name)
            need(bool(path.stat().st_mode & 0o100) == (mode == "100755"),
                 "Different executable mode " + name)
        contents[name] = data
    need(not stream.read(), "Extra Git objects")
    return contents


def verify_release(meta, revision, staged_tree=None, repo=None):
    # check_compilers reconstructs the before/after digests of both compiler
    # stages. buildproof.check(Path.cwd()) has already rebuilt all staged trees.
    stage = buildproof.check_compilers(meta)
    commit = git("rev-parse", "--verify", "--end-of-options",
                 revision + "^{commit}").decode().strip()
    need(valid(commit), "Need a SHA-256 repository")
    subprocess.run(["git", "merge-base", "--is-ancestor", stage["base"], commit], check=True)
    parent = entries(stage["base"])
    need(parent == entries(meta["base"]), "The two build parents have different source files")
    selected = commit
    if staged_tree is not None:
        need(valid(staged_tree) and git("cat-file", "-t", staged_tree) == b"tree\n",
             "Pass the full SHA-256 of a staged Git tree")
        need(entries(commit) == parent, "Preflight requires an unmodified release parent")
        selected = staged_tree
    deployed = entries(selected)
    changed = {k for k in parent.keys() | deployed.keys() if parent.get(k) != deployed.get(k)}
    need(changed == set(stage["after"]), "Expected only the four KV source and test edits")
    need(len(deployed) == 332 and all(deployed[k][0] == "100644" for k in changed),
         "Unexpected release file count or mode")
    contents = verify_blobs(deployed, repo.resolve() if repo else None)
    expected = meta["sources"] | meta["guard_source"] | stage["after"]
    eq({k: sha(contents[k]) for k in expected}, expected, "Wrong release source")
    need(buildproof.kernel_form(meta, contents[buildproof.KERNEL]) == "clang19-evex512",
         "Missing Clang 19 correction")
    return selected, len(deployed)


def verify_archive(meta, complete):
    index = read(archive.INDEX.read_bytes())
    need(set(FIRST) <= set(index) and sha(archive.encode({k: index[k] for k in FIRST})) == FIRST_INDEX,
         "Different original mapped captures")
    docs = archive.collect(meta, index, complete)
    need(archive.TABLE.read_bytes() == archive.summary(docs).encode(), "Different results table")
    need((archive.HERE / "SHA256SUMS").read_bytes() == archive.seals().encode(),
         "Archive checksum mismatch")
    return len(docs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True, help="Release commit or parent commit for preflight")
    parser.add_argument("--staged-tree", help="Check this Git tree before committing the release")
    parser.add_argument("--repo", type=Path, help="Also compare each source file under this local path")
    parser.add_argument("--binary", type=Path, help="Require the measured Linux executable byte for byte")
    parser.add_argument("--complete", action="store_true", help="Require all six HTTP captures")
    args = parser.parse_args()
    os.environ.update(GIT_NO_LAZY_FETCH="1", GIT_OPTIONAL_LOCKS="0", GIT_NO_REPLACE_OBJECTS="1")
    meta = buildproof.check(Path.cwd())
    tree, count = verify_release(meta, args.revision, args.staged_tree, args.repo)
    reports = verify_archive(meta, args.complete)
    if args.binary is not None:
        need(digest(args.binary) == meta["binary"], "Different executable. Use promote.py for a new build.")
        print("Matched measured Linux executable", meta["binary"])
    print("Verified", count, "release files and", reports, "HTTP captures for", tree)


if __name__ == "__main__":
    main()
