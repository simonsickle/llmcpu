"""Check the archived COFF transcript, three candidate edits and optional sources."""
import argparse
import gzip
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile


HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p/"results/desktop/avx512.md").is_file())
DESKTOP = ROOT/"results/desktop"
SCRIPT = "ab10f2e4aba25aa89b5c6cafbcf9b6581a5275ed6c92e29c01019bd059f62242"
LOG = "84d55a0f1e094feba40b3ea92fee1ac9c755ec5fb39c6b3f6cf270692e1a72e4"
BASE = "3a4a11cd474f3fb723c620f3e4cc9a83a9e005e1b51d1305e6af442ff9827474"
# Parent commit, staged tree, uncompressed Git diff, relative path and source order.
CASES = {
    "bundle83": (
        "7e42badc378ba05b8f6945462c9076e14f4addf551d8827c96bdf1873d0e98cd",
        "d5d495c70f78e3f411852187be527e37e6ab7d08d516053ea5c6b8b07bfc18ee",
        "a547b9ea0e02a09463c588a54efb01e7bba491c42ab94ce9c32c86d49792ad94",
        "batching/rebuild83/source/release.patch.gz",
        ("slot_windows.cpp", "prefix_blocks.cpp", "desktop-context.cpp", "desktop-server.cpp")),
    "kvspread80": (
        BASE,
        "06c91aab65660564e1abc93e5149400738d7ab8a0e5e532e2e6794e263b42da5",
        "8490c084a88a09d516328c15ac68212d00b8da3f03afad556cc09907b157868f",
        "kv-wide/spread/release.patch.gz",
        ("desktop-ops.cpp", "kquants.cpp")),
    "column80": (
        BASE,
        "ada541e37f8834c37b6ad8fd4a489610801e87dacd41901ab2ff368e5a50ef58",
        "fe14a2171d2b24ae85aecf2954b9527af936e87293a58dea9c2f668c1f6fdfa4",
        "document-alignment/columns/replay/release.patch.gz",
        ("suffix.cpp", "kquants.cpp")),
}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def transcript(raw):
    lines = iter(raw.decode().splitlines())
    require(next(lines).startswith("clang version 20.1.2 "), "Compiler version")
    for key in ("Target: ", "Thread model: ", "InstalledDir: "):
        require(next(lines).startswith(key), key)
    out = {}
    for tag, (_, _, _, _, names) in CASES.items():
        for name in names:
            prefix = re.escape(tag+" "+name)
            src = re.fullmatch("Compiling "+prefix+r" ([0-9a-f]{64})", next(lines))
            obj = re.fullmatch("COFF "+prefix+r" ([1-9][0-9]*) ([0-9a-f]{64})", next(lines))
            require(src and obj, "Unexpected record for "+prefix)
            out[tag, name] = src[1]
    require(next(lines, None) is None, "Extra output")
    return out


def history(tag, patch, inputs, dest):
    base, tree, _, _, names = CASES[tag]
    env = {k:v for k,v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_OPTIONAL_LOCKS="0", GIT_NO_LAZY_FETCH="1", GIT_CONFIG_NOSYSTEM="1",
               GIT_CONFIG_GLOBAL=os.devnull)
    def git(cwd, *args, data=None):
        return subprocess.check_output(["git", *args], cwd=cwd, env=env, input=data)

    # A fresh local object store receives every index and object write.
    objects = git(ROOT,"rev-parse","--path-format=absolute","--git-path","objects")
    with tempfile.TemporaryDirectory() as temp:
        git(temp,"init","-q","--object-format=sha256")
        env["GIT_ALTERNATE_OBJECT_DIRECTORIES"] = os.fsdecode(objects.rstrip(b"\n"))
        git(temp,"read-tree",base)
        git(temp,"apply","--cached","--whitespace=error","-",data=patch)
        require(git(temp,"write-tree").decode().strip() == tree, "Tree mismatch "+tag)
        for name in names:
            if name.startswith("desktop-"):
                continue
            sub = "src/desktop" if name == "suffix.cpp" else "tests"
            require(sha(git(temp,"show",":"+sub+"/"+name)) == inputs[tag,name], "Source "+name)
        if dest:
            path = dest/tag
            path.mkdir()
            paths = git(temp,"ls-files","-z","--","src","tests")
            git(temp,"checkout-index","--prefix="+str(path)+"/","-z","--stdin",data=paths)
    print("Verified tree",tag,tree)


def generated(work, archived, fresh):
    # CMake embeds the absolute build and include paths in each generated file.
    work = work.resolve()
    exports = work/"local-runs/index-check"
    stage = exports/"raw17"
    for (tag, name), expected in archived.items():
        if name.startswith("desktop-"):
            text = (stage/"build/stage"/name).read_text()
            text = text.replace(str(stage/"src/desktop"),str(exports/tag/"src/desktop"))
            raw = text.encode()
            canonical = text.replace(str(work)+"/","/workspace/llmcpu/").encode()
        else:
            sub = "src/desktop" if name == "suffix.cpp" else "tests"
            raw = canonical = (exports/tag/sub/name).read_bytes()
        require(sha(canonical) == expected, "Historical input "+tag+" "+name)
        if fresh:
            require(sha(raw) == fresh[tag,name], "Replay input "+tag+" "+name)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--history", action="store_true", help="Verify the three SHA-256 Git trees")
    p.add_argument("--prepare", type=Path, help="Export sources into a new directory, implies --history")
    p.add_argument("--work", type=Path, help="Check the CMake inputs in a configured replay directory")
    p.add_argument("--replay", type=Path, help="Check fresh source hashes and record order, requires --work")
    p.add_argument("--bundle", type=Path, help="Path to the uncompressed batch launcher diff")
    args = p.parse_args()
    require(not args.replay or args.work, "Use --work for a fresh transcript")
    require(sha((HERE/"windows.py").read_bytes()) == SCRIPT, "Changed cross-compiler driver")
    raw = (HERE/"wincompile.log").read_bytes()
    require(sha(raw) == LOG, "Changed transcript")
    inputs = transcript(raw)
    dest = None
    if args.prepare:
        args.prepare.mkdir()
        dest = args.prepare.resolve()/"local-runs/index-check"
        dest.mkdir(parents=True)
    for tag, (_, _, digest, relative, _) in CASES.items():
        patch = (args.bundle.read_bytes() if args.bundle and tag == "bundle83" else
                 gzip.decompress((DESKTOP/relative).read_bytes()))
        require(sha(patch) == digest, "Diff mismatch "+tag)
        if args.history or dest:
            history(tag,patch,inputs,dest)
    if dest:
        for name in ("raw17","bundle76"):
            shutil.copytree(dest/"bundle83",dest/name)
    if args.work:
        generated(args.work, inputs, transcript(args.replay.read_bytes()) if args.replay else None)
    print("Verified three diffs, the compiler driver and eight recorded Windows object entries")


if __name__ == "__main__":
    main()
