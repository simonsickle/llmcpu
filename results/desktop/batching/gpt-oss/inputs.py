"""Check the release sources and reconstruct the measured server and Python inputs."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
META = json.loads((HERE / "sources.json").read_bytes())


def require(test, message):
    if not test:
        raise ValueError(message)


def root():
    if "OSS_QUEUE_ROOT" in os.environ:
        return Path(os.environ["OSS_QUEUE_ROOT"]).resolve(strict=True)
    for directory in HERE.parents:
        if (directory / "tests/slot_audit.py").is_file():
            return directory
    raise ValueError("Set OSS_QUEUE_ROOT to the pinned source export or its helper copy")


def helper_files(path, *, audit_only=False):
    released = META["released_helpers_sha256"]
    snapshot = {**released, **META["measured_helper_overrides_sha256"]}
    names = ["tests/slot_audit.py"] if audit_only else list(released)
    files = {name:(path / name).read_bytes() for name in names}
    observed = {name:sha256(data).hexdigest() for name, data in files.items()}
    require(any(observed == {k:variant[k] for k in names} for variant in (released, snapshot)),
            "Helper source changed. Set OSS_QUEUE_ROOT to the pinned export or measured copy.")
    return files


def measured_copy(path, out):
    files = helper_files(path)
    name = "scripts/local.py"
    # Only this unrelated Qwen3 registration differs between the measured
    # helper snapshot and the released Python files. Preserve both hashes.
    files[name] = files[name].replace(
        b'# Qwen2.5 has 256 K/V rows and the CPU path needs four per worker.\n'
        b'DENSE_SLOT_WORKERS = {"qwen2.5-1.5b": 64}',
        b'# Each worker needs four K/V rows. Qwen2.5 has 256 and Qwen3 4B has 1024.\n'
        b'DENSE_SLOT_WORKERS = {"qwen2.5-1.5b": 64, "qwen3-4b": 256}')
    require(sha256(files[name]).hexdigest() == META["measured_helper_overrides_sha256"][name],
            "Cannot reconstruct measured request helper")
    out.mkdir()
    for name, data in files.items():
        dest = out / name
        dest.parent.mkdir(exist_ok=True)
        dest.write_bytes(data)
    helper_files(out)


def verify_native(path, state):
    for name, hashes in META["native_sha256"].items():
        require(sha256((path/name).read_bytes()).hexdigest() == hashes[state], "Changed " + name)
    cmake = path / "src/desktop/CMakeLists.txt"
    require(sha256(cmake.read_bytes()).hexdigest() == META["cmake_sha256"], "CMake file changed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Isolated export at the recorded base revision")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--apply", action="store_true", help="Write the four verified native source edits")
    action.add_argument("--applied", action="store_true", help="Check already edited sources")
    action.add_argument("--helpers", type=Path, help="Create a fresh copy of the measured helper subset")
    action.add_argument("--patch", type=Path, help="Write the exact original unified diff to a new file")
    args = parser.parse_args()
    path = args.source.resolve(strict=True)
    if args.helpers:
        measured_copy(path, args.helpers)
        print("Measured helper inputs verified")
        return
    helper_files(path)
    verify_native(path, "after" if args.applied else "before")
    if not args.applied:
        from candidate import changes
        files, patch = changes(path)
        if args.patch:
            with args.patch.open("xb") as f:
                f.write(patch)
        if args.apply:
            for name, data in files.items():
                (path / name).write_bytes(data)
            verify_native(path, "after")
    print("Source inputs verified for", META["base_commit"])
    print("Candidate patch SHA-256", META["candidate_patch_sha256"])


if __name__ == "__main__":
    main()
