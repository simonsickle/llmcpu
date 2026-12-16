"""Check both builds, the complete timing transcript and its printed statistics."""
import argparse
from contextlib import redirect_stdout
import gzip
import hashlib
import io
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
RECEIPTS = HERE / "receipts"
NATIVE = HERE / "native"
sys.path.insert(0, str(NATIVE))
import prepare
import report


def digest(data):
    return hashlib.sha256(data).hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def hashes(name, pin):
    data = (RECEIPTS / name).read_bytes()
    require(digest(data) == pin, "Changed receipt " + name)
    return {key: h for h, key in (line.split("  ") for line in data.decode().splitlines())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", action="store_true", help="Regenerate C++ from the original repository root")
    parser.add_argument("--work", type=Path, help="Check retained files from the measured build")
    args = parser.parse_args()

    drivers = hashes("drivers.sha256", "2f3ec3ed688c6a9691be30ef52b2bfab6507f252375c40716784a18fb4626c56")
    binary = hashes("binary.sha256", "cc785a070ed73a470560db5428a7fdc4f4d099fca6e1252d1cdf4f8d2a7ec8a5")
    guards = hashes("guards.sha256", "be7d99c29e608e6102cbe424188fe808ad35acae371a9bcb087e081259940b21")
    inputs = hashes("ancestry.sha256", "abb9dfbbd4e2426cd464ea4ffb097ca073420e817cfc754d4217c3091ff54e52")
    first = hashes("initial/drivers.sha256", "56160f8939927a09252bf79cfaf60e612f3cf84a3f82f8810f2574e3af94a397")
    old = hashes("initial/binary.sha256", "074bc07583fb711686d9f4397a58d2535b7f4fea90de5253b21463499c457ca4")
    for name, h in drivers.items():
        data = (NATIVE / name).read_bytes()
        require(digest(data) == h, "Changed driver " + name)
        if name == "guard.inc":
            data = (RECEIPTS / "initial/guard.inc").read_bytes()
        elif name in ("build.sh", "report.py"):
            data = data.replace(b"24 explicit declines", b"20 explicit declines")
        require(digest(data) == first[name], "Changed initial driver " + name)

    generated = {"bench.cpp", "wide.inc", "plain_hints.inc", "helpers.inc"}
    require(all(old[k] == binary[k] for k in generated), "Kernel changed after rejected guard")
    failure = (RECEIPTS / "initial/selected.log").read_text().splitlines()
    require(failure == ["Failed unexpected store", report.HEAD[0]], "Initial guard transcript")
    for name, h in guards.items():
        data = (RECEIPTS / name).read_bytes()
        expected = report.HEAD if name == "guards/selected.log" else ["PASS unavailable"]
        require(digest(data) == h and data.decode().splitlines() == expected, "Changed guard " + name)

    assembly = gzip.decompress((RECEIPTS / "disassembly.txt.gz").read_bytes())
    require(digest(assembly) == binary["disassembly.txt"], "Different object disassembly")
    compiler = gzip.decompress((RECEIPTS / "compiler.log.gz").read_bytes())
    require(digest(compiler) == binary["compiler.log"], "Compiler")
    for pattern in (rb"vcvtph2ps.*zmm", rb"vfmadd[0-9]+ps.*zmm", rb"prefetcht0",
                    rb"look::batched<false>", rb"look::batched<true>"):
        require(re.search(pattern, assembly), "Missing instruction or loop " + repr(pattern))

    if args.source:
        for path, h in inputs.items():
            require(digest(Path(path).read_bytes()) == h, "Changed source " + path)
        files = prepare.files()
        require(set(files) == generated, "Unexpected translation units")
        for name, text in files.items():
            require(digest(text.encode()) == binary[name], "Changed generated source " + name)
    if args.work:
        for path, h in (binary | guards).items():
            require(digest((args.work / path).read_bytes()) == h, "Changed build " + path)

    raw = (HERE / "raw/kvlook86-time.log").read_bytes()
    require(digest(raw) == "c14852d05464228a41c7b13e80b0bfe4a64888d563d650b2ecbe51deccfafa19", "Timing digest")
    lines = raw.decode("ascii").splitlines()
    cpu, _ = report.parse(lines)
    require(cpu == 0, "Wrong placement")
    out = io.StringIO()
    with redirect_stdout(out):
        report.summarize(lines)
    require(out.getvalue().encode() == (HERE / "report.txt").read_bytes(), "Changed statistics")
    print("Verified original guard failure, four kernels, ten configurations and 192 timed intervals")


if __name__ == "__main__":
    main()
