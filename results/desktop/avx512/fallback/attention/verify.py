"""Check the four emulator transcripts and link the executable to its native proof."""
from pathlib import Path
from hashlib import sha256
import json

HERE = Path(__file__).resolve().parent
RAW = HERE / "emulated"
BUILD = HERE.parents[2] / "kv-wide/hint/build.json"


def check(test, label):
    if not test:
        raise ValueError(label)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    check(digest(HERE / "emulate.sh") == "6029f78d0fd522b749c55c57650637b9223b8a961e6aa21ce54ed715dbb9fa23", "Driver")
    check(digest(RAW / "SHA256SUMS") == "e7726b4109f1bdda1fde172b99861b6c37ddb2dd7c5b3d05dfddf6c5da7272a7", "Checksums")
    check(digest(BUILD) == "7501c85ab56a368d3e8f7a97a0332da788d0c5cc211ef03a7eed98d9857230c3", "Build")
    metadata = json.loads(BUILD.read_bytes())
    inputs = (RAW / "input.sha256").read_text().splitlines()
    check(len(inputs) == 2 and inputs[1].split()[0] == metadata["partial"], "Native executable")
    logs = {name: h for h, name in (line.split("  ") for line in (RAW / "SHA256SUMS").read_text().splitlines())}
    check(logs == {p.name: digest(p) for p in RAW.iterdir() if p.name != "SHA256SUMS"}, "Transcript inventory")
    expected = ["Paired KV matched all 180 chunks, 0 used AVX-512."] + [
        f"KV layout {i} matched all 15 chunks, 0 used AVX-512." for i in range(4)]
    for cpu in ("Haswell-v2", "EPYC-Rome-v4"):
        for mode in ("automatic", "requested"):
            label = f"{cpu}-{mode}.log"
            lines = (RAW / label).read_text().splitlines()
            warnings = 0 if cpu == "Haswell-v2" else 5
            check(all(line.startswith("qemu-x86_64: warning: TCG") for line in lines[:warnings]), label)
            check(lines[warnings:] == expected, label)
    print("Verified 960 emulated chunks across two CPU profiles and two selector settings")


if __name__ == "__main__":
    main()
