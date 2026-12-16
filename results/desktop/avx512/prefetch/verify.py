"""Check the recorded Windows COFF inputs and compare fresh compiler traces."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / "kv-wide/hint"
LOG = "593b448c138d21958497937fc6a36a0d1d91ecbedffb3556951d59be9e4d746f"
REBUILD = "ea88b3e57a68a4b86e367c7d992e5d33e0358ad20f51e2ac75cdc7b41079ff73"
DRIVER = "46fce539148c7e66c0965b365914ce5f631952750660806cad07cb52763596d1"
PINS = "d88b21222deea6f2ef6fa4751bf1b63e8f3274cba9184dc823af3f0d6745590f"


def require(ok, name):
    if not ok:
        raise ValueError(name)


def inspect(data, pins):
    lines = iter(data.decode("utf-8").splitlines())
    for digest, name in pins:
        require(next(lines, "") == f"PIN {name} {digest}", name)
    for marker in ("clang version ", "Target: ", "Thread model: ", "InstalledDir: "):
        require(next(lines, "").startswith(marker), marker)
    sources, objects = {}, set()
    for variant in ("wide", "restricted"):
        for source in ("desktop-ops.cpp", "kquants.cpp"):
            key = f"{variant} {source}"
            line = next(lines, "")
            match = re.fullmatch("INPUT " + re.escape(key) + r" ([0-9a-f]{64})", line)
            require(match and sources.setdefault(source, match[1]) == match[1], key)
            match = re.fullmatch("COFF " + re.escape(key) + r" ([1-9][0-9]*) ([0-9a-f]{64})", next(lines, ""))
            require(match and match[2] not in objects, key)
            objects.add(match[2])
            if source == "desktop-ops.cpp":
                count = 0
                if variant == "wide":
                    for kernel in ("scores", "values"):
                        for on in ("false", "true"):
                            match = re.fullmatch(f"LOOP {kernel} {on} " +
                                r"convert ([1-9][0-9]*) fma ([1-9][0-9]*) prefetcht0 ([0-9]+)", next(lines, ""))
                            require(match and (int(match[3]) > 0) == (on == "true"), kernel)
                            count += 1
                require(next(lines, "") == f"SPECIALIZATIONS {variant} {count}", "Wrong loop count")
    require(list(lines) == ["PASS four Windows x64 translation units"], "Incomplete transcript")
    return sources


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--compare", type=Path, help="Check a fresh run against the same source pins")
    args = cli.parse_args()
    raw = (HERE / "windows.log").read_bytes()
    pins = (SRC / "after.sha256").read_bytes()
    require(sha256(pins).hexdigest() == PINS, "Native source pins")
    require(sha256((HERE / "windows.py").read_bytes()).hexdigest() == DRIVER, "Cross compiler script")
    require(sha256(raw).hexdigest() == LOG, "Original transcript")
    rows = [line.split("  ") for line in pins.decode().splitlines()]
    old = inspect(raw, rows)
    replay = (HERE / "rebuild.log").read_bytes()
    require(sha256(replay).hexdigest() == REBUILD, "Repeated cross compilation")
    require(inspect(replay, rows)["kquants.cpp"] == old["kquants.cpp"], "Changed test source")
    if args.compare:
        new = inspect(args.compare.read_bytes(), rows)
        # The generated operator contains absolute paths to the included files.
        require(new["kquants.cpp"] == old["kquants.cpp"], "Different test source")
    print("Verified two x64 builds with four optional loops and no paired loops in the restricted objects")


if __name__ == "__main__":
    main()
