"""Compare ABI and compiler transcripts with both published Linux build manifests."""
import gzip
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import re

D = Path(__file__).resolve().parent
WIDE = D.parents[1] / "kv-wide"
LAUNCHER = WIDE / "hint/integrated"
COMPILER = D.parent / "prefetch"


def need(condition, message):
    if not condition:
        raise ValueError(message)


def pins(data):
    return {name: h for h, name in (s.split("  ", 1) for s in data.splitlines())}


def main():
    spec = spec_from_file_location("inspect_windows", COMPILER / "verify.py")
    checker = module_from_spec(spec)
    spec.loader.exec_module(checker)
    need(sha256((COMPILER / "windows.py").read_bytes()).hexdigest() == checker.DRIVER, "Compiler driver")
    need(sha256((D.parents[3] / "scripts/check_win64_abi.py").read_bytes()).hexdigest() ==
         "84ede35a4af42974f567399ff51338265ec3b4311a532a37130212bdf01148b5", "ABI driver")
    long = json.loads((WIDE / "long/build.json").read_text())
    base = pins((LAUNCHER / "binaries.sha256").read_text())
    guard = json.loads(gzip.decompress((LAUNCHER / "native/guard.json.gz").read_bytes()))
    for name, h in pins(guard["linked.sha256"]).items():
        if name.endswith(".a"):
            base["llama/ggml/src/" + Path(name).name] = h
    inputs = pins((WIDE / "hint/after.sha256").read_text())
    need(long["control"] == base["bin/llama-server"], "Control link")
    for key in ("release90", "long91"):
        ledger = pins((D / (key + ".sha256")).read_text())
        source = inputs if key == "release90" else inputs | long["after"]
        build = base if key == "release90" else long["checks"]["wide"] | {"bin/llama-server": long["binary"]}
        need(len(ledger) == 5 and all(build[k] == v for k, v in ledger.items()), key)
        log = gzip.decompress((D / (key + "-abi.log.gz")).read_bytes()).decode()
        need("Detected the deliberate XMM6 clobber" in log, key)
        need(re.findall("Checking Win64 calls with (.+) dispatch", log) ==
             ["default", "256-bit", "AVX2", "stock"], key)
        need(re.findall(r"Entered (\d+) of 477 Win64 assembly wrappers", log) ==
             ["271", "198", "88", "21"], key)
        need(log.count("Long KV matched all 270 chunks, 0 used AVX-512.") ==
             (3 if key == "long91" else 0), key)
        coff = (D / (key + "-coff.log")).read_bytes()
        recipes = checker.inspect(coff, [(h, path) for path, h in source.items()])
        need(recipes["kquants.cpp"] == long["sources"]["tests/kquants.cpp"], "Kernel test input")
        print("Verified four ABI settings and four Windows objects for", key)


if __name__ == "__main__":
    main()
