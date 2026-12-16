"""Check the exact paired samples and summarize original/compact time."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


def require(test, what):
    if not test:
        raise ValueError(what)


def hashes(path):
    return sha256(path.read_bytes()).hexdigest()


def check(folder, names, manifest):
    expected = "".join(f"{hashes(folder/name)}  {name}\n" for name in names)
    require(expected.encode() == manifest.read_bytes(), f"Changed manifest or inputs for {manifest}")


def guards(folder):
    names = sorted("guards/"+k+".log" for k in
                   ("normal", "stock", "AVX512=0", "AVX512=256", "VNNI=0", "NO_MXFP4=1", "NO_PAIRS=1"))
    check(folder, names, folder/"guards.sha256")
    for name in names:
        stats = ("enabled=1 cases=224 checked=52416 declined=1736"
                 if name == "guards/normal.log" else "enabled=0 cases=0 checked=0 declined=60")
        require((folder/name).read_text().splitlines() == ["PASS mxcompact " + stats], name)


def report(file):
    plan, *samples, footer = [json.loads(x) for x in file.read_text().splitlines()]
    fields = "width rows inputs banks pairs visits input_step seed".split()
    k, rows, n, banks, rounds, visits, step, seed = params = [plan[key] for key in fields]
    cpu = plan["cpu"]
    require(all(type(v) is int for v in params+[cpu]) and cpu >= 0, "plan fields")
    require(64 <= k <= 8192 and k % 64 == 0 and 16 <= rows <= 8192 and rows % 4 == 0 and
            5 <= n <= 8 and 1 <= banks <= 4096 and 2 <= rounds <= 200 and rounds % 2 == 0 and
            1 <= visits <= 65536 and visits % banks == 0 and 1 <= step <= 8 and
            1 <= seed <= 0x7fffffff, "shape")
    require(file.stem == "-".join(map(str, params)), "filename")
    scores = rows*n*banks
    require(plan == dict(kind="plan", cpu=cpu, **dict(zip(fields, params)),
                         weight_bytes=banks*rows*(k//32)*17, input_span=banks*8*step*(k//32)*34,
                         original_panel=(k//64)*(128*n+64), compact_panel=(k//64)*(64*n+64),
                         reference_scores=scores), "header")
    require(footer == dict(kind="pass", checked_scores=2*scores*(rounds+1)) and
            len(samples) == rounds, "score coverage")
    ratios, orig, comp = [], [], []
    for i, sample in enumerate(samples):
        first = "compact" if (i^seed)&1 else "original"
        x, y = sample["original_ns"], sample["compact_ns"]
        require(type(x) is int and x > 0 and type(y) is int and y > 0 and
                sample == dict(kind="pair", id=i+1, first=first, original_ns=x, compact_ns=y),
                "timing or order")
        ratios.append(x/y)
        orig.append(x/visits/1000)
        comp.append(y/visits/1000)
    ratio = median(ratios)
    by_order = [median(r for s,r in zip(samples,ratios) if s["first"]==arm)
                for arm in ("original", "compact")]
    print(f"| {k} | {rows} | {n} | {banks} | {step} | {median(orig):.3f} | {median(comp):.3f} | "
          f"{ratio:.4f} | {median(abs(r-ratio) for r in ratios):.4f} | {by_order[0]:.4f} | "
          f"{by_order[1]:.4f} | {sum(r > 1 for r in ratios)}/{rounds} |")
    return cpu, rounds, footer["checked_scores"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--native", type=Path, help="Also require the original build records and guards")
    args = parser.parse_args()
    path = args.folder
    files = sorted(path.glob("*.jsonl"))
    require(files, "no samples")
    names = ["binary.sha256", "guards.sha256", "probe.sha256"]
    check(path, names+[k.name for k in files], path/"SHA256SUMS")
    check(Path(__file__).resolve().parent, ["build.sh","compact.inc","compact.hpp","probe.cpp","sweep.sh",
                                          "summarize.py"], path/"probe.sha256")
    if args.native:
        for name in names:
            require((args.native/name).read_bytes() == (path/name).read_bytes(), "different build")
        guards(args.native)
    print("| K | Rows | Inputs | Banks | Input stride in vectors | Original µs | Compact µs | "
          "Ratio | MAD | Original first | Compact first | Wins |")
    print("|" + " ---: |"*12)
    cpus, pairs, compared = zip(*(report(file) for file in files))
    require(len(set(cpus)) == 1, "CPU changed")
    print(f"\nPASS on CPU {cpus[0]} across {sum(pairs):,} pairs and {sum(compared):,} checked scores.")


if __name__ == "__main__":
    main()
