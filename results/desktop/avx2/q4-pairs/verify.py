"""Replay the guarded Q4_K results and both timing orders on each matrix shape."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from statistics import median
import re
import subprocess as sp

HERE = Path(__file__).resolve().parent
NAMES = ("kquants.S", "q4raw_256.inc", "dispatch.cpp")
PASS = "PASS 1176 guarded cases, 23016 AVX2 score pairs, 3360 scalar checks"
SIZES = ((6, 8960), (35, 1536), (10, 9728), (38, 2560))
ORDER = ("x1,x2", "x2,x1", "x2,x1", "x1,x2", "x2,x1", "x1,x2", "x1,x2", "x2,x1")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def compare(a, expected, tol):
    require(abs(float(a) - expected) < tol, "Statistic mismatch")


def report(text, *, bridge=True):
    # Keep the compiler, flags, both ABI checks and every pair in raw.log.
    lines = iter(s for s in text.splitlines() if not s.startswith("+ "))
    require(next(lines) == PASS and text.count(PASS) == 1+int(bridge), "Kernel check")
    require(next(lines) == "Synthetic repeated AVX2 strips, one core, activation preparation included, 24 calls per arm",
            "Different loop count or workload")
    table = ["# AVX2 single-row and two-row measurements", "",
             "[Protocol and replay](README.md) · [Commands and output](raw.log) · [Kernel](kernel.inc)", "",
             "Both calling conventions passed 1,176 guarded cases each. Each compared 23,016 output values "
             "bit for bit between kernels and checked 3,360 of them against a scalar calculation.", "",
             "Each row summarizes eight pairs on one logical CPU. The times include input packing. "
             "A block contains 256 weights. Ratios divide single-row time by two-row time in each pair. "
             "Above one favors two rows. The last two columns separate the launch orders.", "",
             "| Weights per row | Rows | Single ns/block | Two rows ns/block | Median paired ratio | Two-row wins | Single first | Two rows first |",
             "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for k, rows in SIZES:
        prefix = f"K={k} rows={rows} "
        single, pair, ratios = [], [], []
        for order in ORDER:
            line = next(lines)
            m = re.fullmatch(re.escape(prefix + f"order={order} ") +
                             r"x1=(\d+\.\d{7}) x2=(\d+\.\d{7}) ns/block ratio=(\d+\.\d{6})", line)
            require(m, line)
            a, b = map(float, m.groups()[:2])
            require(0 < a < 100000 and 0 < b < 100000, "Invalid duration")
            compare(m[3], a/b, 0.00000051 + 0.000000051*(1+a/b)/b)
            single.append(a)
            pair.append(b)
            ratios.append(a/b)
        m = re.fullmatch(prefix + r"median x1=(\d+\.\d{4}) x2=(\d+\.\d{4}) ns/block paired=(\d+\.\d{4})x wins=(\d)/8", next(lines))
        require(m, "Missing medians")
        for actual, values in zip(m.groups()[:3], (single, pair, ratios), strict=True):
            compare(actual, median(values), 0.0000501)
        wins = sum(r > 1 for r in ratios)
        require(int(m[4]) == wins, "Win count")
        left, right = (median(r for r, mark in zip(ratios, ORDER) if mark == arm) for arm in ORDER[:2])
        table.append(f"| {k*256:,} | {rows:,} | {median(single):.3f} | {median(pair):.3f} | "
                     f"{median(ratios):.3f}× | {wins}/8 | {left:.3f}× | {right:.3f}× |")
    require(list(lines) == ([PASS] if bridge else []), "Incomplete Windows bridge check or extra output")
    table += ["", "These are repeated, synthetic weight strips. Model loading, attention, prompt processing "
              "and synchronization across workers fall outside these measurements. A model benchmark is needed to estimate token throughput."]
    return "\n".join(table) + "\n"


def replay(path):
    table = report((path / "raw.log").read_text())
    table = table.replace("| Weights per row", "## Logical CPU 1\n\n| Weights per row")
    for name, heading in (("again.log", "Logical CPU 1, repeat"), ("second-cpu.log", "Logical CPU 2")):
        trial = report((path / name).read_text(), bridge=False)
        rows = [row for row in trial.splitlines() if row.startswith("| ")]
        table += f"\n## {heading}\n\n[Timing log]({name})\n\n" + "\n".join(rows) + "\n"
    return table


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--history", action="store_true")
    args = cli.parse_args()
    require(replay(HERE) == (HERE / "summary.md").read_text(), "Changed summary")
    if args.history:
        revision = (HERE / "base.txt").read_text().strip()
        require(re.fullmatch("[a-f0-9]{64}", revision), "Base revision")
        names = ["src/desktop/" + n for n in NAMES]
        manifest = ""
        for f in names:
            data = sp.check_output(["git", "show", revision+":"+f], cwd=HERE)
            manifest += sha256(data).hexdigest() + "  " + f + "\n"
        require(manifest == (HERE / "inputs.sha256").read_text(), "Source hashes")
    print("PASS both ABIs and 96 measured pairs")


if __name__ == "__main__":
    main()
