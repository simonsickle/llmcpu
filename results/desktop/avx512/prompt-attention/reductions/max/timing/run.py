"""Compile with the actual Linux desktop operator flags, record and audit the row benchmark."""
from argparse import ArgumentParser
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from statistics import median
import json
import os
import shlex
import subprocess as sp

HERE = Path(__file__).resolve().parent
CASES = ("hot", "dense", "diagonal", "tail", "mixed", "stress")
HEADER = "case round order method rows eligible pool tiles start_ns end_ns voluntary involuntary".split()
PASS = "PASS six fixtures, output bits, fallback masks, input, canaries and four MXCSR modes\n"


def need(ok, why):
    if not ok:
        raise ValueError(why)


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def flags(entry):
    argv = shlex.split(entry["command"])
    need(argv[-4] == "-o" and argv[-2:] == ["-c", entry["file"]], "Unexpected compile command")
    need({"-O3", "-mavx2", "-mfma", "-mf16c"} <= set(argv) and
         not any(a.startswith(("-mavx512", "-ffast-math", "-Ofast")) for a in argv), "Baseline flags")
    return argv[:-4]


def run(source, out):
    cpu, = os.sched_getaffinity(0)
    source = source.resolve()
    build = source/"build/linux"
    op = build/"desktop-ops.cpp"
    inc = source/"src/desktop"
    ggml = source/".deps/llama.cpp/ggml/src"
    database = build/"compile_commands.json"
    entry, = [e for e in json.loads(database.read_bytes()) if Path(e["file"]) == op]
    executable = out/"bench"
    cmd = [*flags(entry), "-I"+str(inc), str(HERE/"bench.cpp"), "-o", str(executable)]
    files = [HERE/"run.py", HERE/"bench.cpp", inc/"fa512_max.inc", op, database, ggml/"ggml-impl.h",
             ggml/"ggml-cpu/vec.h", ggml/"ggml-cpu/ops.cpp"]
    def inputs():
        return {p.name:sha(p) for p in files}
    initial = inputs()
    out.mkdir()
    sp.run(cmd, cwd=entry["directory"], check=True)
    cpu_model = next(s.split(":", 1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                     if s.startswith("model name"))
    stamp = datetime.now(timezone.utc).isoformat()
    r = sp.run([executable], stdout=sp.PIPE, stderr=sp.PIPE)
    need(r.returncode == 0 and r.stderr.decode() == PASS, r.stderr.decode())
    need(initial == inputs(), "Inputs changed")
    record = dict(cpu=cpu, model=cpu_model, utc=stamp, operator=entry, command=cmd,
                  compiler=sp.check_output([cmd[0], "--version"], text=True).splitlines()[0],
                  inputs=initial, program=sha(executable), transcript=r.stderr.decode(),
                  timings=sha256(r.stdout).hexdigest())
    (out/"record.json").write_text(json.dumps(record, sort_keys=True, indent=2)+"\n")
    (out/"native.tsv").write_bytes(r.stdout)


def observations(body):
    header, *rows = body.splitlines()
    need(header == "\t".join(HEADER) and len(rows) == 18*6*2, "Unexpected table")
    values = {name:[] for name in CASES}
    last = 0
    raw = iter(rows)
    for r in range(-2, 16):
        for i in range(6):
            k = (i+r) % 6
            pair = {}
            reverse = ((r == -1) if r < 0 else r % 4 in (1, 2)) != bool(k % 2)
            switches = 0
            for j in range(2):
                line = next(raw).split("\t")
                method = "wide" if bool(j) != reverse else "plain"
                need(line[:4] == [CASES[k],str(r),str(j),method], "Method order")
                n,eligible,pool,tiles,start,stop,v,u = map(int, line[4:])
                need((n,eligible,pool,tiles) == (11 if k==3 else 64,
                     (64,64,64,11,48,0)[k], 1 if k==0 else 8, 512 if r<0 else 4096), "Case shape")
                need(stop > start >= last > -1 and min(v,u) >= 0, "Clock or switches")
                last = stop
                switches += v+u
                pair[method] = (stop-start)/(n*tiles)
            if r >= 0:
                a, b = pair["plain"], pair["wide"]
                values[CASES[k]].append((a, b, a/b, reverse, switches))
    return values


def summary(folder):
    rec = json.loads((folder/"record.json").read_bytes())
    need(rec["transcript"] == PASS and rec["timings"] == sha(folder/"native.tsv"), "Capture")
    for name in ("run.py","bench.cpp"):
        need(rec["inputs"][name] == sha(HERE/name), name)
    need(rec["command"][:-4] == flags(rec["operator"]), "Compiler options changed")
    if (folder/"bench").is_file():
        need(sha(folder/"bench") == rec["program"], "Program")
    stats = observations((folder/"native.tsv").read_text())
    lines = ["# Prompt row maxima on one Linux CPU", "",
             f'{rec["model"]}, CPU {rec["cpu"]}. {rec["compiler"]}.', "",
             "[Raw intervals](native.tsv) · [Inputs and compiler options](record.json)", "",
             "A calls the original 64-column GGML maximum. B tries AVX-512 and calls A on each exceptional row. "
             "Each timed interval covers 4,096 tiles. Two warm-up pairs per case are excluded. "
             "Times are separate medians in nanoseconds per row. Ratios are medians of the 16 matched A/B "
             "intervals or their eight-pair order splits. The last column counts pairs with a context switch "
             "during either arm. Every timed pair is included.", "",
             "| Case | A ns | B ns | A/B | B wins | A first | B first | Switched |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for case, pairs in stats.items():
        a,b,ratios,order,switches = zip(*pairs)
        first, second = (median(q for q,r in zip(ratios, order) if r == x) for x in (False,True))
        lines.append(f"| {case} | {median(a):.2f} | {median(b):.2f} | {median(ratios):.3f}× | "
                     f"{sum(q>1 for q in ratios)}/16 | {first:.3f}× | {second:.3f}× | "
                     f"{sum(s>0 for s in switches)}/16 |")
    lines += ["", "This isolates row maxima on synthetic scores. It excludes score production, softmax, "
              "model loading and token generation. Mixed and stress deliberately trigger fallback on "
              "25% and 100% of rows respectively.", ""]
    return "\n".join(lines).encode()


def sums(folder):
    return "".join(sha(folder/k)+"  "+k+"\n" for k in ("native.tsv","record.json","summary.md")).encode()


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, help="Run on a Linux source export with compile_commands.json")
    cli.add_argument("--out", type=Path, required=True, help="Fresh directory to record, existing directory to verify")
    args = cli.parse_args()
    out = args.out.resolve()
    if args.source:
        run(args.source, out)
        (out/"summary.md").write_bytes(summary(out))
        (out/"SHA256SUMS").write_bytes(sums(out))
    need((out/"SHA256SUMS").read_bytes() == sums(out), "Record hashes")
    body = summary(out)
    need((out/"summary.md").read_bytes() == body, "Summary differs")
    print(body.decode(), end="")


if __name__ == "__main__":
    main()
