"""Run or audit paired, synthetic, mapped MXFP4 GGML graphs. No GGUF is used."""
import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path
from statistics import median
import subprocess

HERE = Path(__file__).resolve().parent
PATCH = HERE if (HERE/"candidate.patch").is_file() else HERE.parent
CASES = {"single": (1, 0), **{f"pair{i}": (2, i) for i in range(5)}}
NODES, ROWS, FAN, CPUS = 72, 2880, 4, [0, 2, 4]
ROUNDS = (1, 4, 8, 12)
REPS = tuple(range(2, 17, 2))


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def equal(a, b, reason):
    need(json.dumps(a, sort_keys=True, allow_nan=False) == json.dumps(b, sort_keys=True, allow_nan=False), reason)


def unique(items):
    obj = dict(items)
    need(len(items) == len(obj), "Duplicate key")
    return obj


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def sources():
    files = [HERE/k for k in ("graph.py", "graph.cpp", "build-graph.sh")]
    files.extend(PATCH/k for k in ("candidate.patch", "candidate.sha256"))
    return {p.name:digest(p) for p in files}


def parameters(case, hot, strip, rounds, reps):
    need(case in CASES and type(hot) is bool and type(strip) is int and strip in (0, 64) and
         type(rounds) is int and rounds in ROUNDS and type(reps) is int and reps in REPS, "Invalid configuration")
    return dict(case=case, hot=hot, strip=strip, rounds=rounds, reps=reps)


def shape(cfg):
    n, shared = CASES[cfg["case"]]
    hot = cfg["hot"]
    active = FAN*n-shared
    banks = 1 if hot else 3*(23//(32//active)+1)
    return dict(kind="shape", inputs=n, shared=shared, hot=int(hot), strip=cfg["strip"], banks=banks,
                distinct_bytes=active*4406400*(1 if hot else NODES))


def counts(cfg, arm, variant):
    n, shared = CASES[cfg["case"]]
    one, two = NODES*(FAN*n-2*shared), NODES*shared
    return dict(kind="check", arm=arm, variant=variant, tiles=[one*720, two*720],
                panels=[one*45, two*(45 if cfg["strip"] else 180)], mask=0x15, scores=NODES*FAN*ROWS*n)


def markers(cfg):
    result = ["llmcpu MXFP4 AVX-VNNI", "llmcpu MXFP4 rows AVX-512 VNNI"]
    for n, count in enumerate(counts(cfg, 0, 0)["tiles"], 1):
        if count:
            result.append(f"llmcpu MXFP4 VBMI x{n} AVX-512 VNNI")
    if cfg["strip"]:
        result.append("llmcpu requested MXFP4 strip 64 rows")
    return sorted(result)


def inspect(cfg, records, trace):
    parameters(**cfg)
    rounds, reps = cfg["rounds"], cfg["reps"]
    need(len(records) == 9+2*rounds, "Missing graph records")
    equal(records[0], shape(cfg), "Weight shapes or distinct bytes changed")
    actual = [s for s in trace if s.startswith(("llmcpu MXFP4", "llmcpu requested MXFP4"))]
    equal(sorted(actual), markers(cfg), "Wrong kernel markers or strip")
    for rows, arms in ((records[1:5], (0, 1)), (records[-4:], (1, 0))):
        equal(rows, [counts(cfg, a, v) for a in arms for v in (0, 1)], "Preflight dispatch or CPU mask")
    scores = counts(cfg, 0, 0)["scores"]
    pairs = []
    for i in range(rounds):
        values = {}
        for pos in (0, 1):
            arm = pos ^ int(i % 4 in (1, 2))
            row = records[5 + 2*i + pos]
            times = row["ns"]
            need(isinstance(times, list) and len(times) == reps and all(type(t) is int and t > 0 for t in times),
                 "Invalid timing sample")
            equal(row, dict(kind="sample", pair=i+1, arm=arm, ns=times, scores=scores*(reps+2)), "Pair order or coverage")
            values[arm] = median(times)
        pairs.append((values[0], values[1]))
    result = dict(checked_fp32=(8+2*rounds*(reps+2))*scores)
    if rounds > 1:
        ratios = [a/b for a,b in pairs]
        result.update(prior_ms=median(a for a,_ in pairs)/1e6, vbmi_ms=median(b for _,b in pairs)/1e6,
                      paired=median(ratios), wins=sum(r > 1 for r in ratios),
                      prior_first=median(r for i,r in enumerate(ratios) if i % 4 in (0, 3)),
                      vbmi_first=median(r for i,r in enumerate(ratios) if i % 4 in (1, 2)),
                      minimum=min(ratios), maximum=max(ratios))
    return result


def verify(data):
    need(set(data) == {"config", "cpus", "source_sha256", "executable_sha256", "trace", "raw", "summary"},
         "Unexpected fields")
    equal(data["cpus"], CPUS, "CPU assignment")
    equal(data["source_sha256"], sources(), "Benchmark or runtime sources changed")
    checksum = data["executable_sha256"]
    need(len(checksum) == 64 and all(c in "0123456789abcdef" for c in checksum), "Missing executable fingerprint")
    equal(data["summary"], inspect(data["config"], data["raw"], data["trace"]), "Summary mismatch")


def read(path):
    data = json.loads(path.read_bytes(), object_pairs_hook=unique)
    verify(data)
    return data


def run(binary, cfg, out):
    need(not out.exists() and out.parent.is_dir(), "Use a new output filename in an existing directory")
    need(sorted(os.sched_getaffinity(0)) == CPUS, "Use taskset -c 0,2,4")
    before, source = digest(binary), sources()
    env = dict(PATH=os.environ["PATH"], LLMCPU_AVX512="512", LLMCPU_STOCK="0",
               LLMCPU_TRACE="1", LLMCPU_MX_VBMI="1")
    if cfg["strip"]:
        env["LLMCPU_MX_STRIP"] = str(cfg["strip"])
    args = (*CASES[cfg["case"]], int(cfg["hot"]), cfg["rounds"], cfg["reps"])
    trial = subprocess.run([binary.resolve(), *map(str, args)], env=env, text=True, capture_output=True, timeout=300)
    need(trial.returncode == 0, trial.stderr[-1200:])
    raw = [json.loads(line, object_pairs_hook=unique) for line in trial.stdout.splitlines()]
    trace = [s for s in trial.stderr.splitlines() if s.startswith("llmcpu ")]
    need(before == digest(binary) and sorted(os.sched_getaffinity(0)) == CPUS, "Executable or worker mask changed")
    data = dict(config=cfg, cpus=CPUS, source_sha256=source, executable_sha256=before,
                trace=trace, raw=raw, summary=inspect(cfg, raw, trace))
    verify(data)
    with out.open("x", encoding="utf-8") as f:
        json.dump(data, f, allow_nan=False, indent=2)
        f.write("\n")
    return read(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--audit", type=Path, nargs="+")
    group.add_argument("--out", type=Path)
    p.add_argument("--case", choices=CASES)
    p.add_argument("--binary", type=Path)
    p.add_argument("--hot", action="store_true")
    p.add_argument("--strip", type=int, choices=(0, 64), default=0)
    p.add_argument("--rounds", type=int, choices=ROUNDS, default=8)
    p.add_argument("--reps", type=int, choices=REPS, default=4)
    a = p.parse_args()
    if a.audit:
        reports = [read(path) for path in a.audit]
        need(len({d["executable_sha256"] for d in reports}) == 1, "Mixed executables")
    else:
        if not a.binary or not a.case:
            p.error("Specify --binary and --case for a new measurement.")
        reports = [run(a.binary, parameters(a.case, a.hot, a.strip, a.rounds, a.reps), a.out)]
    for report in reports:
        print(report["config"], report["summary"])
