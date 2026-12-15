"""Paired CPU-only prefill probe. Run with taskset or audit an existing JSON."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
BASE = "567c6bc0affd2f3d119ff825d5f53a2afa337cdfc2daf71ee19b6ce4a003b54a"
PATCH = "4274d48cb9af2f83b3490d0303865004a8430390dc7d70c869c2f13e3a18fedf"
MODEL = "9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031"
MODEL_PATH = Path("models/qwen3-0.6b/Qwen3-0.6B-Q8_0.gguf")
SOURCES = ("base.sha256", "candidate.sha256", "model.cpp", "build.sh", "run.py")
ENV = {"LLMCPU_Q8_TAIL": "1", "LLMCPU_STOCK": "0", "LLMCPU_TRACE": "1"}
MARKER = "llmcpu Q8_0 partial prompt AVX-512 VNNI"
CONTEXT = {"ctx": 4096, "batch": 256, "ubatch": 256, "gpu_layers": 0, "workers": 3,
           "mapped": True, "repack": False, "strict": True, "poll": 0, "vocab": 151936}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def identity(path):
    info = path.stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def source_hashes():
    return {name: sha(ROOT / name) for name in SOURCES}


def valid_hash(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value)


def valid_tokens(values, size):
    return (isinstance(values, list) and len(values) == size
            and all(type(x) is int and 0 <= x < 151936 for x in values))


def check_config(lengths, rounds, steps, cpus):
    check(type(rounds) is int and 2 <= rounds <= 60 and not rounds % 2, "use even rounds in 2..60")
    check(type(steps) is int and 1 <= steps <= 16, "steps outside 1..16")
    check(isinstance(lengths, list) and all(type(n) is int and 2 <= n <= 128 for n in lengths)
          and len(set(lengths)) == len(lengths) and any(n % 16 >= 12 for n in lengths),
          "use unique lengths in 2..128 including at least one ragged panel")
    check(isinstance(cpus, list) and len(cpus) == 3 and sorted(set(cpus)) == cpus
          and all(type(x) is int and x >= 0 for x in cpus), "select three CPUs with taskset")


def statistics(pairs, which):
    a, b = zip(*[(which(r[0]), which(r[1])) for r in pairs])
    gains = [x / y for x, y in zip(a, b)]
    return {"base_ms": round(median(a) / 1e6, 5), "tail_ms": round(median(b) / 1e6, 5),
            "paired": round(median(gains), 6), "wins": sum(x > 1 for x in gains)}


def analyze(data):
    lengths, rounds, steps, cpus = (data[key] for key in ("lengths", "rounds", "steps", "cpus"))
    check_config(lengths, rounds, steps, cpus)
    check(data["format"] == 1 and data["base"] == BASE and data["patch_sha256"] == PATCH
          and data["model_sha256"] == MODEL and valid_hash(data["exe_sha256"])
          and data["sources"] == source_hashes() and data["env"] == ENV and data["context"] == CONTEXT,
          "build, model, environment or source identity")
    check(data["events"].count(MARKER) == 1, "missing or duplicated tail marker")
    rows = data["rows"]
    check(len(rows) == len(lengths) * (1 + 2 * (rounds + 1)), "trial count")
    iterator = iter(rows)
    for n in lengths:
        row = next(iterator)
        check(row["kind"] == "input" and row["n"] == n and valid_tokens(row["ids"], n), "prompt IDs")
    reference, geometry, panels = {}, {}, {}
    timings = {n: [] for n in lengths}
    workers = None
    fields = ("matrix_workers", "mapped_workers", "calls", "panels", "panel_macs")
    for r in range(-1, rounds):
        for j in range(len(lengths)):
            index = (j + max(0, r)) % len(lengths)
            n = lengths[index]
            pair = {}
            for place in (0, 1):
                arm = place if r < 0 else (r + index + place) & 1
                row = next(iterator)
                check(row["kind"] == "trial" and (row["n"], row["round"], row["place"], row["arm"])
                      == (n, r, place, arm), "paired order")
                if workers is None:
                    workers = row["workers"]
                check(sorted(row["workers"]) == cpus and row["workers"] == workers, "worker CPU change")
                check(valid_tokens(row["output"], steps) and valid_hash(row["logits_sha256"]), "score record")
                answer = row["output"], row["logits_sha256"]
                check(reference.setdefault(n, answer) == answer, "output IDs or score digest changed")
                values = tuple(row[key] for key in fields)
                check(all(type(x) is int and x >= 0 for x in values), "negative dispatch count")
                matrices, mapped, calls, hits, macs = values
                check(matrices >= 3 and matrices % 3 == 0 and mapped <= matrices
                      and geometry.setdefault(n, values[:2]) == values[:2], "matrix count")
                if arm and n % 16 >= 12:
                    check(0 < hits <= calls and macs > 0 and panels.setdefault(n, values[2:]) == values[2:],
                          "ragged call missing or unstable")
                else:
                    check(calls == hits == macs == 0, "unexpected tail dispatch")
                check(len(row["ns"]) == steps and all(type(x) is int and x > 0 for x in row["ns"]),
                      "invalid wall time")
                pair[arm] = row["ns"]
            if r >= 0:
                timings[n].append(pair)
    result = {}
    for n, pairs in timings.items():
        metric = {"prompt": statistics(pairs, lambda x: x[0]), "panels": panels.get(n, (0, 0, 0))[1]}
        if steps > 1:
            metric.update(decode=statistics(pairs, lambda x: sum(x[1:])), compute=statistics(pairs, sum))
        result[str(n)] = metric
    return result


def measure(args):
    check(args.exe and args.out and not args.out.exists() and args.out.parent.is_dir(),
          "supply --exe and a new --out under an existing directory")
    cpus = sorted(os.sched_getaffinity(0))
    check_config(args.lengths, args.rounds, args.steps, cpus)
    files = [args.model, args.exe]
    before = [identity(path) for path in files]
    check(args.model.stat().st_size == 639446688 and sha(args.model) == MODEL, "wrong GGUF")
    if (ROOT / "candidate.patch").is_file():
        check(sha(ROOT / "candidate.patch") == PATCH, "wrong candidate")
    binary = sha(args.exe)
    sources = source_hashes()
    command = [str(args.exe.resolve()), str(args.model.resolve()), str(args.rounds), str(args.steps),
               *map(str, args.lengths)]
    run = subprocess.run(command, env={"PATH": os.environ["PATH"], **ENV}, capture_output=True, text=True)
    if run.returncode:
        print(run.stderr[-4000:], file=sys.stderr)
        raise RuntimeError(f"model exited with status {run.returncode}")
    check(before == [identity(path) for path in files], "input or executable changed")
    events = [line for line in run.stderr.splitlines() if line.startswith("llmcpu ")]
    data = dict(format=1, base=BASE, patch_sha256=PATCH, model_sha256=MODEL, exe_sha256=binary,
                sources=sources, env=ENV, context=CONTEXT, cpus=cpus, lengths=args.lengths,
                rounds=args.rounds, steps=args.steps, events=events,
                rows=[json.loads(line) for line in run.stdout.splitlines()])
    data["summary"] = analyze(data)
    with args.out.open("x") as out:
        json.dump(data, out, indent=2, allow_nan=False)
        out.write("\n")
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exe", type=Path)
    p.add_argument("--model", type=Path, default=MODEL_PATH)
    p.add_argument("--out", type=Path)
    p.add_argument("--audit", type=Path)
    p.add_argument("--rounds", type=int, default=8)
    p.add_argument("--steps", type=int, default=1)
    p.add_argument("--lengths", type=int, nargs="+", default=[11,12,13,14,15,16,27,28,29,30,31,32])
    args = p.parse_args()
    if args.audit:
        check(not args.exe and not args.out, "--audit takes an existing file")
        data = json.loads(args.audit.read_text())
    else:
        data = measure(args)
    check(analyze(data) == data["summary"], "summary changed")
    print("  PP    current ms  tail ms  paired  wins   panels")
    for n in data["lengths"]:
        row = data["summary"][str(n)]
        t = row["prompt"]
        print(f"{n:4} {t['base_ms']:12.2f} {t['tail_ms']:8.2f} {t['paired']:6.3f} "
              f"{t['wins']:2}/{data['rounds']:<2} {row['panels']:7}")
    print(f"PASS {len(data['lengths']) * data['rounds']} measured pairs")


if __name__ == "__main__":
    main()
