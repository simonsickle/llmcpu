"""Rotate the standalone BF16 engine and native llama.cpp on identical long prompts."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import tempfile
import time


def workload(tokens, lengths):
    """The engine decodes the last input token in its first generation step."""
    if not tokens or len(set(lengths)) != len(lengths) or not lengths or not 1 <= min(lengths) <= max(lengths) < 32768:
        raise ValueError("Provide distinct prefill lengths from 1 through 32767 and nonempty source IDs")
    repeated = tokens * (max(lengths) // len(tokens) + 1)
    return "".join(" ".join(repeated[:n+1]) + "\n" for n in lengths)


def check(output, lengths, repeats, steps, answers):
    rows = [json.loads(line) for line in output.splitlines()]
    if len(rows) != repeats * len(lengths):
        raise ValueError("Missing or duplicated measurements")
    times = []
    for index, row in enumerate(rows):
        length = lengths[index % len(lengths)]
        if (row["trial"] != 1 + index // len(lengths) or row["prompt_tokens"] != length + 1 or
                row["streams"] != 1 or row["generated"] != steps or row["passes"] != steps or
                row["drafts"] or row["accepted"] or row["hits"] or row["leaves"] or
                not all(0 < row[k] < math.inf for k in ("prefill_s", "decode_s"))):
            raise ValueError("Wrong prefill length, timing or generation settings")
        ids, = row["outputs"]
        if (len(ids) != steps or any(type(i) is not int or not 0 <= i < 151936 for i in ids) or
                answers.setdefault(length, ids) != ids):
            raise ValueError(f"Invalid or different output IDs after {length} prefill positions")
        times.append(dict(positions=length, prefill_s=row["prefill_s"], decode_s=row["decode_s"]))
    return times


def launch(engine, args, path, answers):
    command = [engine, args.model, "--threads", str(args.threads), "--input", path,
               "--repeat", str(args.repeat), "--steps", str(args.steps)]
    start = time.monotonic()
    proc = subprocess.run(command, text=True, capture_output=True)
    elapsed = time.monotonic() - start
    if proc.returncode:
        raise RuntimeError(proc.stderr[-1500:])
    setup = re.findall(r"threads=(\d+) context=\d+ setup_s=([0-9.]+) backend=([^\s]+)", proc.stderr)
    if len(setup) != 1 or int(setup[0][0]) != args.threads or not 0 <= float(setup[0][1]) <= elapsed:
        raise ValueError("Thread count or load time missing")
    if setup[0][2] != ("llama.cpp" if engine == args.reference else "lossless"):
        raise ValueError("Unexpected engine or weight layout")
    return dict(setup_s=float(setup[0][1]), wall_s=elapsed,
                samples=check(proc.stdout, args.positions, args.repeat, args.steps, answers))


def summarize(rounds, lengths, steps):
    def speed(trial, field, positions=None):
        samples = [s for s in trial["samples"] if positions is None or s["positions"] == positions]
        count = sum(s["positions"] if field == "prefill_s" else steps for s in samples)
        return count / sum(s[field] for s in samples)

    def rates(field, n=None):
        measured = {k: [speed(trial[k], field, n) for trial in rounds] for k in rounds[0]}
        compared = {k: [a/b for a, b in zip(measured["current"], series)]
                    for k, series in measured.items() if k != "current"}
        return dict(tokens_s={k: median(v) for k, v in measured.items()},
                    paired_current_over={k: median(v) for k, v in compared.items()},
                    wins={k: sum(r > 1 for r in v) for k, v in compared.items()})

    return dict(setup_s={k: median(r[k]["setup_s"] for r in rounds) for k in rounds[0]},
                prefill=rates("prefill_s"), decode=rates("decode_s"),
                per_length={str(n): rates("prefill_s", n) for n in lengths})


def run(args):
    engines = {"current": args.current, "llama": args.reference}
    if args.previous:
        engines["previous"] = args.previous
    paths = dict(model=args.model, **engines)
    before = {k: (p.stat().st_dev, p.stat().st_ino, p.stat().st_size, p.stat().st_mtime_ns)
              for k, p in paths.items()}
    if len({v[:2] for v in before.values()}) != len(paths):
        raise ValueError("Use separate engine binaries")
    hashes = {}
    for k, path in paths.items():
        with path.open("rb") as f:
            hashes[k] = hashlib.file_digest(f, "sha256").hexdigest()
    inputs = workload(Path("tests/qwen/validation.ids").read_text().split(), args.positions)
    hashes["input"] = hashlib.sha256(inputs.encode()).hexdigest()
    answers, rounds = {}, []
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "prompts.ids"
        path.write_text(inputs)
        order = list(engines)
        for i in range(args.rounds):
            # Alternate forward and reverse rotations for three engines.
            sequence = order[::-1] if len(order) == 3 and i % 2 else order
            trial = {}
            for k in sequence:
                trial[k] = launch(engines[k], args, path, answers)
                print(i+1, k, round(trial[k]["wall_s"], 3), flush=True)
            rounds.append(trial)
            order = order[1:] + order[:1]
    for k, path in paths.items():
        s = path.stat()
        if before[k] != (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns):
            raise ValueError("A model or executable changed during timing")
    outputs = {str(k): hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
               for k, ids in answers.items()}
    return dict(sha256=hashes, threads=args.threads, affinity=sorted(os.sched_getaffinity(0)),
                omp_proc_bind=os.getenv("OMP_PROC_BIND"), omp_places=os.getenv("OMP_PLACES"),
                positions=args.positions, steps=args.steps, repeat=args.repeat, output_sha256=outputs,
                summary=summarize(rounds, args.positions, args.steps), rounds=rounds)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--current", type=Path, default=Path("build/qwen"))
    p.add_argument("--previous", type=Path, help="A saved standalone qwen executable for a third comparison")
    p.add_argument("--reference", type=Path, default=Path("build/llama-reference"))
    p.add_argument("--positions", type=int, nargs="+", default=[128, 512, 1024])
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--repeat", type=int, default=2)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if (min(args.repeat, args.rounds) < 1 or not 1 <= args.threads <= 256 or not 1 <= args.steps <= 32768 or
            max(args.positions) + args.steps > 32768 or args.out.exists()):
        p.error("Check thread, context and repetition limits and choose a fresh output path")
    report = run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
