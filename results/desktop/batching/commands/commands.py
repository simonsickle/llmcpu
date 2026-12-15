"""Measure whole JSONL commands with natural stops in six execution orders."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import time

TASKS = [
    dict(prompt="Return the word OK. Nothing else.", steps=37),
    dict(prompt="What is 2 plus 2? Reply in one word.", steps=16, id="２"),
    dict(prompt="Continue this sequence and explain the rule. 4, 7, 10, 13,"),
    dict(prompt="Dime el nombre de un color.", id=321, steps=19),
    dict(prompt="The word for cat in French is", steps=8),
    dict(prompt="List the planets from the Sun outward.", id="first", steps=9),
    dict(prompt="Write the sentence again.\nThe rain stopped.", steps=11),
    dict(prompt="Return the word OK. Nothing else.", steps=37, id="last"),
]
ORDERS = tuple(itertools.permutations((1, 2, 4)))
DEFAULT = 24


def require(value, what):
    if not value:
        raise ValueError(what)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def payload():
    return "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in TASKS).encode()


def verify_rows(rows, ctx):
    require(len(rows) == len(TASKS), "Truncated or extended output")
    for i, (req, rec) in enumerate(zip(TASKS, rows), 1):
        require(set(rec) == {"id", "prompt_tokens", "generated_tokens", "stop", "response"}, "Output keys")
        require(type(rec["id"]) in (int, str) and req.get("id", i) == rec["id"], "Input order changed")
        stop, outputs = rec["stop"], rec["generated_tokens"]
        require(stop in ("limit", "word", "eos"), "Unknown stop")
        require(type(outputs) is int and 0 < outputs <= req.get("steps", DEFAULT), "Output count")
        require(stop != "limit" or outputs == req.get("steps", DEFAULT), "Unexpected limit")
        require(type(rec["prompt_tokens"]) is int and
                0 < rec["prompt_tokens"] <= ctx - 2 - req.get("steps", DEFAULT), "Prompt length")
        require(isinstance(rec["response"], str), "Response is missing")
    a, b = (dict(r, id=None) for r in (rows[0], rows[-1]))
    require(a == b, "Repeated request diverged")


def benchmark(args):
    sys.path.insert(0, str(Path("scripts").resolve()))
    import local
    import weight_cache

    model = local.resolve_model(args.model)
    binary = local.runtime("cpu", None, {})
    command = Path("scripts/batch_prompts.py")
    paths = [model, binary, command, Path("scripts/local.py")]
    initial = [weight_cache.identity(p) for p in paths]
    raw = payload()
    base = [sys.executable, "-B", str(command), args.model, "--threads", str(args.threads),
            "--mask", args.mask, "--steps", str(DEFAULT), "--ctx", str(args.ctx), "--weights", args.weights]
    if args.raw:
        base.append("--raw")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LLMCPU_", "GGML_", "LLAMA_ARG_"))}
    env["PYTHONUTF8"] = "1"
    launches, reference = [], None
    for i, order in enumerate(ORDERS):
        for slots in order:
            cmd = [*base, "--slots", str(slots)]
            start = time.perf_counter_ns()
            proc = subprocess.run(cmd, env=env, input=raw, capture_output=True, timeout=300)
            elapsed = time.perf_counter_ns() - start
            require(proc.returncode == 0, proc.stderr.decode(errors="replace")[-1024:])
            rows = [json.loads(line) for line in proc.stdout.splitlines()]
            verify_rows(rows, args.ctx)
            if reference is None:
                reference = proc.stdout
            require(proc.stdout == reference, "Command output bytes changed")
            launches.append(dict(round=i + 1, slots=slots, elapsed_ns=elapsed, output_sha256=digest(proc.stdout)))
            print(args.model, i + 1, slots, f"{elapsed/1e9:.3f} s", flush=True)
    hashes = [weight_cache.sha256(p) for p in paths]
    require(initial == [weight_cache.identity(p) for p in paths], "Input or runtime changed")
    return dict(model=args.model, threads=args.threads, mask=args.mask, weights=args.weights, ctx=args.ctx,
                raw=args.raw, input_sha256=digest(raw), model_sha256=hashes[0], server_sha256=hashes[1],
                script_sha256=hashes[2], local_sha256=hashes[3], responses=rows, launches=launches)


def summarize(data):
    verify_rows(data["responses"], data["ctx"])
    require(data["input_sha256"] == digest(payload()), "Fixture mismatch")
    expected = digest("".join(json.dumps(t, allow_nan=False) + "\n" for t in data["responses"]).encode())
    launches = data["launches"]
    require(len(launches) == 3 * len(ORDERS), "Expected all six orders")
    rounds = []
    for i, order in enumerate(ORDERS):
        row = {}
        for j, slots in enumerate(order):
            r = launches[3*i + j]
            require(r["round"] == i + 1 and r["slots"] == slots, "Wrong launch order")
            require(r["output_sha256"] == expected, "Response digest mismatch")
            require(type(r["elapsed_ns"]) is int and r["elapsed_ns"] > 0, "Invalid elapsed time")
            row[slots] = r["elapsed_ns"]
        rounds.append(row)
    print(data["model"], "prompts", sum(r["prompt_tokens"] for r in data["responses"]),
          "outputs", sum(r["generated_tokens"] for r in data["responses"]),
          "eos", sum(r["stop"] == "eos" for r in data["responses"]))
    for n in (1, 2, 4):
        gains = [r[1] / r[n] for r in rounds]
        print(n, "slots", f"{median(r[n] for r in rounds)*1e-9:.3f}s", f"{median(gains):.3f}x",
              sum(x > 1 for x in gains), "of", len(gains))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", nargs="?", choices=["qwen3-0.6b", "granite-moe", "qwen2.5-1.5b"])
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--mask", default="0x15")
    p.add_argument("--weights", choices=["repack", "mapped"], default="repack")
    p.add_argument("--raw", action="store_true")
    p.add_argument("--ctx", type=int, choices=[256, 512], default=256)
    p.add_argument("--out", type=Path)
    p.add_argument("--check", nargs="+", type=Path)
    a = p.parse_args()
    if a.check:
        for path in a.check:
            summarize(json.loads(path.read_text(encoding="utf-8")))
    else:
        if a.model is None or a.out is None or a.out.exists():
            p.error("Choose a model and a fresh --out path")
        data = benchmark(a)
        summarize(data)
        with a.out.open("x", encoding="utf-8") as f:
            json.dump(data, f, indent=2, allow_nan=False)
            f.write("\n")


if __name__ == "__main__":
    main()
