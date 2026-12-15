"""Audit paired, fixed-length CPU server completions from JSON alone."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import median

MODELS = {
    "qwen2.5-1.5b": (1117320736, "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"),
    "qwen3-4b": (2497281120, "3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597"),
}
CPUS = [0, 2, 4]
BATCH = dict(threads=3, mask="0x15", strict=False, min_tokens=2, expert_rows=0, expert_strip=0, matrix_rows=0)
FLAG = "LLMCPU_Q4_REPACK_GEMV"
BASE = "llmcpu Q4_K GEMV AVX-512 VNNI"
WIDE = "llmcpu Q4_K packed x16 AVX-512 VNNI"
PACKED = {BASE, "llmcpu Q4_K GEMM AVX-512 VNNI", "llmcpu Q4_K_pack AVX2"}
TILED = "llmcpu Q4_K tiled AVX-512 VNNI 128x256 fma tail 2"
# A 15-input mapped prompt selects llmcpu_tiled4, not the smaller row kernel.
MAPPED = {"llmcpu Q4_K raw GEMV AVX-512 VNNI", TILED}
COMMON = {"llmcpu greedy AVX2", "llmcpu Q6_K dot AVX-512 VNNI", "llmcpu Q8_K quantize AVX-512 VNNI"}
PREFIXES = ("llmcpu Q4_K", "llmcpu Q6_K", "llmcpu Q8_K", "llmcpu greedy ")
ARMS = ("prior", "dual")
COLD = "cold15x32"
A, B, C = WARM = ("15x32", "15x64", "128x32")
CASES = {COLD: (15, 32), A: (15, 32), B: (15, 64), C: (128, 32)}
ROTATION = ((A, B, C), (C, B, A), (B, C, A), (A, C, B),
            (C, A, B), (B, A, C), (A, B, C), (C, B, A))
SCRIPTS = {"run.py", "audit.py", "local.py", "bench_desktop.py", "weight_cache.py"}
SERVER = "build/linux/bin/llama-server"


def need(ok, message):
    if not ok:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, allow_nan=False, separators=(",", ":"), sort_keys=True)


def digest(ids):
    return sha256(canonical(ids).encode()).hexdigest()


def equal(actual, expected, label):
    need(canonical(actual) == canonical(expected), label)


def is_sha(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def plan(kind, rounds):
    need(kind in ("paired", "smoke", "mapped-guard"), "Unknown run type")
    need(type(rounds) is int and rounds in ((4, 8) if kind == "paired" else (1,)), "Round count")
    for i in range(rounds):
        for arm in (ARMS if i % 4 in (0, 3) else ARMS[::-1]):
            yield i + 1, arm, (COLD, *((A,) if kind == "mapped-guard" else ROTATION[i]))


def settings(model, kind, rounds):
    size, checksum = MODELS[model]
    return dict(format=1, kind=kind, model=model, rounds=rounds, gguf_bytes=size, gguf_sha256=checksum,
                server=SERVER, cpus=CPUS, threads=3, mask="0x15", batch=BATCH, ctx=4096,
                weights="mapped" if kind == "mapped-guard" else "repack", gpu_layers=0, slots=1,
                checkpoints=False, warmup=False, draft=None, trace_ids=True, avx512="1",
                controls={FLAG: dict(prior=None, dual="1")},
                request=dict(temperature=0, seed=1, ignore_eos=True, cache_prompt=False, return_tokens=True))


def check_products(markers, mapped, arm):
    need(all(isinstance(s, str) and s.startswith(PREFIXES) for s in markers), "Unknown kernel marker")
    seen = set(markers)
    need(markers == sorted(seen), "Repeated or reordered kernel marker")
    need(COMMON <= seen, f"Missing common dispatch {COMMON-seen}")
    expected, forbidden = (MAPPED, PACKED) if mapped else (PACKED, MAPPED)
    need(expected <= seen and not forbidden & seen, f"Unexpected weight layout {markers}")
    need((WIDE in seen) == (not mapped and arm == "dual"), "Missing or unexpected x16 dispatch")
    need(not any(s.startswith(("llmcpu Q4_K raw", "llmcpu Q4_K_raw", "llmcpu Q4_K rows", "llmcpu Q4_K tiled"))
                 for s in seen) or mapped,
         "Raw Q4_K with repacked weights")
    return sorted(seen - {WIDE})


def number(x):
    return type(x) in (float, int) and math.isfinite(x)


def check_request(row, case, answers):
    fields = ("case prompt_ids prompt_sha256 stream_ids delivered_sha256 text_sha256 cache_n prompt_n "
              "predicted_n draft_n draft_n_accepted prompt_ms predicted_ms predicted_tps start_ms "
              "ttft_ms wall_ms gaps_ms").split()
    need(set(row) == set(fields) and row["case"] == case, "Unexpected or reordered request")
    n, steps = CASES[case]
    equal([row[k] for k in ("cache_n", "prompt_n", "predicted_n", "draft_n", "draft_n_accepted")],
          [0, n, steps, 0, 0], "Cached, speculative or incomplete request")
    for key, count in (("prompt_ids", n), ("stream_ids", steps)):
        ids = row[key]
        need(type(ids) is list and len(ids) == count and all(type(i) is int and 0 <= i < 151936 for i in ids),
             f"Invalid {key} for {case}")
    need(is_sha(row["prompt_sha256"]) and is_sha(row["text_sha256"]), "Missing prompt or text digest")
    need(row["delivered_sha256"] == digest(row["stream_ids"]), "Delivered IDs differ from stream")
    # Compare prompt bytes and IDs, repeated completion text, and every common prefix, across all launches.
    for key, value in ((n, (row["prompt_ids"], row["prompt_sha256"])), ((n, 32), row["stream_ids"][:32]),
                       ((n, steps, "full"), (row["stream_ids"], row["text_sha256"]))):
        need(answers.setdefault(key, value) == value, f"Prompt or completion changed for {case}")
    for k in ("start_ms", "ttft_ms", "wall_ms", "prompt_ms", "predicted_ms", "predicted_tps"):
        need(number(row[k]) and row[k] > 0, f"Invalid {k}")
    ttft, total = row["ttft_ms"], row["wall_ms"]
    gaps = row["gaps_ms"]
    need(type(gaps) is list and len(gaps) == steps - 1 and all(number(x) and x >= 0 for x in gaps)
         and 0 < sum(gaps) <= total - ttft + 1e-5, "Invalid inter-token timing")
    need(row["prompt_ms"] <= ttft + 2 and row["prompt_ms"] + row["predicted_ms"] <= total + 2,
         "Clock mismatch")
    need(math.isclose(row["predicted_tps"], 1000 * (steps - 1) / row["predicted_ms"], rel_tol=1e-8),
         "Wrong decode step count")


def check_launch(row, expected, mapped, answers):
    index, arm, cases = expected
    need(set(row) == {"round", "arm", "setup_ms", "kernels", "requests"}, "Launch fields")
    equal([row["round"], row["arm"]], [index, arm], "Unexpected launch order")
    kernels = check_products(row["kernels"], mapped, arm)
    need(answers.setdefault("kernels", kernels) == kernels, "Other kernel dispatch changed")
    end = row["setup_ms"]
    need(number(end) and end > 0, "Invalid startup time")
    for request, case in zip(row["requests"], cases, strict=True):
        check_request(request, case, answers)
        need(request["start_ms"] >= end - 1e-5, "Overlapping requests")
        end = request["start_ms"] + request["wall_ms"]


def metrics(launch, case):
    row = next(r for r in launch["requests"] if r["case"] == case)
    gaps = sorted(row["gaps_ms"])
    ttft, total = row["ttft_ms"], row["wall_ms"]
    result = dict(prompt_ms=row["prompt_ms"], ttft_ms=ttft, predicted_ms=row["predicted_ms"],
                  after_first_ms=total - ttft, wall_ms=total, itl_median_ms=median(gaps),
                  itl_p95_ms=gaps[math.ceil(.95 * len(gaps))-1], itl_max_ms=gaps[-1])
    if case == COLD:
        result.update(setup_ms=launch["setup_ms"], launch_ttft_ms=row["start_ms"] + ttft,
                      launch_wall_ms=row["start_ms"] + total)
    return result


def contrast(rows, key):
    pairs = [dict(rows[i:i+2]) for i in range(0, len(rows), 2)]
    ratios = [p["prior"][key] / p["dual"][key] for p in pairs]
    def split(arm):
        return median(r for i, r in enumerate(ratios) if rows[2*i][0] == arm)
    return dict(prior=median(p["prior"][key] for p in pairs), dual=median(p["dual"][key] for p in pairs),
                paired=median(ratios), wins=sum(r > 1 for r in ratios), pairs=len(ratios),
                prior_first=split("prior"), dual_first=split("dual"))


def summary(trials):
    table = {}
    for case in CASES:
        rows = [(s["arm"], metrics(s, case)) for s in trials]
        table[case] = {k: contrast(rows, k) for k in rows[0][1]}
    return table


def verify(data, server_sha256=None):
    need(set(data) == {"settings", "binaries", "trials", "summary"}, "Unexpected report fields")
    cfg, files = data["settings"], data["binaries"]
    model, kind, rounds = cfg["model"], cfg["kind"], cfg["rounds"]
    equal(cfg, settings(model, kind, rounds), "Launch settings or pinned GGUF")
    need(set(files) == {"server_sha256", "server_bytes", "scripts"} and
         is_sha(files["server_sha256"]) and type(files["server_bytes"]) is int and files["server_bytes"] > 0
         and set(files["scripts"]) == SCRIPTS and all(is_sha(v) for v in files["scripts"].values()),
         "Missing executable or harness fingerprints")
    if server_sha256 is not None:
        need(files["server_sha256"] == server_sha256, "Unexpected server hash")
    answers = {}
    for row, expected in zip(data["trials"], plan(kind, rounds), strict=True):
        check_launch(row, expected, kind == "mapped-guard", answers)
    equal(data["summary"], summary(data["trials"]) if kind == "paired" else {}, "Summary mismatch")


def unique(items):
    obj = dict(items)
    need(len(obj) == len(items), "Duplicate JSON key")
    return obj


def read(path, server_sha256=None):
    data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)
    verify(data, server_sha256)
    return data


def show(data):
    cfg = data["settings"]
    tokens = sum(len(r["stream_ids"]) for trial in data["trials"] for r in trial["requests"])
    print(cfg["model"], cfg["kind"], len(data["trials"]), "launches,", tokens, "delivered IDs verified")
    for case, metrics_ in data["summary"].items():
        for key, item in metrics_.items():
            print(f"{case:10} {key:16} {item['prior']:8.2f} -> {item['dual']:8.2f} ms "
                  f"{item['paired']:.3f}x {item['wins']}/{item['pairs']} "
                  f"(prior first {item['prior_first']:.3f}x, dual first {item['dual_first']:.3f}x)")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reports", nargs="+", type=Path)
    p.add_argument("--server-sha256")
    args = p.parse_args()
    for report in args.reports:
        show(read(report, args.server_sha256))
