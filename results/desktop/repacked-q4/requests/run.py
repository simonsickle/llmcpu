"""Compare prior and opt-in x16 AVX-512 on one local CPU llama-server build."""
import argparse
from hashlib import sha256
import json
import math
import mmap
import os
from pathlib import Path
from statistics import median
import sys
from unittest.mock import patch

sys.dont_write_bytecode = True
import audit
from audit import need


def environment(arm):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LLMCPU_", "LLAMA_", "GGML_"))}
    env.update(LLMCPU_AVX512="1", OPENBLAS_NUM_THREADS="1")
    if arm == "dual":
        env[audit.FLAG] = "1"
    return env


def measure(local, client, case, prompt, prompt_ids, request):
    n, steps = audit.CASES[case]
    need(len(prompt_ids) == n, "Wrong fixture length")
    arrivals = []
    events = local.events

    def capture(c, endpoint, data):
        need(c is client and endpoint == "/completion", "Unexpected endpoint")
        audit.equal(data, dict(**request, prompt=prompt, n_predict=steps), "Completion parameters changed")
        for when, chunk in events(c, endpoint, data):
            arrivals.extend([when] * len(chunk.get("tokens", [])))
            yield when, chunk

    # Retain all original SSE timestamps, including equal times for coalesced tokens.
    with patch.object(local, "events", capture):
        result = local.measure(client, prompt, steps, expected=n)
    gaps = [(b-a)*1000 for a, b in zip(arrivals, arrivals[1:])]
    stats = (median(gaps), sorted(gaps)[math.ceil(.95 * len(gaps))-1], max(gaps))
    for key, value in zip(("itl_median_ms", "itl_p95_ms", "itl_max_ms"), stats, strict=True):
        need(math.isclose(result[key], value, abs_tol=1e-6), "Token clock mismatch")
    t = result["timings"]
    return dict(case=case, prompt_ids=prompt_ids, prompt_sha256=sha256(prompt.encode()).hexdigest(),
                stream_ids=result["tokens"], text_sha256=sha256(result["text"].encode()).hexdigest(),
                cache_n=t["cache_n"], prompt_n=t["prompt_n"], predicted_n=t["predicted_n"],
                draft_n=t.get("draft_n", 0), draft_n_accepted=t.get("draft_n_accepted", 0),
                prompt_ms=t["prompt_ms"], predicted_ms=t["predicted_ms"], predicted_tps=t["predicted_per_second"],
                start_ms=(arrivals[0] - client.started - result["ttft_s"])*1000,
                ttft_ms=result["ttft_s"]*1000, wall_ms=result["wall_s"]*1000, gaps_ms=gaps)


def deliveries(api, lines, rows):
    trace = [dict(case=r["case"], timings=dict(predicted_n=r["predicted_n"])) for r in rows]
    kernels = api.delivered(dict(trials=trace), lines, 0)
    ids = [int(s.split()[-1]) for s in lines if s.startswith("llmcpu delivered ")]
    need(ids == [i for r in rows for i in r["stream_ids"]], "Delivery differs from completion stream")
    for sample, row in zip(trace, rows, strict=True):
        row["delivered_sha256"] = sample["output_sha256"]
    return sorted(s for s in kernels if s.startswith(audit.PREFIXES))


def launch(api, local, model, server, cfg, schedule):
    index, arm, cases = schedule
    rows = []
    original = local.trace_evidence

    def trace(log):
        need(b"failed to set affinity mask" not in log and b"using device CUDA" not in log,
             "Unexpected CPU placement or GPU")
        return original(log)

    # Select the production Linux executable even if a desktop build is also installed.
    with (patch.dict(os.environ, environment(arm), clear=True),
          patch.object(local, "runtime", return_value=server),
          patch.object(local, "trace_evidence", trace),
          local.running(model, "cpu", cfg["threads"], cfg["ctx"], mask=cfg["mask"],
                        batch_threads=cfg["threads"], batch_mask=cfg["mask"],
                        weights=cfg["weights"], bench=True, record_ids=True) as client):
        need(client.binary == server and client.weights == cfg["weights"] and client.checkpoints_disabled
             and client.batch == audit.BATCH and not client.fast_prefill and not client.screen_vocab
             and not client.operators and not client.think, "Unexpected CPU or cache settings")
        fixtures = {}
        for case in cases:
            n, _ = audit.CASES[case]
            if n not in fixtures:
                fixtures[n] = api.workload(client, str(n))
            rows.append(measure(local, client, case, *fixtures[n], cfg["request"]))
    kernels = deliveries(api, client.evidence, rows)
    return dict(round=index, arm=arm, setup_ms=client.setup*1000, kernels=kernels, requests=rows)


def run(args):
    need(not args.out.exists(), "Use a new output filename")
    need(sorted(os.sched_getaffinity(0)) == audit.CPUS, "Use taskset -c 0,2,4")
    root = next(p for p in Path(__file__).resolve().parents if (p/"scripts/bench_desktop.py").is_file())
    sys.path.insert(0, str(root/"scripts"))
    import bench_desktop as api
    import local
    import weight_cache

    kind = "smoke" if args.smoke else "mapped-guard" if args.mapped_guard else "paired"
    rounds = (args.rounds or 4) if kind == "paired" else 1
    cfg = audit.settings(args.model, kind, rounds)
    server = (root/audit.SERVER).resolve(strict=True)
    model = local.resolve_model(args.gguf or args.model)
    scripts = {p.name: p for p in (Path(m.__file__).resolve() for m in (api, local, weight_cache, audit))}
    scripts["run.py"] = Path(__file__).resolve()
    files = dict(**scripts, model=model, server=server)
    need(set(scripts) == audit.SCRIPTS and len(weight_cache.shards(model)) == 1, "Unexpected inputs")
    before = {name: weight_cache.identity(path) for name, path in files.items()}
    with server.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as binary:
        for text in (audit.BASE, audit.WIDE, audit.FLAG, "LLMCPU_TEST_IDS"):
            need(binary.find(text.encode()) >= 0, f"Rebuild the CPU server, missing {text}")
    server_hash = weight_cache.sha256(server)
    if args.server_sha256:
        need(server_hash == args.server_sha256, "Server SHA-256 mismatch")
    need(before["model"]["bytes"] == cfg["gguf_bytes"] and weight_cache.sha256(model) == cfg["gguf_sha256"],
         "Unexpected GGUF size or SHA-256")
    hashes = dict(server_sha256=server_hash, server_bytes=before["server"]["bytes"],
                  scripts={name: weight_cache.sha256(path) for name, path in scripts.items()})
    print(args.model, kind, server_hash, flush=True)
    answers, trials = {}, []
    for expected in audit.plan(kind, rounds):
        need(before == {name: weight_cache.identity(path) for name, path in files.items()}, "Changed inputs")
        row = launch(api, local, model, server, cfg, expected)
        audit.check_launch(row, expected, kind == "mapped-guard", answers)
        trials.append(row)
        times = " ".join(f"{r['case']}={r['wall_ms']:.1f}ms" for r in row["requests"])
        print(f"{len(trials)}/{2*rounds} {row['arm']} {times} delivery verified", flush=True)
    need(before == {name: weight_cache.identity(path) for name, path in files.items()}, "Changed inputs")
    report = dict(settings=cfg, binaries=hashes, trials=trials,
                  summary=audit.summary(trials) if kind == "paired" else {})
    audit.verify(report, server_hash)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(report, f, separators=(",", ":"), allow_nan=False)
        f.write("\n")
    audit.show(audit.read(args.out, server_hash))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=audit.MODELS)
    p.add_argument("--gguf", help="Explicit path to the pinned GGUF if the alias is ambiguous")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--server-sha256", help="Require this exact production build")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--rounds", type=int, choices=(4, 8), help="Matched pairs per workload, default 4")
    mode.add_argument("--smoke", action="store_true", help="One full pair, no speed summary")
    mode.add_argument("--mapped-guard", action="store_true", help="One PP15 pair with mapped weights, no speed summary")
    run(p.parse_args())
