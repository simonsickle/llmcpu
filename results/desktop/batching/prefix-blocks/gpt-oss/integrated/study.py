"""Collect real GPT-OSS CPU prefix evidence under original, recompute and reuse policies."""
import argparse
import fcntl
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch

import cases
import gate
from cases import a
import run as pilot


def request(local, client, plan, use, timed):
    ids, steps, ignore = plan
    payload = dict(id_slot=0, prompt=ids, cache_prompt=use, n_predict=steps, ignore_eos=ignore,
                   return_tokens=True, temperature=0, seed=1)
    parts, final, first = [], None, None
    start = perf_counter()
    for when, part in local.events(client, "/completion", payload):
        parts.append(pilot.pick(part, "index id_slot stop tokens content"))
        if part["tokens"] and first is None:
            first = when
        if part["stop"]:
            final = part
    stop = perf_counter()
    a.need(first and final, "Incomplete stream")
    settings = pilot.pick(final["generation_settings"], "n_predict temperature ignore_eos seed backend_sampling stream n_probs")
    counts = pilot.pick(final["timings"], "prompt_n cache_n predicted_n draft_n draft_n_accepted")
    last = pilot.pick(final, "truncated stop_type stopping_word tokens_predicted tokens_evaluated tokens_cached")
    text = "".join(p["content"] for p in parts)
    row = dict(payload=payload, stream=parts, settings=settings, counts=counts, final=last,
               text_sha256=sha256(text.encode()).hexdigest())
    if timed:
        row["times"] = dict(wall=stop-start, first=first-start,
                            prompt_ms=final["timings"]["prompt_ms"], generation_ms=final["timings"]["predicted_ms"])
    return row


def launch(local, report, arm, binary, model, staff, timed=False):
    out = dict(arm=arm, rows=[])
    report["launches"].append(out)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LLMCPU_", "GGML_", "LLAMA_"))}
    env.update(LLMCPU_AVX512="1", LLMCPU_VNNI="1")
    if not timed:
        env["LLMCPU_TEST_SLOT_LOGITS"] = "1"
    if arm != "original":
        env.update(LLMCPU_PREFIX_BLOCKS="1", LLMCPU_PREFIX_OSS="gpt-oss-20b")
    popen, trace = subprocess.Popen, local.trace_evidence

    def command(argv, *args, **kwargs):
        a.need(argv[:3] == [str(binary), "-m", str(model)] and "flags" not in out, "Wrong invocation")
        flags = argv[3:].copy()
        flags[flags.index("--port") + 1] = "PORT"
        out["flags"] = flags
        out["controls"] = {k: v for k, v in kwargs["env"].items() if k.startswith("LLMCPU_")}
        return popen(argv, *args, **kwargs)

    def evidence(data):
        lines = data.decode(errors="replace").splitlines()
        out["setup"] = [" ".join(line.split()) for line in lines if re.search(
            r"\b(?:n_swa|n_ctx|n_ctx_seq|n_seq_max|n_batch|n_ubatch|kv_unified|arch)\s*=\s*\S+\s*$"
            r"|creating\s+(?:non-)?SWA KV cache|using full-size SWA cache"
            r"|cells,\s+\d+ layers,.*seqs\), K \(", line)]
        out["events"] = trace(data)
        return out["events"]

    with (patch.dict(os.environ, env, clear=True), patch.object(local, "runtime", return_value=binary),
          patch.object(subprocess, "Popen", command), patch.object(local, "trace_evidence", evidence),
          local.running(model, "cpu", 3, 2048, mask="0x15", batch_threads=3, batch_mask="0x15",
                        bench=True, weights="mapped", record_ids=True, ubatch_size=256, extra=pilot.FLAGS) as client):
        a.need(client.binary == binary and os.path.samefile(binary, f"/proc/{client.pid}/exe"), "Wrong server")
        props, slots = client.json("/props"), client.json("/slots")
        a.need(Path(props["model_path"]).resolve() == model.resolve() and props["total_slots"] == 1, "Wrong model or slots")
        out["slots"] = [pilot.pick(s, "n_ctx is_processing speculative llmcpu_prefix_block llmcpu_prefix_oss") for s in slots]
        out["config"] = dict(weights=client.weights, batch=client.batch, ubatch=client.ubatch_size,
                             checkpoints_disabled=client.checkpoints_disabled)
        a.equal(out["slots"], [gate.slot(arm)], ("Eligibility failed", out["slots"]))
        scenario = report["meta"]["scenario"]
        data = cases.capture(local, client, scenario, staff)
        report.setdefault("inputs", data)
        out["inputs_sha256"] = a.digest(data)
        prior = gate.continuation(report["launches"][0]) if scenario == "edges" and arm != "original" else []
        plans = cases.plans(scenario, data, staff, prior)
        start = perf_counter()
        for i, plan in enumerate(plans):
            row = request(local, client, plan, arm == "reuse" and i > 0, timed)
            out["rows"].append(row)
            if scenario == "edges" and i == 0 and arm == "original":
                plans[1] = cases.plans(scenario, data, staff, gate.continuation(out))[1]
            if not timed:
                print(arm, i, len(plan[0]), row["counts"], row["final"]["stop_type"], row["text_sha256"][:12], flush=True)
        if timed:
            out["wall"] = perf_counter() - start
            out["startup"] = client.setup
        out["affinity"] = pilot.affinity(client.pid)


def check_sources(repo, manifest):
    src = gate.SOURCE
    for name, pin in src["files"].items():
        a.need(sha256((repo/name).read_bytes()).hexdigest() == pin, "Source mismatch " + name)
    for name, pin in src["patches"].items():
        a.need(sha256((manifest/name).read_bytes()).hexdigest() == pin, "Patch mismatch " + name)
    for name in ("base", "tree"):
        a.need((manifest/name).read_text().strip() == src[name], "Changed " + name)
    a.need((manifest/"binaries.sha256").read_text().split() == [gate.SERVER, "build/ossblocks58/llama-server"],
           "Changed executable manifest")


def collect(args, report, order, timed=False):
    repo = args.repo.resolve(strict=True)
    binary = args.server.resolve(strict=True)
    staff = repo / a.FIXTURE
    check_sources(repo, args.manifest)
    sys.path.insert(0, str(repo / "scripts"))
    import local
    import weight_cache
    a.need(Path(local.__file__).resolve() == repo/"scripts/local.py", "Wrong launcher")
    model = local.resolve_model("gpt-oss-20b")

    def stamp():
        return [weight_cache.identity(f) for f in (model, binary)]

    initial = stamp()
    workers = sorted(os.sched_getaffinity(0))
    a.need(workers == [0, 2, 4] and [s["bytes"] for s in initial] == [a.BYTES, gate.SERVER_BYTES], "Affinity or size")
    with model.open("rb") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        a.need(os.path.samestat(os.fstat(f.fileno()), model.stat()), "Model changed")
        report["meta"] = dict(scenario=args.scenario, workers=workers, tools=gate.tools(), tree=gate.SOURCE["tree"],
                              model=model.name, model_sha256=file_digest(f, "sha256").hexdigest(), model_bytes=initial[0]["bytes"],
                              server_bytes=initial[1]["bytes"], server_sha256=weight_cache.sha256(binary),
                              fixture_sha256=weight_cache.sha256(staff), timed=timed)

        def guard():
            a.need(stamp() == initial and sorted(os.sched_getaffinity(0)) == workers, "Files or workers changed")
            check_sources(repo, args.manifest)
            gate.metadata(report["meta"], timed)

        guard()
        print("Pinned", report["meta"], flush=True)
        for arm in order:
            launch(local, report, arm, binary, model, staff, timed=timed)
            guard()


def options(p):
    p.add_argument("--repo", type=Path, default=Path("local-runs/index-check/ossblocks58"))
    p.add_argument("--server", type=Path, default=Path("build/ossblocks58/llama-server"))
    p.add_argument("--manifest", type=Path, default=Path("local-runs/slot58/ossblocks58"))
    p.add_argument("--out", type=Path, required=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("--scenario", choices=cases.SCENARIOS, required=True)
    p.add_argument("--capture-only", action="store_true")
    args = p.parse_args()
    report = dict(launches=[])
    with args.out.open("xb") as out:
        try:
            collect(args, report, gate.ARMS)
            report["result"] = gate.evaluate(report, args.repo/a.FIXTURE)
        except Exception as exc:
            report["invalid"] = f"{type(exc).__name__}: {exc}"
        finally:
            out.write(json.dumps(report, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()+b"\n")
    return gate.check(args.out, args.repo/a.FIXTURE, args.capture_only)


if __name__ == "__main__":
    sys.exit(main())
