"""Capture full-vocabulary evidence for aligned GPT-OSS prompt reuse on the b13171 server."""
import argparse
import fcntl
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from unittest.mock import patch

import audit

HERE = Path(__file__).resolve().parent
FLAGS = ("--slots", "--no-kv-unified", "-lv", "4", "--no-log-prefix", "--no-log-timestamps")


def tokenize(client, staff, boundary):
    # Tokenize each source once per server. Keep the last complete line at
    # or before the chosen boundary. Newline IDs pad the remaining positions.
    rows = staff.read_text(encoding="utf-8").strip().splitlines()
    page = ["Use the following fictional directory. Answer with one field.", rows[0]]
    for branch in ("East", "West", "North"):
        for line in rows[1:]:
            name, fields = line.split(";", 1)
            page.append(f"{name} {branch};{fields}")
    texts = ["\n".join(page) + "\n", "\n",
             "City for Amina East?\nAnswer", "Desk for Bruno East?\nAnswer", "Team for Clara East?\nAnswer"]
    pieces = [client.json("/tokenize", dict(content=text, add_special=False, parse_special=False,
                                            with_pieces=True))["tokens"] for text in texts]
    document, newline, *queries = pieces
    stop = max(i + 1 for i, token in enumerate(document[:boundary])
               if isinstance(token["piece"], str) and token["piece"].endswith("\n"))
    prefix = [t["id"] for t in document[:stop]] + [newline[0]["id"]] * (boundary - stop)
    return pieces, [prefix + [t["id"] for t in q] for q in queries]


def pick(data, fields):
    return {k: data[k] for k in fields.split() if k in data}


def request(client, prompt, use, steps):
    payload = dict(id_slot=0, prompt=prompt, cache_prompt=use, n_predict=steps,
                   ignore_eos=True, return_tokens=True, temperature=0, seed=1)
    stream = []
    last = None
    for _, part in local.events(client, "/completion", payload):
        stream.append(pick(part, "index id_slot stop tokens content"))
        if part["stop"]:
            last = part
    audit.need(last is not None, "Stream closed without a final response")
    final = pick(last, "truncated stop_type stopping_word tokens_predicted tokens_evaluated tokens_cached")
    cfg = pick(last["generation_settings"], "n_predict temperature ignore_eos seed backend_sampling stream n_probs")
    counts = pick(last["timings"], "prompt_n cache_n predicted_n draft_n draft_n_accepted")
    text = "".join(part["content"] for part in stream)
    return dict(payload=payload, stream=stream, final=final, settings=cfg, counts=counts,
                text_sha256=sha256(text.encode()).hexdigest())


def affinity(pid):
    # Different pool threads may have narrower masks. Record their observed
    # union and distinct masks after evaluation, while the server is alive.
    masks = set()
    for task in Path(f"/proc/{pid}/task").iterdir():
        try:
            masks.add(tuple(sorted(os.sched_getaffinity(int(task.name)))))
        except ProcessLookupError:
            continue
    return [list(mask) for mask in sorted(masks)]


def launch(report, arm, binary, model, staff):
    out = dict(arm=arm, rows=[])
    report["launches"].append(out)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LLMCPU_", "GGML_", "LLAMA_"))}
    env.update(LLMCPU_TEST_SLOT_LOGITS="1", LLMCPU_AVX512="1", LLMCPU_VNNI="1")
    base_popen, evidence = subprocess.Popen, local.trace_evidence

    def capture_command(argv, *args, **kwargs):
        audit.need(argv[:3] == [str(binary), "-m", str(model)] and "flags" not in out, "Unexpected child")
        flags = argv[3:].copy()
        flags[flags.index("--port") + 1] = "PORT"
        out["flags"] = flags
        out["controls"] = {k: v for k, v in kwargs["env"].items() if k.startswith("LLMCPU_")}
        return base_popen(argv, *args, **kwargs)

    def capture_evidence(data):
        # Whitelist just initialization settings plus the existing trace.
        # Never copy API keys, arbitrary environment variables or HTTP headers.
        lines = data.decode(errors="replace").splitlines()
        out["setup"] = [" ".join(line.split()) for line in lines if re.search(
            r"\b(?:n_swa|n_ctx|n_ctx_seq|n_seq_max|n_batch|n_ubatch|kv_unified|arch)\s*=\s*\S+\s*$"
            r"|creating\s+(?:non-)?SWA KV cache|using full-size SWA cache"
            r"|cells,\s+\d+ layers,.*seqs\), K \(", line)]
        out["events"] = evidence(data)
        return out["events"]

    extra = FLAGS + (("--swa-full",) if arm != "original" else ())
    with (patch.dict(os.environ, env, clear=True), patch.object(local, "runtime", return_value=binary),
          patch.object(subprocess, "Popen", capture_command), patch.object(local, "trace_evidence", capture_evidence),
          local.running(model, "cpu", 3, 2048, mask="0x15", batch_threads=3, batch_mask="0x15",
                        bench=True, weights="mapped", record_ids=True, ubatch_size=256, extra=extra) as client):
        audit.need(client.binary == binary and os.path.samefile(binary, f"/proc/{client.pid}/exe"),
                   "Wrong running executable")
        slots = client.json("/slots")
        out["slots"] = [pick(s, "n_ctx is_processing speculative llmcpu_prefix_block") for s in slots]
        out["config"] = dict(weights=client.weights, batch=client.batch, ubatch=client.ubatch_size,
                             checkpoints_disabled=client.checkpoints_disabled)
        meta = report["meta"]
        pieces, prompts = tokenize(client, staff, meta["boundary"])
        report.setdefault("tokenization", pieces)
        out["tokenization_sha256"] = audit.digest(pieces)
        for i, prompt in enumerate(prompts):
            row = request(client, prompt, arm == "reuse" and i > 0, meta["steps"])
            out["rows"].append(row)
            print(arm, i, len(prompt), row["counts"], row["text_sha256"][:12], flush=True)
        out["affinity"] = affinity(client.pid)


def collect(args, report):
    global local
    repo = args.repo.resolve(strict=True)
    binary = args.server.resolve(strict=True)
    staff = repo / audit.FIXTURE
    audit.check_sources(repo)
    sys.path.insert(0, str(repo / "scripts"))
    import local
    import weight_cache
    for module in (local, weight_cache):
        audit.need(Path(module.__file__).resolve().parent == repo / "scripts", "Wrong runtime module")
    model = local.resolve_model("gpt-oss-20b")
    files = (model, binary)

    def stamp():
        return [weight_cache.identity(p) for p in files]

    original = stamp()
    workers = sorted(os.sched_getaffinity(0))
    audit.need(workers == [0, 2, 4], "Run under taskset -c 0,2,4")
    audit.need([s["bytes"] for s in original] == [audit.BYTES, audit.SERVER_BYTES], "Unexpected artifact sizes")
    with model.open("rb") as source:
        fcntl.flock(source, fcntl.LOCK_EX | fcntl.LOCK_NB)
        audit.need(os.path.samestat(os.fstat(source.fileno()), model.stat()), "Changed GGUF")
        report["meta"] = dict(mode=args.mode, boundary=256 if args.mode == "quick" else 768, steps=args.steps,
                              workers=workers, model=model.name, model_sha256=file_digest(source, "sha256").hexdigest(),
                              model_bytes=original[0]["bytes"], server_sha256=weight_cache.sha256(binary),
                              server_bytes=original[1]["bytes"], source_pin=audit.SOURCE_PIN,
                              staff_sha256=weight_cache.sha256(staff), tools=audit.tools())
        audit.metadata(report["meta"])
        print("Pinned", report["meta"], flush=True)

        def unchanged():
            audit.need(stamp() == original and sorted(os.sched_getaffinity(0)) == workers,
                       "Model, server or affinity changed")
            audit.check_sources(repo)
            audit.need(audit.tools() == report["meta"]["tools"], "Collector changed")

        unchanged()
        for arm in ("original", "full", "reuse"):
            launch(report, arm, binary, model, staff)
            unchanged()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=Path("local-runs/index-check/reuse51"))
    p.add_argument("--server", type=Path, default=Path("build/reuse51/llama-server"))
    p.add_argument("--mode", required=True, choices=("quick", "long"))
    p.add_argument("--steps", type=int, choices=(4, 8, 16), default=4)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--capture-only", action="store_true", help="Record valid differences without stopping a collection queue.")
    args = p.parse_args()
    report = dict(launches=[])
    with args.out.open("xb") as stream:
        try:
            collect(args, report)
            report["result"] = audit.evaluate(report, args.repo.resolve() / audit.FIXTURE)
        except Exception as exc:
            report["invalid"] = f"{type(exc).__name__}: {exc}"
        finally:
            stream.write(json.dumps(report, ensure_ascii=False, allow_nan=False,
                                    separators=(",", ":")).encode() + b"\n")
    if "invalid" in report:
        print("INVALID", report["invalid"], file=sys.stderr)
        return 2
    return audit.check_file(args.out, args.repo.resolve() / audit.FIXTURE, args.capture_only)


if __name__ == "__main__":
    sys.exit(main())
