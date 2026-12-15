"""Capture the full vocabulary before each step of an eight-request CPU window."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

from proof import ARMS, CONFIG, HERE, MODELS, SERVER, STUDY, audit, checksum, documents, need
from proof import metadata, summarize, validate


def load_driver(repo):
    # Use the measured request and score parser, avoiding an import collision
    # with this launcher. Each request uses raw tokens and a fixed output limit.
    for name, expected in CONFIG["helper_sha256"].items():
        need(checksum((repo / name).read_bytes()) == expected, "Wrong helper " + name)
    if (repo / "questions.py").is_file():
        need(checksum((repo / "questions.py").read_bytes()) == CONFIG["questions_sha256"], "Wrong fixture")
    sys.path.insert(0, str(repo / "scripts"))
    import batch_prompts
    import local
    import weight_cache
    need(Path(batch_prompts.__file__).resolve() == (repo / "scripts/batch_prompts.py").resolve(),
         "Unexpected client module")
    spec = importlib.util.spec_from_file_location("prefix_requests", STUDY / "run.py")
    requests = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(requests)
    requests.local = local
    return requests, batch_prompts, local, weight_cache


def launch(args, arm, model, driver, batch, local):
    env = {k:v for k,v in os.environ.items() if not k.startswith(("LLMCPU_", "GGML_", "LLAMA_"))}
    blocks = arm != "fresh"
    env["LLMCPU_TEST_SLOT_LOGITS"] = "1"
    if blocks:
        env["LLMCPU_PREFIX_BLOCKS"] = "1"
    with (patch.dict(os.environ, env, clear=True), patch.object(local, "runtime", return_value=args.binary),
          local.running(model, "cpu", 3, 2048, mask="0x15", batch_mask="0x15", batch_threads=3,
                        bench=True, weights="mapped", record_ids=True, ubatch_size=256,
                        extra=("--slots","--no-kv-unified","--no-log-prefix","--no-log-timestamps")) as client):
        batch.verify_pool(client, 1, 2048, model, prefix=blocks)
        need(client.binary == args.binary and client.weights == "mapped" and client.checkpoints_disabled
             and client.ubatch_size == 256 and
             client.json("/slots")[0].get("llmcpu_prefix_block") == (256 if blocks else None),
             "Server configuration changed")
        items = [batch.Request(i+1, name, text, 8) for i,(name,text) in enumerate(documents())]
        prompts = [batch.prompt_ids(client, item, 2048, raw=True) for item in items]
        order = (batch.prefix_order([p.copy() for p in prompts]) if arm == "window"
                 else list(range(len(prompts))))
        need(sorted(order) == list(range(8)) and order[0] == 0 and order[-1] == 7, "Bad execution order")
        rows = []
        events = local.events
        for rank, index in enumerate(order):
            parts = []

            def capture(*a, **kw):
                for at, item in events(*a, **kw):
                    parts.append(item["content"])
                    yield at, item

            with patch.object(local, "events", capture):
                row = driver.request(client, items[index].key, prompts[index], 8, blocks and rank > 0)
            row.update(original=index, text="".join(parts))
            for key in ("wall_s", "ttft_s", "prompt_ms", "predicted_ms"):
                del row[key]
            rows.append(row)
    lines = client.evidence
    driver.check_trace(args, "blocks" if blocks else "fresh", rows, lines)
    tags = ("llmcpu slots ", "llmcpu prefix blocks ", "llmcpu delivered ")
    trace = [s for s in lines if s.startswith(tags)]
    markers = sorted({s for s in lines if s.startswith("llmcpu ") and not s.startswith(tags)})
    return dict(order=order, rows=rows, trace=trace, events=markers)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("alias", choices=MODELS)
    p.add_argument("--repo", type=Path, required=True, help="Checkout containing the client to exercise")
    p.add_argument("--binary", type=Path, required=True)
    p.add_argument("--binary-sha", default=SERVER, help="Expected digest for a separate replay build")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.scores, args.steps = True, 8
    args.repo = args.repo.resolve(strict=True)
    args.binary = args.binary.resolve(strict=True)
    need(not args.out.exists() and args.out.parent.is_dir(), "Expected a new report filename")
    driver, batch, local, weights = load_driver(args.repo)
    model = local.resolve_model(args.alias)
    source = args.repo / "scripts/batch_prompts.py"
    targets = [model, args.binary, source, HERE/"questions.py"]
    snapshot = lambda: [weights.identity(f) for f in targets]
    before = snapshot()
    cpu = lambda: sorted(os.sched_getaffinity(0))
    need(cpu() == [0, 2, 4], "Launch with taskset -c 0,2,4")
    need(model.stat().st_size == MODELS[args.alias]["bytes"] and
         weights.sha256(model) == MODELS[args.alias]["sha256"], "Wrong GGUF")
    need(weights.sha256(args.binary) == args.binary_sha, "Wrong server binary")
    client_sha = checksum(source.read_bytes())
    doc = dict(meta=metadata(args.alias, args.binary_sha, client_sha), runs={})
    for arm in ARMS:
        data = launch(args, arm, model, driver, batch, local)
        need(before == snapshot() and cpu() == [0, 2, 4], "Input or affinity changed")
        doc["runs"][arm] = data
        print(arm, "order", data["order"], "cached", sum(r["cache_n"] for r in data["rows"]), flush=True)
    summary = validate(doc, args.binary_sha, client_sha, planner=batch.prefix_order)
    print(summarize(summary), flush=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(doc, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
