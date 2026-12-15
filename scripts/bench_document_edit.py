"""Compare warm Qwen4 survey edits with a fresh prompt and a restored document."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import statistics
import tempfile
import time

import bench_desktop as bench
import bench_rewrite as rewrite
import local


def run(folder, rounds, cuda, cuda_sequence=False):
    model = local.resolve_model("qwen4")
    case, prompt, expected = next(rewrite.wide_tasks())
    question, document = prompt.split("\n\n", 1)
    messages = local.user_turn([], question, document)
    threads, mask = local.cpu_options(model, None, None)
    proposals = {"lookup", "cuda"} if cuda_sequence else {"lookup"}
    cuda = cuda or cuda_sequence

    def launch(engine):
        cpu = engine != "cuda"
        # The document lookup path keeps only the final prefix state.
        # Use that same rollback policy on both direct controls.
        flags = ["-lv", "4"]
        if engine not in proposals:
            flags += ["--ctx-checkpoints", "0"]
        return local.running(model, "cpu" if cpu else "cuda", threads if cpu else 8, 4096,
                             mask=mask if cpu else None, tuned_ops=cpu, prefix_dir=folder,
                             draft="extrapolate" if engine in proposals else None,
                             draft_tokens=511, record_ids=cpu or cuda_sequence, extra=flags)

    def warm(client):
        result = local.chat(client, local.user_turn([], bench.QUESTION), 512,
                            display=False, cache=False)
        if result["finish"] != "stop" or rewrite.normalized(result["text"]) != "paris":
            raise ValueError("Warm-up failed")
        return result["timings"]["predicted_n"]

    def measure(client, engine, trial, reuse):
        start = time.perf_counter()
        checkpoint = local.prepare_document(client, model, document, display=False) if reuse else None
        reply = local.chat(client, messages, 1024, display=False, cache=reuse)
        elapsed = time.perf_counter() - start
        timing = reply["timings"]
        cached = timing.get("cache_n", 0)
        if reuse:
            if not checkpoint["restored"] or not cached or cached != checkpoint["tokens"]:
                raise ValueError(f"Expected checkpoint reuse, got {cached} cached tokens")
        elif cached:
            raise ValueError("Unexpected cached tokens in fresh run")
        if not rewrite.check_lines(reply, expected):
            raise ValueError(f"Incorrect {engine} edit in trial {trial}")
        if engine in proposals and not timing.get("draft_n_accepted"):
            raise ValueError("No verified proposals were used")
        if engine not in proposals and timing.get("draft_n"):
            raise ValueError("Unexpected proposals in direct control")
        print(f"{engine} {trial} reused {cached} tokens, {elapsed:.3f}s including restore, "
              f"{timing['predicted_per_second']:.2f} tok/s", flush=True)
        return dict(case=case, engine=engine, trial=trial, reuse=reuse, checkpoint=checkpoint,
                    elapsed_s=elapsed, inputs=cached+timing["prompt_n"], **reply)

    # One slow direct decode supplies the complete reference token stream.
    with launch("direct") as control:
        skip = warm(control)
        reference = measure(control, "direct", 0, False)
    direct_trace = bench.delivered(dict(trials=[reference]), control.evidence, skip)
    bench.evidence("cpu", direct_trace)
    clients, warmup, prepared, rows = {}, {}, {}, []
    engines = ["lookup", "cuda"] if cuda else ["lookup"]
    for engine in engines:
        with launch(engine) as client:
            prepared[engine] = local.prepare_document(client, model, document, display=False)
            if prepared[engine]["restored"]:
                raise ValueError("Expected a new document checkpoint")
    with ExitStack() as stack:
        for engine in engines:
            clients[engine] = stack.enter_context(launch(engine))
            warmup[engine] = warm(clients[engine])
        for trial in range(1, rounds+1):
            # Alternate device and cache order. Each restore reloads the
            # document alone, never a previously evaluated question or answer.
            for reuse in ((False, True) if trial % 2 else (True, False)):
                for engine in (engines if trial % 2 else reversed(engines)):
                    row = measure(clients[engine], engine, trial, reuse)
                    if (row["inputs"], row["text"], row["finish"]) != (
                            reference["inputs"], reference["text"], reference["finish"]):
                        raise ValueError("Mismatched input length, answer or finish reason")
                    rows.append(row)
    evidence = dict(direct=direct_trace)
    for engine in engines:
        trace = clients[engine].evidence
        if engine in proposals:
            measured = [r for r in rows if r["engine"] == engine]
            rewrite.capture_widths(measured, trace, warmup[engine])
            trace = bench.delivered(dict(trials=measured), trace, warmup[engine])
            if any(r["output_sha256"] != reference["output_sha256"] for r in measured):
                raise ValueError(f"{engine} proposal or checkpoint changed delivered tokens")
        bench.evidence("cpu-extrapolate" if engine == "lookup" else "cuda", trace)
        if engine == "cuda" and ("llmcpu sequence drafter" in trace) != cuda_sequence:
            raise ValueError("CUDA planner does not match the requested control")
        evidence[engine] = trace
    for engine in engines:
        for reuse in (False, True):
            times = [r["elapsed_s"] for r in rows if r["engine"] == engine and r["reuse"] == reuse]
            print(f"{engine} reuse={reuse} median {statistics.median(times):.3f}s")
    return dict(model=model.name, settings={k: v.settings for k, v in clients.items()},
                preparation=prepared, reference=reference, trials=rows, evidence=evidence,
                control_settings=control.settings, rounds=rounds, cuda_sequence=cuda_sequence)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=2)
    device = parser.add_mutually_exclusive_group()
    device.add_argument("--cuda", action="store_true", help="Also time ordinary CUDA on the same prompts")
    device.add_argument("--cuda-sequence", action="store_true", help="Use the same proposal method on CUDA and CPU")
    parser.add_argument("--out", type=Path, default=local.ROOT / "local-runs" /
                        time.strftime("document-edit-%Y%m%d-%H%M%S.json"))
    args = parser.parse_args()
    if args.rounds < 1 or args.out.exists():
        parser.error("Use positive rounds and a new output path.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent, prefix="edit-") as tmp:
        result = run(tmp, args.rounds, args.cuda, args.cuda_sequence)
    with args.out.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2)
        output.write("\n")
