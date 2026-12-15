"""Replay the archived Q8 vocabulary experiment without a model or a server."""
import argparse
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import run
from run import HERE, digest, load, need, same

BINARY = "ad049a97fe1064caf5943ca0e45ca460010a465b72a1b34d986c9e87bc49dab6"
RAW = HERE / "raw"


def previous(model, root):
    pin = load(HERE / "prior.json")[model]
    name = "q8single62-" + model + "-time.json"
    path = root / name
    need(pin["receipt"] == name and digest(path) == pin["sha256"], "Wrong previous study")
    earlier = load(path)
    need(earlier["settings"]["model"] == model and earlier["settings"]["model_sha256"] == pin["gguf"]
         and earlier["settings"]["width"] == pin["width"] and earlier["input"]["prefix"] == pin["prefix"],
         "Different model, input or vocabulary")
    for row in earlier["records"]:
        need(same(pin["scores"], row["scores"]) and same(pin["top"], row["top"]), "Earlier scores changed")


def capture(path, model, proof):
    doc = run.verify(load(path), proof)
    need(doc["settings"]["model"] == model and doc["settings"]["check"] is (proof is None), "Wrong label")
    need(doc["build"]["binary"] == {"replica": BINARY}, "Wrong measured executable")
    for name, fingerprint in doc["build"]["guards"].items():
        need(digest(HERE / "build" / name) == fingerprint, "Changed guard " + name)
    output = StringIO()
    with redirect_stdout(output):
        run.show(doc)
    need(output.getvalue().encode() == path.with_suffix(".log").read_bytes(), "Console mismatch")
    return doc


def results(prior, require_times=False):
    page = ["# Vocabulary scheduling with 24 singleton steps", "",
            "[Protocol](README.md) · [Earlier eight-step comparison](../activation-reuse/summary.md)", "",
            "Three pinned workers shared one mapped model. The scheduler issued tickets for up to "
            "128 rows in A and 512 rows in B. The dot products and activation packing stayed the same.", "",
            "| Model | A tickets per step | B tickets per step | FP32 scores checked with b13171 |",
            "| --- | ---: | ---: | ---: |"]
    seen = set()
    timings = {}
    for model in (run.QWEN, run.OSS):
        previous(model, prior)
        base = "q8replica63-" + model
        proof = RAW / (base + "-check.json")
        data = capture(proof, model, None)
        seen.update([proof, proof.with_suffix(".log")])
        width = data["settings"]["width"]
        counts = [run.count_tickets(width, a) for a in (0, 1)]
        page.append(f"| [{model}](raw/{proof.name}) | {counts[0]:,} | {counts[1]:,} | "
                    f"{data['upstream']['fp32']:,} |")
        timed = RAW / (base + "-time.json")
        if timed.is_file():
            timings[model] = capture(timed, model, proof)
            seen.update([timed, timed.with_suffix(".log")])
    need(seen == set(RAW.iterdir()), "Unexpected capture inventory")
    need(not require_times or len(timings) == 2, "Incomplete timing set")
    page.extend(["", "Each proof compared four instrumented trials to the original dispatch. "
                 "All five trajectories agreed on 25 full-vocabulary rows, including the last prompt row. "
                 "The b13171 replay compared the 24 singleton outputs. The earlier study supplies "
                 "an independent check of the first nine rows.", ""])
    if not timings:
        page.append("These checks establish score agreement. Fewer tickets alone do not establish a speedup.")
    else:
        page.extend(["## Paired time per single-token call", "",
                     "For each trajectory, divide its total wall time by 24. The table shows the median "
                     "of these per-step means for each schedule and separate medians of within-pair ratios. "
                     "A/B above one favors B. Each order column includes six pairs. "
                     "Full console logs preserve the per-pair wall and process CPU ratios.", "",
                     "| Model | A ms/step | B ms/step | A/B | B wins | A first | B first | Combined A/B | Ranked 3–10 |",
                     "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for model, doc in timings.items():
            r = doc["summary"]["wall_ns"]
            lo, hi = r["ranks_3_10"]
            name = "q8replica63-" + model + "-time"
            page.append(f"| [{model}](raw/{name}.json) | {r['a_ms']:.2f} | {r['b_ms']:.2f} | "
                        f"{r['median']:.4f}× | [{r['wins']}/12](raw/{name}.log) | {r['a_first']:.4f}× | "
                        f"{r['b_first']:.4f}× | {r['total']:.4f}× | {lo:.4f}–{hi:.4f} |")
        page.extend(["", "The clocks exclude prefill, setup, sampling and score verification. "
                     "The repeated trajectories share a process and one history per model. "
                     "This limits conclusions about other prompts, longer contexts and other CPUs."])
    return "\n".join(page) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, default=HERE.parent / "activation-reuse/raw")
    parser.add_argument("--complete", action="store_true", help="Require 12 timed pairs on each model")
    parser.add_argument("--print", action="store_true", help="Emit the recomputed table on stdout")
    args = parser.parse_args()
    summary = results(args.previous, args.complete)
    if args.print:
        print(summary, end="")
    else:
        need(summary.encode() == (HERE / "summary.md").read_bytes(), "Changed summary")
        print("Verified model outputs, ticket schedules, proof links, transcripts and summary.")
