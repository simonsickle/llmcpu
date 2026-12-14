"""Alternate two warm Qwen4 servers and check each completed answer."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import time
from unittest.mock import patch

import bench_desktop as bench
import bench_rewrite as rewrite
import check_lossless
import local


PLAN = "cpu-op-rms+delta+long+kv+stream8+ahead+router+sigmoid"
ORIGINAL_CASES = ("port-map", "return-visit", "sensors", "bins", "countdown", "squares", "exception")
RECORDS = {"functions": (2, 3), "sections": (3, 4), "catalog": (3, 3), "revision": (2, 2)}
CASES = ORIGINAL_CASES + tuple(RECORDS)


def workload(case):
    # Two pilot inputs, three further ranges and two short controls.
    # The answers stay in the checker. No input includes an output row.
    if case in ("port-map", "return-visit", "squares", "exception"):
        source = rewrite.wide_tasks if case in ("port-map", "return-visit") else rewrite.sequence_tasks
        return next((p, a) for key, p, a in source() if key == case)

    def table(request, source, result, row, separator="\n"):
        return request + "\n\n" + separator.join(map(row, source)), separator.join(map(row, result))

    if case == "functions":
        return table("Continue with functions 7 through 62 inclusive. Each function returns its index plus "
                     "100. Keep one blank line between functions. Output only the new functions, no code fence.",
                     range(1, 7), range(7, 63), lambda i: f"def item_{i:02d}():\n    return {i+100}", "\n\n")
    if case == "sections":
        return table("Append sections 7 through 54 inclusive. Increase each setting by one per section. "
                     "Keep the padding and one blank line between sections. Only the new sections, no fence.",
                     range(1, 7), range(7, 55),
                     lambda i: f"[stage_{i:03d}]\nstart={100+i}\nend={200+i}", "\n\n")
    if case == "catalog":
        return table("Continue the YAML list with IDs 7 through 50 inclusive. The price is three times the "
                     "ID. Return only the new entries with the same indentation, no Markdown or blank lines.",
                     range(1, 7), range(7, 51),
                     lambda i: f"- id: {i}\n  label: item-{i}\n  price: {i*3}")
    if case == "revision":
        return table("Add entries 7 through 46 inclusive, but change entry 21 to read value 900. All "
                     "other entries use twice their number. Return only the new lines with no blank lines.",
                     range(1, 7), range(7, 47),
                     lambda i: f"Entry {i}\nvalue {900 if i==21 else 2*i}")
    if case == "sensors":
        return table("Extend this instrument list from 109 through 180 inclusive. Both the sensor "
                     "number and its channel increase by one. Return only the 72 new lines in the same format.",
                     range(101, 109), range(109, 181), lambda i: f"Sensor {i} uses channel {i+300}.")
    if case == "bins":
        return table("Continue the CSV from bin 7 through 102 inclusive. Increase the shelf position by "
                     "two each time. Keep all leading zeros and return only the 96 new lines without a header.",
                     range(1, 7), range(7, 103), lambda i: f"bin_{i:04d},{200+2*i}")
    if case == "countdown":
        return table("Continue this descending sequence for labels 92 to 21 inclusive. "
                     "Keep both numbers decreasing by one. Return only the 72 new lines.",
                     range(100, 92, -1), range(92, 20, -1), lambda i: f"Label {i}, page {i+100}")
    raise ValueError(f"Unknown workload {case}")


def order(rounds, cases):
    """Reverse both case order and the first server for the same case in the next round."""
    for r in range(rounds):
        for index in (range(len(cases)) if not r % 2 else reversed(range(len(cases)))):
            yield (r+1, cases[index], ("cpu", "cuda") if (r+index) % 2 == 0 else ("cuda", "cpu"))


def answer_matches(result, expected):
    return rewrite.check_lines(result, expected)


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def run(rounds, cases, window, cuda_mtp, steps, cuda_sequence=False):
    name = "qwen4"
    model = local.resolve_model(name)
    clients = {}
    warm = {}
    settings = check_lossless.kernel_env(PLAN)
    rows = []
    with ExitStack() as stack:
        for backend in ("cpu", "cuda"):
            th, mask = local.cpu_options(model, None, None) if backend == "cpu" else (8, None)
            sequence = backend == "cpu" or cuda_sequence
            draft = "extrapolate" if sequence else "mtp" if cuda_mtp else None
            with patch.dict(os.environ, settings if backend == "cpu" else {}):
                c = stack.enter_context(local.running(
                    model, backend, th, 4096, mask=mask, bench=True, draft=draft,
                    draft_tokens=window if sequence else 3,
                    record_ids=sequence, extra=["-lv", "4"]))
            clients[backend] = c
            chat = local.chat(c, [{"role": "user", "content": bench.QUESTION}], 512, display=False, cache=False)
            if chat["finish"] != "stop" or rewrite.normalized(chat["text"]) != "paris":
                raise ValueError(f"Warm-up failed on {backend}")
            warm[backend] = chat["timings"]["predicted_n"]
        for trial, case, engines in order(rounds, cases):
            prompt, expected = workload(case)
            for engine in engines:
                reply = local.chat(clients[engine], [{"role": "user", "content": prompt}], steps,
                                   display=False, cache=False, record_limit=True)
                if reply["timings"].get("cache_n", 0):
                    raise ValueError("Unexpected prompt reuse")
                passed = answer_matches(reply, expected)
                rows.append(dict(engine=engine, case=case, trial=trial, passed=passed,
                                 prompt_sha256=digest(prompt), **reply))
                print(f"{trial} {case} {engine} first {reply['ttft_s']:.3f} end {reply['wall_s']:.3f} "
                      f"{'pass' if passed else 'FAIL'}", flush=True)

    evidence = {}
    for backend, client in clients.items():
        lines = client.evidence
        if backend == "cpu" or cuda_sequence:
            trials = [t for t in rows if t["engine"] == backend]
            rewrite.capture_widths(trials, lines, warm[backend])
            lines = bench.delivered(dict(trials=trials), lines, warm[backend])
        evidence[backend] = lines
    return dict(model=model.name, rounds=rounds, cases=list(cases), steps=steps, window=window,
                cuda_mtp=cuda_mtp, cuda_sequence=cuda_sequence, settings=settings, evidence=evidence, requests=rows,
                batch={k: c.batch for k, c in clients.items()}, weights={k: c.weights for k, c in clients.items()})


def validate(data):
    rounds, cases, window = data["rounds"], data["cases"], data["window"]
    matched = data.get("cuda_sequence", False)
    if (data["model"] != local.MODELS["qwen4"] or rounds < 2 or rounds % 2 or window not in (127, 255, 511)
            or not cases or len(set(cases)) != len(cases) or not set(cases).issubset(CASES)
            or type(matched) is not bool or (matched and data["cuda_mtp"])
            or type(data["cuda_mtp"]) is not bool or not 0 < data["steps"] <= 3072
            or data["settings"] != check_lossless.kernel_env(PLAN)):
        raise ValueError("Invalid model, settings or paired workload")
    cpu, gpu = data["evidence"]["cpu"], data["evidence"]["cuda"]
    bench.evidence("cpu-extrapolate", cpu)
    bench.evidence("cuda", gpu)
    if ("llmcpu sequence drafter" in gpu) != matched:
        raise ValueError("Mismatched CUDA sequence planner")
    for lines in ([cpu, gpu] if matched else [cpu]):
        if "port-map" in cases and lines.count("llmcpu requested range AVX2 80 2") < rounds:
            raise ValueError("Missing port map forecast")
        for case in RECORDS.keys() & set(cases):
            height, stride = RECORDS[case]
            if lines.count(f"llmcpu record span {height} {stride}") < rounds:
                raise ValueError(f"Missing multiline forecast for {case}")

    rows = data["requests"]
    schedule = [(trial, case, backend) for trial, case, pair in order(rounds, cases) for backend in pair]
    if [(t["trial"], t["case"], t["engine"]) for t in rows] != schedule:
        raise ValueError("Missing or reordered trials")
    counts = {}
    largest = 0
    for t in rows:
        case, engine = t["case"], t["engine"]
        prompt, answer = workload(case)
        if t["prompt_sha256"] != digest(prompt) or t["passed"] is not answer_matches(t, answer):
            raise ValueError("Incorrect prompt or answer check")
        tm = t["timings"]
        gap, chunks = t["chunk_gap_max_ms"], t["output_chunks"]
        if (tm.get("cache_n", 0) or not 0 < tm["prompt_n"] <= 4096-data["steps"]
                or counts.setdefault(case, tm["prompt_n"]) != tm["prompt_n"]
                or not 0 < tm["predicted_n"] <= data["steps"]
                or not math.isfinite(tm["predicted_per_second"]) or tm["predicted_per_second"] <= 0
                or not math.isfinite(t["wall_s"]) or not 0 < t["ttft_s"] <= t["wall_s"]
                or (t["visible_s"] is not None and not t["ttft_s"] <= t["visible_s"] <= t["wall_s"])
                or t["finish"] not in ("stop", "length") or type(chunks) is not int or chunks < 1
                or (gap is not None if chunks == 1 else gap is None or
                    not 0 <= gap <= 1000*(t["wall_s"]-t["ttft_s"])+1e-6)):
            raise ValueError("Invalid request counts or timing")
        draft = tm.get("draft_n", 0)
        if not 0 <= tm.get("draft_n_accepted", 0) <= draft:
            raise ValueError("Invalid acceptance counts")
        if engine == "cpu" or matched:
            sizes = t.get("verified_batches")
            if not isinstance(sizes, list) or any(type(n) is not int for n in sizes):
                raise ValueError("Missing verification trace")
            if engine == "cpu":
                largest = max(largest, tm["prompt_n"], *sizes)
            if (not isinstance(t.get("output_sha256"), str)
                    or not re.fullmatch("[0-9a-f]{64}", t["output_sha256"]) or (draft and not sizes)
                    or any(not 2 <= n <= window+1 for n in sizes)):
                raise ValueError(f"Invalid {engine} delivery or verification trace")
        elif not data["cuda_mtp"] and draft:
            raise ValueError("Unexpected CUDA proposals")
    check_lossless.layout_dispatch(PLAN, cpu, prompt=largest)
    if (data["cuda_mtp"] or matched) and not any(t["engine"] == "cuda" and t["timings"].get("draft_n", 0) for t in rows):
        raise ValueError("No CUDA sequence proposals" if matched else "No CUDA MTP proposals")
    return rows


def render(data):
    rows = validate(data)
    rounds = data["rounds"]
    device = "with a three-token MTP draft" if data["cuda_mtp"] else "with ordinary greedy decoding"
    matched = data.get("cuda_sequence", False)
    if matched:
        device = "with the same planner and window using the release CUDA backend in the bundled server"
    tasks = ""
    if set(data["cases"]).intersection(ORIGINAL_CASES):
        tasks += ("The port map and survey repeat the pilot. Sensors, bins and countdown vary the format, length "
                  "and arithmetic. Squares and exception test a shorter calculation and a missing row. ")
    if RECORDS.keys() & set(data["cases"]):
        tasks += ("The multiline set covers Python functions, configuration sections, a catalog and an explicit "
                  "change to one entry. The checker compares text without running generated code. ")
    lines = ["# Paired CPU and RTX 4090 completions on Qwen4", "",
             f"Both servers stay warm. Each case runs {rounds} times per device, with the first device "
             "alternating every round. Only one request runs at a time. Prompt reuse is disabled. "
             f"The CPU can propose up to {data['window']} tokens from the prompt or previously generated text. "
             f"Qwen4 checks every proposal. The RTX 4090 runs {device}. Both use the same Q4_K_M files.", "",
             tasks + "The checker requires all expected lines and a natural stop, allowing one outer code fence. "
             "A failed answer "
             "still contributes its timing. Only pairs with two correct answers count toward wins and ratios.", "",
             "| Task | Correct CPU | Correct CUDA | Identical text | CPU wins / valid pairs | Median CUDA time ÷ CPU time |",
             "|---|---:|---:|---:|---:|---:|"]
    if matched:
        lines[-2] += " Identical token IDs |"
        lines[-1] += "---:|"
    latency = []
    for case in data["cases"]:
        cpu, cuda = ([t for t in rows if t["case"] == case and t["engine"] == engine]
                     for engine in ("cpu", "cuda"))
        pairs = list(zip(cpu, cuda, strict=True))
        same = sum((a["text"], a["finish"]) == (b["text"], b["finish"]) for a, b in pairs)
        ratios = [b["wall_s"]/a["wall_s"] for a, b in pairs if a["passed"] and b["passed"]]
        wins = sum(x > 1 for x in ratios)
        ratio = f"{statistics.median(ratios):.3f}×" if ratios else "—"
        lines.append(f"| {case} | {sum(t['passed'] for t in cpu)}/{rounds} | "
                     f"{sum(t['passed'] for t in cuda)}/{rounds} | {same}/{rounds} | {wins}/{len(ratios)} | {ratio} |")
        if matched:
            identical = sum(a["output_sha256"] == b["output_sha256"] for a, b in pairs)
            lines[-1] += f" {identical}/{rounds} |"
        for group, label in ((cpu, "CPU"), (cuda, "CUDA")):
            def median(field, scale=1):
                values = [t[field] for t in group]
                return "—" if None in values else f"{scale*statistics.median(values):.1f}"
            tm = [t["timings"] for t in group]
            end = statistics.median(t["wall_s"] for t in group)
            offers = sum(t.get("draft_n", 0) for t in tm)
            accepted = sum(t.get("draft_n_accepted", 0) for t in tm)
            count = f"{accepted}/{offers}" if offers else "—"
            latency.append(f"| {case} | {label} | {tm[0]['prompt_n']} → "
                           f"{statistics.median(t['predicted_n'] for t in tm):g} | "
                           f"{median('ttft_s',1000)} | {median('visible_s',1000)} | "
                           f"{median('chunk_gap_max_ms')} | "
                           f"{statistics.median(t['predicted_per_second'] for t in tm):.2f} | {end:.3f} | {count} |")
    lines += ["", "## Time to the answer", "",
              "These are medians per device. First counts the first content or reasoning chunk. "
              "Visible counts the first nonblank answer. Gap is the longest pause between streamed chunks. "
              "Accepted and offered counts cover all requests. The paired ratio above can differ from the "
              "ratio of these medians.", "",
              "| Task | Device | Tokens in → out | First ms | Visible ms | Gap ms | Decode tokens/s | End s | Accepted / offered |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|", *latency]
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases", nargs="+", choices=CASES, default=ORIGINAL_CASES)
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--window", type=int, choices=(127, 255, 511), default=511)
    p.add_argument("--steps", type=int, default=1536)
    reference = p.add_mutually_exclusive_group()
    reference.add_argument("--cuda-mtp", action="store_true")
    reference.add_argument("--cuda-sequence", action="store_true",
                           help="Run the same sequence planner with the b13171 Windows CUDA backend")
    p.add_argument("--out", type=Path, default=local.ROOT / "local-runs" / time.strftime("paired-%Y%m%d-%H%M%S.json"))
    p.add_argument("--report", type=Path, help="Validate a saved --out file and write a Markdown report")
    args = p.parse_args()
    if args.report:
        args.report.write_text(render(json.loads(args.out.read_text(encoding="utf-8"))),
                               encoding="utf-8", newline="\n")
        return
    if len(set(args.cases)) != len(args.cases) or args.rounds < 2 or args.rounds % 2 or not 0 < args.steps <= 3072:
        p.error("Use distinct cases, a positive even number of rounds and 1–3072 output steps.")
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    data = run(args.rounds, args.cases, args.window, args.cuda_mtp, args.steps, args.cuda_sequence)
    with args.out.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
    print(render(data))


if __name__ == "__main__":
    main()
