"""Validate and summarize process launches, document reuse and answer checks."""
import argparse
import json
from pathlib import Path
import re
from statistics import median

from bench_answers import examples, normalized
from bench_desktop import evidence
from bench_switch import LAYERS, gpu_weights, validate_run
from local import MODELS


def startup(path):
    rows = {}
    names = {file: alias for alias, file in MODELS.items()}
    for line in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        evidence(r["engine"], r["evidence"])
        chat = r["chat"]
        if (chat["finish"] != "stop" or normalized(chat["text"]) != "paris" or
                chat["timings"].get("cache_n", 0) or
                not 0 < r["ready_s"] <= r["first_s"] <= r["visible_s"] <= r["finished_s"]):
            raise ValueError(f"Bad startup sample in {path}")
        key = (names[r["model"]], r["engine"], r.get("fresh_gguf", False), r["fresh_pack"])
        rows.setdefault(key, []).append(r)
    lines = ["| Model | Engine | Fresh copies | Runs | Ready s | First s | Visible s | End s | Min–max s | Final RAM GiB |",
             "|---|---|---|---:|---:|---:|---:|---:|---|---:|"]
    for (model, engine, gguf, packed), trials in rows.items():
        if sorted(t["trial"] for t in trials) != list(range(1, len(trials)+1)):
            raise ValueError("Missing or duplicate startup trial")
        copies = " + ".join(name for name, new in (("GGUF", gguf), ("pack", packed)) if new) or "none"
        ends = [t["finished_s"] for t in trials]
        working = [t["finished_mib"] for t in trials if t.get("finished_mib")]
        ram = f"{median(working)/1024:.2f}" if working else "—"
        medians = " | ".join(f"{median(t[field] for t in trials):.3f}"
                             for field in ("ready_s", "first_s", "visible_s", "finished_s"))
        lines.append(f"| {model} | {engine} | {copies} | {len(trials)} | {medians} | "
                     f"{min(ends):.3f}–{max(ends):.3f} | {ram} |")
    return lines


def commands(path):
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        evidence(r["engine"], r["evidence"])
        chat = r["chat"]
        if (chat["finish"] != "stop" or normalized(chat["text"]) != "paris" or
                chat["timings"].get("cache_n", 0) or r["model"] not in MODELS or
                not 0 < r["setup_s"] <= r["visible_s"] <= r["answer_s"] <= r["exit_s"]):
            raise ValueError("Inconsistent command measurement")
        rows.setdefault((r["model"], r["engine"]), []).append(r)
    lines = ["## Full command from an open shell", "",
             "These separate launches time the Python interpreter, model discovery, server startup, "
             "chat and process shutdown from the parent process. The answer ends at the last nonblank "
             "byte of the correct city on standard output. Exit also includes the stop signal and cleanup. "
             "Each row reports medians. File caching stays under OS control.", "",
             "| Model | Engine | Trials | First text s | Complete text s | Exit s |",
             "|---|---|---:|---:|---:|---:|"]
    for (model, engine), trials in sorted(rows.items()):
        if sorted(t["trial"] for t in trials) != list(range(1, len(trials)+1)):
            raise ValueError("Missing or duplicate command trial")
        values = " | ".join(f"{median(t[field] for t in trials):.3f}"
                            for field in ("visible_s", "answer_s", "exit_s"))
        lines.append(f"| {model} | {engine} | {len(trials)} | {values} |")
    return lines


def document(path):
    r = json.loads(path.read_text(encoding="utf-8"))
    groups = {False: {}, True: {}}
    for t in r["trials"]:
        evidence(r["engine"], t["evidence"])
        a = t["result"]
        used = a["timings"].get("cache_n", 0)
        if (bool(used) != t["reuse"] or used > r["preparation"]["tokens"] or
                t["inputs"] != used + a["timings"]["prompt_n"] or
                t["passed"] != (a["finish"] == "stop" and normalized(a["text"]) == normalized(t["expected"])) or
                not 0 < t["ready_s"] <= t["start_to_first_s"] <= t["start_to_visible_s"] <= t["start_to_finish_s"]):
            raise ValueError(f"Invalid document trial in {path}")
        if t["reuse"] and not t["checkpoint"]["restored"]:
            raise ValueError("Expected a restored checkpoint")
        group = groups[t["reuse"]]
        if t["trial"] in group:
            raise ValueError("Duplicate document trial")
        group[t["trial"]] = t
    direct, cached = groups.values()
    if not direct or direct.keys() != cached.keys():
        raise ValueError("Document trials are not paired")
    for i, a in direct.items():
        b = cached[i]
        if any(a[k] != b[k] for k in ("inputs", "question", "expected")):
            raise ValueError("Reference document prompts differ")
    prep = r["preparation"]
    rows = []
    for mode, trials in (("direct", direct.values()), ("restore", cached.values())):
        passed = sum(t["passed"] for t in trials)
        medians = " | ".join(f"{median(t[k] for t in trials):.3f}" for k in
                             ("start_to_first_s", "start_to_visible_s", "start_to_finish_s"))
        reused = min(t["result"]["timings"].get("cache_n", 0) for t in trials)
        cost = f"{prep['start_to_finish_s']:.3f}" if mode == "restore" else "—"
        size = f"{prep['bytes']/2**20:.1f}" if mode == "restore" else "—"
        rows.append(f"| {path.stem} | {mode} | {cost} | {size} | {reused} | {medians} | {passed}/{len(trials)} |")
    return rows


def correct_value(key, result, expected):
    """Accept the final integer list inside a fenced Markdown block separately."""
    if result["finish"] != "stop":
        return False
    if normalized(result["text"]) == normalized(expected):
        return True
    if key not in ("code", "long_sort"):
        return False
    final = re.search(r"\[[-0-9,\s]+\]\s*(?:[\x60]{3})?\s*$", result["text"])
    return bool(final and normalized(final[0].strip().rstrip("\x60")) == normalized(expected))


def answers(path):
    r = json.loads(path.read_text(encoding="utf-8"))
    evidence(r["engine"], r["evidence"])
    expected = {k: a for k, _, a in examples() if not r.get("structured") or k in ("code", "long_sort")}
    if [t["case"] for t in r["trials"]] != list(expected):
        raise ValueError(f"Incomplete answer cases in {path}")
    passed = values = 0
    times = []
    for t in r["trials"]:
        key = t["case"]
        ok = t["finish"] == "stop" and normalized(t["text"]) == normalized(expected[key])
        if t["passed"] != ok or t["expected"] != expected[key] or t.get("timings", {}).get("cache_n", 0):
            raise ValueError(f"Incorrect grading in {path}")
        passed += ok
        values += correct_value(key, t, expected[key])
        times.append(f"{t['wall_s']:.2f}" + ("" if ok else " ×"))
    return f"| {path.stem} | {passed}/{len(expected)} | {values}/{len(expected)} | " + " | ".join(times) + " |"


def cumulative(paths, keys):
    rows = []
    for path in paths:
        run = json.loads(path.read_text(encoding="utf-8"))
        if run.get("answer_only") or not all("elapsed_s" in t for t in run["trials"]):
            continue
        previous = run["setup_s"]
        values = []
        for t in run["trials"]:
            if t["elapsed_s"] < previous + t["wall_s"] - 1e-6:
                raise ValueError(f"Inconsistent cumulative duration for {path.stem}")
            previous = t["elapsed_s"]
            values.append(f"{previous:.2f}" + ("" if correct_value(t["case"], t, t["expected"]) else " ×"))
        rows.append(f"| {path.stem} | " + " | ".join(values) + " |")
    if not rows:
        return []
    return ["### Elapsed time across seven questions", "",
            "Every value includes the initial server launch and all questions through the indicated column. "
            "Each run keeps one model loaded and starts each question with an empty prompt cache. "
            "A × marks an incorrect or incomplete answer for the question in that column.", "",
            "| Run | " + " | ".join(keys) + " |", "|---|" + "---:|"*len(keys), *rows, ""]


def switching(folder):
    files = sorted((folder / "switch").glob("*.json"))
    if not files:
        return []
    lines = ["## Rotating among three models", "",
             "Nine short questions rotate through Qwen4, Inkling 2 and Qwen3.8. Each model answers the "
             "same three questions once. Each request starts with an empty prompt cache. CPU keeps all three "
             "servers open in RAM. CUDA loads one full model per turn and releases it before the next. "
             "Split keeps all three open with 9, 14 and 20 layers on the GPU respectively. "
             "Experts uses the GPU for dense layers and keeps all routed experts on the CPU. "
             "Dense uses CUDA for Qwen3.8 and the optimized CPU for both sparse models. "
             "These are selected allocations on the 24 GiB card.", "",
             "Setup is paid once for configurations that keep all three loaded. Turn times include any per-turn model "
             "switch and are medians. Total covers all nine answers including setup, excluding final teardown. "
             "This workload measures switching costs. A single warm model has different performance.", "",
             "| Policy | Loads | Setup s | First s | Visible s | End per turn s | Total s | Correct |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for path in files:
        r = json.loads(path.read_text(encoding="utf-8"))
        validate_run(r)
        values = [median(t[key] for t in r["trials"]) for key in ("first_s", "visible_s", "end_s")]
        times = " | ".join(f"{v:.3f}" for v in values)
        passed = sum(t["passed"] for t in r["trials"])
        lines.append(f"| {r['mode']} | {len(r['sessions'])} | {r['setup_s']:.3f} | {times} | "
                     f"{r['total_s']:.3f} | {passed}/9 |")
    rows = []
    for path in files:
        r = json.loads(path.read_text(encoding="utf-8"))
        resident = r.get("resident_mib", {})
        if resident and all(x is not None for x in resident.values()):
            values = " | ".join(f"{resident[name]/1024:.2f}" for name in LAYERS)
            launch = "parallel" if r["parallel_start"] else "serial"
            rows.append(f"| {r['mode']} | {launch} | {values} | {sum(resident.values())/1024:.2f} | "
                        f"{gpu_weights(r['sessions'])/1024:.2f} |")
    if rows:
        lines += ["", "The following resident sets were sampled after the ninth answer while all three servers "
                  "were running. Shared pages may be counted more than once. The VRAM column adds the model "
                  "buffers reported by the CUDA loader. It excludes KV state, scratch and display use.", "",
                  "| Policy | Startup | Qwen4 GiB | Inkling GiB | Qwen3.8 GiB | Sum GiB | Model VRAM GiB |",
                  "|---|---|---:|---:|---:|---:|---:|", *rows]
    return lines + [""]


def render(folder):
    lines = ["# Time to a completed answer", "",
             "Every startup trial launches a fresh process and requires a correct Paris answer with natural stopping. "
             "Times are medians from launch. First includes any streamed reasoning. Visible waits for nonblank "
             "answer text. Final RAM is the process working set including shared mappings, excluding GPU VRAM.", ""]
    if (folder / "command.jsonl").is_file():
        lines += commands(folder / "command.jsonl") + [""]
    for file, heading in (("startup.jsonl", "Normal OS caching"), ("storage.jsonl", "Fresh files")):
        if (folder / file).is_file():
            lines += [f"## {heading}", ""]
            if file == "storage.jsonl":
                lines += ["The private-copy comparison was made earlier in development, before the final "
                          "CPU kernels and one-shot checkpoint policy. Each row is one first access with a "
                          "new set of files. Compare CPU and CUDA within this table.", ""]
            lines += startup(folder / file) + [""]
    if (folder / "stream-direct.jsonl").is_file():
        lines += ["## Direct GGUF expert reads", "",
                  "Each model uses a fresh private copy of the original GGUF with no prepared CPU pack. "
                  "The runtime requests selected expert ranges from the file after routing. "
                  "The original layout can use different matrix kernels.", ""]
        lines += startup(folder / "stream-direct.jsonl") + [""]
    if (folder / "pack-only.jsonl").is_file():
        lines += ["## Private packs only", "",
                  "These exploratory tests predate the final compute kernels. Each run reads a new private pack "
                  "while the original GGUF can stay warm. Compare I/O policies within this table.", ""]
        lines += startup(folder / "pack-only.jsonl") + [""]
    lines += ["Fresh-file trials use separate unbuffered copies made before timing. They isolate first access "
              "without flushing drive caches. They do not simulate a reboot.", "",
              "## Independent questions about a reference", "",
              "Every question starts a fresh server. Preparation includes launch, prefix evaluation, storage and "
              "hashing. Restored times include launch and verification, with preparation paid once separately. "
              "Reused is the minimum observed prefix length in tokens. All reported times are medians.", "",
              "| Run | Mode | Prepare s | Size MiB | Reused | First s | Visible s | End s | Correct |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for path in sorted((folder / "document").glob("*.json")):
        lines += document(path)
    lines += [""] + switching(folder) + ["## Natural stopping and answer checks", "",
              "One request per task. Times in seconds run from sending the question through the end of the stream. "
              "The first question can incur first-touch costs. A × marks failure of the strict answer check, "
              "which ignores whitespace, case and trailing periods. The value column additionally accepts a correct "
              "final integer list after an explanation or inside a Markdown fence. These small regression tests "
              "cover only the tasks shown.", ""]
    for structured in (False, True):
        keys = [k for k, _, _ in examples() if not structured or k in ("code", "long_sort")]
        paths = [p for p in sorted((folder / "answers").glob("*.json")) if p.stem.endswith("-structured") == structured]
        if not paths:
            continue
        if structured:
            lines += ["### Constrained integer arrays", "",
                      "The optional schema allows an array of integers of any length. It supplies no answers.", ""]
        lines += ["| Run | Strict | Value | " + " | ".join(keys) + " |", "|---|" + "---:|"*(len(keys)+2)]
        lines += [answers(path) for path in paths] + [""]
        if not structured:
            lines += cumulative(paths, keys)
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = render(args.folder)
    if args.out:
        args.out.write_text(report, encoding="utf-8")
    else:
        print(report)
