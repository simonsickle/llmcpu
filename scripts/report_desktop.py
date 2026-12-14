"""Validate benchmark evidence and render comparable end-to-end latency tables."""
import argparse
import json
from pathlib import Path
import re

from bench_desktop import LOOKUP_MIN, pause_mode, EXPERT_ENGINES, QUAD_SCREENS, QUESTION, PACKED, RECENT_SCREENS, SCREENS, SPLICE_SCREENS, PROPOSALS, SPANS, TARGET_SCANS, evidence as check_backend, operator_description, operator_evidence, summary
from local import MODELS
from weight_cache import PREPARED


def allocations(runs):
    lines = ["| Engine | CUDA model MiB | Requested expert cache MiB | Allocated MiB | CPU share of misses |",
             "|---|---:|---:|---:|---:|"]
    requested = set()
    for record, _ in runs:
        engine = record["engine"]
        if not engine.startswith("cuda"):
            continue
        data = "\n".join(record["evidence"])
        weights = sum(map(float, re.findall(r"CUDA\d+\s+model buffer size\s*=\s*([\d.]+) MiB", data)))
        if weights <= 0 or (engine in EXPERT_ENGINES and weights >= 4096):
            raise ValueError(f"Unexpected device weight placement for {engine}")
        size, actual, fraction = "—", "—", "—"
        if engine in EXPERT_ENGINES and EXPERT_ENGINES[engine] is not None:
            size = record["host_experts"]["cache_mib"]
            requested.add(size)
            match = re.search(r"MoE cache size =\s*([\d.]+) MiB for [\d.]+ MiB of host experts", data)
            if not match or not 0 < float(match[1]) <= size+0.01:
                raise ValueError(f"Invalid MoE cache size for {engine}")
            actual = match[1]
            fraction = f"{EXPERT_ENGINES[engine]:.0%}"
        lines.append(f"| {engine} | {weights:.2f} | {size} | {actual} | {fraction} |")
    if len(requested) > 1:
        raise ValueError("Unequal GPU expert cache budgets")
    return lines + [""]


def validate_draft(record, path):
    engine = record["engine"]
    evidence = "\n".join(record["evidence"])
    if engine in TARGET_SCANS:
        heads = ("hybrid",) if TARGET_SCANS[engine]=="hybrid" else ("mtp","dspark")
        if not record.get("draft_scan") or record.get("draft") not in heads:
            raise ValueError(f"Inconsistent neural target scan in {path}")
    inkling = record.get("model") == MODELS["inkling2"]
    if record.get("draft_lookup_min") != LOOKUP_MIN.get(engine):
        raise ValueError(f"Wrong hybrid lookup minimum in {path}")
    if record.get("draft_span") != SPANS.get(engine):
        raise ValueError(f"Wrong sequence forecast limit in {path}")
    if bool(record.get("draft_trim"))!=engine.startswith("cpu-trim") or (record.get("draft_trim") and inkling):
        raise ValueError(f"Inconsistent MTP prefix selection in {path}")
    if engine in PROPOSALS:
        recent,budget,cap=PROPOSALS[engine]
        expected_kind = "hybrid" if engine in SPANS else ("dspark" if inkling else "mtp")
        if (record.get("draft_budget")!=budget or record.get("draft") != expected_kind or
                bool(record.get("draft_block"))!=engine.startswith("cpu-block") or
                record.get("draft_adaptive",False)!=pause_mode(engine) or
                (engine.startswith("cpu-block") and not inkling) or
                (cap and cap>7 and inkling) or
                bool((record.get("projection") or {}).get("recent"))!=recent or
                record.get("draft_tokens")!=(cap or (4 if inkling else 3))):
            raise ValueError(f"Inconsistent neural window or candidate set in {path}")
    if record.get("projection"):
        config=record["projection"]
        if config.get("recent"):
            expected = ([f"llmcpu DSpark recent AVX2 {config['keep']} {layout}"
                         for layout in ("2304 201024","256 200058")] if inkling
                        else [f"recent MTP AVX2 {config['keep']} prefix,"])
            if engine not in PROPOSALS or any(x not in evidence for x in expected):
                raise ValueError(f"Missing recent candidate evidence in {path}")
        elif f"llmcpu MTP projection rank {config['rank']}," not in evidence:
            raise ValueError(f"Missing low-rank projection evidence in {path}")


def load_run(path):
    record = json.loads(path.read_text(encoding="utf-8"))
    engine = record["engine"]
    check_backend(engine, record["evidence"], record.get("model"))
    operator_evidence(engine, record.get("model"), record.get("operators"), record["evidence"])
    evidence = "\n".join(record["evidence"])
    if engine in EXPERT_ENGINES:
        host = record["host_experts"]
        if host["cpu_share"] != EXPERT_ENGINES[engine] or (host["cache_mib"] == 0) != (host["cpu_share"] is None):
            raise ValueError(f"Unexpected expert cache settings in {path}")
    if (engine in QUAD_SCREENS) != record.get("screen_quad",False):
        raise ValueError(f"Inconsistent four-column screen in {path}")
    if engine == "cpu-hybrid-extend" and (not record.get("draft_extend") or record.get("draft") != "hybrid"):
        raise ValueError(f"Inconsistent hybrid extension in {path}")
    if engine == "cpu-extrapolate" and record.get("draft") != "extrapolate":
        raise ValueError("Missing numerical sequence drafter")
    if engine == "cpu-consensus" and record.get("draft") != "consensus":
        raise ValueError(f"Inconsistent consensus draft in {path}")
    validate_draft(record, path)
    if record.get("weights") in PREPARED and "llmcpu mapped " not in evidence:
        raise ValueError(f"Missing SSD weight evidence in {path}")
    first = record["first_chat"]
    if (first["finish"] != "stop" or first["text"].strip().rstrip(".").lower() != "paris" or
            first["timings"].get("cache_n", 0)):
        raise ValueError(f"Incomplete, incorrect or cached first chat in {path}")
    if not 0 < record["setup_s"] <= first["start_to_finish_s"] - first["wall_s"] + 1e-6:
        raise ValueError(f"Invalid setup time in {path}")
    if not 0 < first["ttft_s"] <= first["visible_s"] <= first["wall_s"]:
        raise ValueError(f"Invalid first token timing in {path}")
    if abs(first["start_to_visible_s"] - (first["start_to_finish_s"] - first["wall_s"] + first["visible_s"])) > 1e-6:
        raise ValueError(f"Inconsistent first visible output in {path}")
    cells = {}
    for cell in record["cells"]:
        key = (cell["case"], cell["output_tokens"])
        if key in cells or not cell["trials"]:
            raise ValueError(f"Empty or duplicate cell {key} in {path}")
        if not re.fullmatch("[0-9a-f]{64}", cell["input_sha256"]):
            raise ValueError(f"Missing prompt hash for {key} in {path}")
        if cell["case"] not in ("copy", "edit", "series", "code") and int(cell["case"]) != cell["input_tokens"]:
            raise ValueError(f"Wrong input length for {key} in {path}")
        for trial in cell["trials"]:
            times = trial["timings"]
            visible = trial["visible_s"]
            intervals = trial["itl_median_ms"], trial["itl_p95_ms"], times["predicted_per_second"]
            good = (all(v is None for v in intervals) if key[1] == 1 else
                    None not in intervals and 0 <= intervals[0] <= intervals[1] and intervals[2] > 0)
            if "itl_max_ms" in trial:
                longest = trial["itl_max_ms"]
                good = good and (longest is None if key[1]==1 else
                                 longest is not None and intervals[1] <= longest <=
                                 1000*(trial["wall_s"]-trial["ttft_s"])+1e-6)
            if (times.get("cache_n", 0) or times["prompt_n"] != cell["input_tokens"]
                    or times["predicted_n"] != key[1]
                    or not 0 < trial["ttft_s"] <= trial["wall_s"]
                    or (visible is not None and not 0 <= visible <= trial["wall_s"])
                    or not good
                    or not re.fullmatch("[0-9a-f]{64}", trial["output_sha256"])):
                raise ValueError(f"Invalid timing or token count for {key} in {path}")
        if summary(cell["trials"]) != cell["median"]:
            raise ValueError(f"Incorrect reported medians for {key} in {path}")
        cells[key] = cell
    if not cells:
        raise ValueError(f"No measured requests in {path}")
    return record, cells


def label(case):
    inputs = str(case["input_tokens"])
    if case["case"] in ("copy", "edit", "series", "code"):
        inputs += " " + case["case"]
    return f"{inputs} → {case['output_tokens']}"


def goal_rows(cpu, cuda, factor):
    """Break down the gap for a fixed request. Latency and rates have opposite directions."""
    if factor < 1 or cpu.keys() != cuda.keys():
        raise ValueError("Choose a positive target and the same cases for CPU and CUDA")
    lines = ["", f"### Distance to {factor:,}× CUDA speed", "",
             "TTFT ratio divides CPU latency by CUDA latency. Decode ratio divides CUDA tokens/s by "
             "CPU tokens/s. A ratio above one means CUDA is faster. The time budget is CUDA end time "
             "divided by the target factor. The last column divides CPU end time by that budget.", "",
             "| In → out | TTFT ratio | Decode ratio | CPU end ms | CUDA end ms | Budget ms | CPU speedup still needed |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for key, cell in cpu.items():
        a, b = cell["median"], cuda[key]["median"]
        budget = b["wall_s"]/factor
        decode = ("—" if cell["output_tokens"] == 1 else
                  f"{b['predicted_per_second']/a['predicted_per_second']:.2f}×")
        lines.append(f"| {label(cell)} | {a['ttft_s']/b['ttft_s']:.2f}× | {decode} | "
                     f"{1000*a['wall_s']:.1f} | {1000*b['wall_s']:.1f} | {1000*budget:.4f} | "
                     f"{a['wall_s']/budget:,.1f}× |")
    return lines


def render(folder, models, engines, target=None):
    if target is not None and not {"cpu", "cuda"}.issubset(engines):
        raise ValueError("A speed target requires both cpu and cuda")
    names = {
        "suffix": "Suffixes, edits and prediction heads",
        "experts": "Host computation and expert transfers",
        "long": "Long-context inference",
        "screen": "Bounded vocabulary screening",
        "prompt": "Regrouped prompt arithmetic",
    }
    experiment = ("experts" if any(e in EXPERT_ENGINES for e in engines) else
                  "suffix" if "cpu-edit" in engines else "prompt" if "cpu-fast" in engines else
                  "screen" if SCREENS.keys() & set(engines) else "long" if "long" in folder.name else "")
    lines = ["# " + names.get(experiment, "Local inference latency"), "",
             "The main measure is elapsed time from sending the request until the stream finishes. "
             "Lower values are better. Each fixed-length trial sends text to the tokenizer, "
             "uses greedy decoding with EOS ignored, and processes its entire prompt afresh. "
             "The optional copy row repeats text from the request. The edit task asks for a variable rename. "
             "The series task asks for more numbered Python functions.", "",
             "TTFT measures the first token ID received. Visible measures the first non-whitespace text. "
             "Gap columns summarize consecutive token arrivals, with zero delay for tokens delivered together. "
             "Each number is the median of the per-request measurements. Decode rate excludes prompt work.", "",
             f"Each fresh server first answers “{QUESTION}” through the chat template, stopping naturally. "
             "Launch times include model loading. The server skips its dummy warm-up on all engines. "
             "File caches remain under OS control. "
             "One-time setup and weight preparation are separate.", ""]
    if "cpu-extrapolate" in engines:
        lines += ["Extrapolate compares four repetitions across eight fields per AVX2 vector. "
                  "It predicts numbers with first and second differences and verifies every proposal "
                  "with the target model. It can fall back to the ordinary edit drafter.", ""]
    if {"cpu-consensus","cpu-hybrid-extend"} & set(engines):
        lines += ["Consensus uses shorter suffixes with a vote on the proposed prefix. "
                  "Hybrid-extend tries another lookup after the neural predictions. "
                  "The [target checks both](matrix-methods.md#extending-a-draft-with-repeated-text). "
                  "Acceptance counts include the whole proposal across all drafting methods.", ""]
    if QUAD_SCREENS & set(engines):
        lines += ["Quad unpacks the fitted vocabulary matrix once for four verification columns. "
                  "Shorter groups still use paired or individual columns.", ""]
    if TARGET_SCANS.keys() & set(engines):
        lines += ["The scan engine uses AVX2 for eligible greedy choices on the main model. "
                  "The proposal sampler retains its own score distribution. Fit and subspace variants "
                  "share a vocabulary tile between two verification columns and rescore possible winners. "
                  "Hybrid first tries token lookup, then the model's neural prediction head.", ""]
    if RECENT_SCREENS.keys() & set(engines):
        lines += ["Recent with fit, sign or quad uses the main model’s bounded search and builds the next "
                  "draft list from its surviving exact scores, prompt tokens and reserved rows. "
                  "The full-head control remains eligible to propose different guesses.", ""]
    if any(e.startswith("cpu-trim") for e in engines):
        lines += ["Trim compares all prefixes after generating an MTP draft. Every option pays the time "
                  "already spent drafting. The main model only checks the retained prefix, which may "
                  "be empty. Reported proposal counts cover tokens sent to verification.", ""]
    if any(e.startswith("cpu-block") for e in engines):
        lines += ["Block compares every possible prefix of a generated DSpark block, including "
                  "keeping only the committed anchor. Its cost includes draft generation for all lengths. "
                  "Adaptive can also skip an entire future block after several expensive guesses. "
                  "See [the prefix policy](matrix-methods.md#choosing-after-a-complete-block).", ""]
    if PROPOSALS.keys() & set(engines):
        lines += ["Auto uses three Qwen MTP or four Inkling DSpark proposals. Seven raises the cap to seven. "
                  "Budget chooses when to stop within that cap from this request’s costs and observed matches. "
                  "Recent limits only the draft vocabulary. The main model checks every proposal. "
                  "The code task completes a Python merge function without an input implementation. "
                  "See the [cost model](matrix-methods.md#when-to-stop-proposing-tokens).", ""]
    if LOOKUP_MIN.keys() & set(engines):
        lines += ["Strict requires at least 16 available tokens for a plain text continuation. "
                  "Explicit edit plans and table predictions can still offer shorter blocks.", ""]
    if any(e.endswith("-odds") for e in engines):
        lines += ["Odds uses the cost and verified prefix of each Inkling block to decide when to pause. "
                  "It tries the first block immediately. An abstention still pays for the graph.", ""]
    if any(e.endswith("-margin") for e in engines):
        lines += ["Margin times two direct steps, then pauses drafts when their cost exceeds the "
                  "time saved on accepted tokens. Three consecutive target score gaps of at least "
                  "two can end a pause early. The target alone still decides acceptance.", ""]
    if SPANS.keys() & set(engines):
        limits = {PROPOSALS[e][2] for e in SPANS.keys() & set(engines)}
        head = ("When that fails, the neural prediction head keeps its usual three- or four-token cap."
                if limits == {None} else
                "If no match is found, the neural head uses its own cap. Trim and block allow up to "
                "seven guesses, or fifteen for trim engines with long in their name.")
        lines += ["Hybrid-span tries a copy, edit or numeric continuation of up to 511 tokens. "+head, ""]
    if any((PROPOSALS[e][2] or 0)>7 for e in PROPOSALS.keys() & set(engines)):
        lines += ["Fifteen allows up to 15 sequential Qwen proposals. Budget-long can stop before that "
                  "cap. The draft must earn back every extra step through accepted target tokens.", ""]
    if PACKED.intersection(engines):
        lines += ["CPU-exact and the engines with pack in their name use the [reversible layouts](reversible.md) "
                  "selected by `--exact-pack`. "
                  "Inkling combines compact FP32 words with the joint Q8_0 dictionaries. "
                  "Qwen4 combines compact FP32 words with BF16 high-byte tables. Qwen3.8 already uses its "
                  "measured layout by default. CPU-exact alone still produces every vocabulary score.", ""]
    if {"cpu-fast", "cpu-fast-screen"}.intersection(engines):
        lines += ["The fast CPU setting finishes the integer dot products within each Q8 or Q5 block "
                  "before applying the floating scales during prompt processing. Regrouping the sum changes "
                  "rounding and can affect model output. Single-token products retain the original order.", ""]
    if SCREENS.keys() & set(engines):
        if SPLICE_SCREENS.keys() & set(engines):
            lines += ["The splice variants share the vocabulary unpack across pairs of proposed positions "
                      "and compute separate score bounds. Only the target can accept a proposal. "
                      "See the [paired verification checks](screen-paired.md).", ""]
        kinds = {SCREENS.get(e) for e in engines}
        if kinds & {"affine","affine-sign","axis","axis-sign"}:
            lines += ["The affine estimate uses four possible values per group position. Each group "
                      "of 32 coefficients uses ten bytes including the shared offset encoded in the step. "
                      "The sign variant tests uncertain rows with a one-bit residual before reading full weights. "
                      "See [two-bit bounds](matrix-methods.md#encoding-the-intercept-in-the-scale).", ""]
        if kinds & {"lattice","lattice-sign"}:
            lines += ["The lattice uses two bits per coefficient and a binary16 scale for each group of 32. "
                      "The scale encodes four parity choices. A rank-one correction is shared with the axis method. "
                      "The sign variant adds one further bound before exact rescoring. "
                      "See the [lattice checks](screen-lattice.md).", ""]
        if kinds & {"axis","axis-sign"}:
            lines += ["Axis splits off a rank-one component before fitting the two-bit codes. "
                      "It spends two extra bytes per row and one shared float vector per matrix. "
                      "The [checks on identical inputs](screen-axis.md) include this correction.", ""]
        if any(SCREENS.get(e) in ("sign","sign-mixed") for e in engines):
            lines += ["Sign uses fitted three-bit estimates. Sign-mixed starts with the mixed estimates. "
                      "Both read one additional bit per coordinate only for rows that survive the first "
                      "bound. A second bound selects rows for the original dot product. These runs require "
                      "greedy decoding. See [residual bound checks](screen-sign.md).", ""]
        if any(SCREENS.get(e)=="fit" for e in engines):
            lines += ["Fit optimizes the same three-bit codes and scales offline, penalizing error in eight "
                      "calibrated directions. Pack-fit adds reversible layouts. Candidates are scored with "
                      "the original weights. See the [same-input bound checks](screen-fit.md).", ""]
        if {"cpu-mixed","cpu-pack-mixed"} & set(engines):
            lines += ["Mixed assigns three bits to eight calibrated positions in each group of 32 and two to the "
                      "remaining positions. Pack-mixed adds reversible weight layouts. Both recheck every "
                      "candidate with the original weights. See [mixed bound checks](screen-mixed.md).", ""]
        if "cpu-subspace" in engines or "cpu-pack-subspace" in engines:
            lines += ["Subspace uses a three-bit search matrix with eight calibrated directions. "
                      "Pack-screen3 and pack-subspace combine the corresponding search with reversible layouts. "
                      "The search can omit losing rows and requires greedy decoding.", ""]
        if kinds & {3,4}:
            lines += ["Screen and fast-screen use four bits. Screen3 uses three. Each estimates which rows qualify "
                  "for scoring with the original weights. See the [same-input bound checks](screen.md). "
                  "Its one-time preparation and disk space are separate from request times.", ""]
    if "stock-tuned" in engines:
        lines += ["Stock-tuned uses the original CPU kernels and normal in-memory loader with the same "
                  "generation and prompt worker pools as the optimized CPU. Stock uses the generation "
                  "workers for both stages. CPU uses the local optimized kernels and prepared weight layout "
                  "when available. CUDA uses the NVIDIA build.", ""]
    if any(e in EXPERT_ENGINES for e in engines):
        lines += ["The CUDA modes use the same NVIDIA binary. Plain CUDA uses its normal full offload. "
                  "The host mode keeps all routed experts in RAM and computes them on the CPU. "
                  "Upload, mixed and compute use a limited expert cache in VRAM. When full, they respectively "
                  "assign 0%, 50% and 100% of cache misses to host computation. "
                  "They illustrate constrained VRAM, even though each model fits the card individually. "
                  "The loader reports model buffers and the separate expert cache. These numbers exclude "
                  "context, temporary buffers and other applications. The CPU share is a configuration "
                  "parameter. No hardware counter or cache hit rate is inferred from it.", ""]
    for model in models:
        runs = [load_run(folder / f"{model}-{e}.json") for e in engines]
        if "stock-tuned" in engines and "cpu" in engines:
            def workers(name):
                run = runs[engines.index(name)][0]
                return (run["threads"], run["mask"],
                        *(run["batch"][k] for k in ("threads", "mask", "strict", "min_tokens")))
            if workers("stock-tuned") != workers("cpu"):
                raise ValueError(f"Worker counts or placement differ for {model}")
        ref, reference = runs[0]
        lines += [f"## {model}", "", f"GGUF \u0060{ref['model']}\u0060, context window of {ref['ctx']:,} tokens.", ""]
        lines += operator_description([run for run, _ in runs])
        if ref.get("checkpoints_disabled"):
            lines += ["All engines disable reusable prompt checkpoints and the server's RAM prompt cache.", ""]
        if any(e in EXPERT_ENGINES for e in engines):
            lines += allocations(runs)
        lines += ["| Fresh process | Ready s | First token s | First visible text s | Finished s | Answer |",
                  "|---|---:|---:|---:|---:|---|"]
        for engine, (record, cells) in zip(engines, runs):
            if (record["engine"] != engine or record["model"] != ref["model"] or record["ctx"] != ref["ctx"]
                    or record.get("checkpoints_disabled", False) != ref.get("checkpoints_disabled", False)
                    or cells.keys() != reference.keys()):
                raise ValueError(f"Non-comparable runs for {model} {engine}")
            first = record["first_chat"]
            first_token = first["start_to_finish_s"] - first["wall_s"] + first["ttft_s"]
            lines.append(f"| {engine} | {record['setup_s']:.3f} | {first_token:.3f} | {first['start_to_visible_s']:.3f} | "
                         f"{first['start_to_finish_s']:.3f} | {first['text'].strip()} |")
        ratio = "cpu" in engines and "cuda" in engines and engines[:2] != ["cpu", "cuda"]
        lines += ["", "| Tokens in → out | " + " | ".join(f"{e} end s" for e in engines) +
                  f" | {engines[0]} / {engines[1]} | " + ("cpu / cuda | " if ratio else "") + "Same IDs |",
                  "|---|" + "---:|" * (len(engines)+2+int(ratio))]
        for key, base in reference.items():
            cases = [cells[key] for _, cells in runs]
            if any((c["input_sha256"], c["input_tokens"], len(c["trials"])) !=
                   (base["input_sha256"], base["input_tokens"], len(base["trials"])) for c in cases):
                raise ValueError(f"Prompt or trial count differs for {model} {key}")
            wall = [c["median"]["wall_s"] for c in cases]
            ids = [tuple(t["output_sha256"] for t in c["trials"]) for c in cases]
            if ("cpu" in engines and "cpu-exact" in engines
                    and ids[engines.index("cpu")] != ids[engines.index("cpu-exact")]):
                raise ValueError(f"Reversible layouts changed the token sequence for {model} {key}")
            same = sum(x == y for x, y in zip(ids[0], ids[1]))
            extra = f"{wall[engines.index('cpu')]/wall[engines.index('cuda')]:.2f}× | " if ratio else ""
            lines.append(f"| {label(base)} | " + " | ".join(f"{x:.3f}" for x in wall) +
                         f" | {wall[0]/wall[1]:.2f}× | {extra}{same}/{len(ids[0])} |")
        reference_name = "cpu" if "cpu" in engines else engines[0]
        compare_ids = runs[engines.index(reference_name)][1]
        max_gap = any("itl_max_ms" in cell["median"] for _,cells in runs for cell in cells.values())
        gap_heading = " Gap max ms |" if max_gap else ""
        gap_rule = "---:|" if max_gap else ""
        if max_gap:
            lines += ["", "Gap max is the median of the longest pauses between token IDs in each request. "
                      "A few long verification passes can be invisible at the 95th percentile. "
                      "An em dash marks one-token answers or measurements without this field."]
        lines += ["", "Ratios divide the first named engine's elapsed time by the second's. "
                  f"Same IDs counts paired {engines[0]} and {engines[1]} trials with matching hashes of "
                  "the entire output token sequence. Other backends can differ in floating-point rounding.", "",
                  f"| Engine | In → out | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms |{gap_heading} Decode tokens/s | End s | Min–max s | IDs matching {reference_name} |",
                  f"|---|---|---:|---:|---:|---:|{gap_rule}---:|---:|---:|---:|"]
        for key in reference:
            for engine, (_, cells) in zip(engines, runs):
                cell = cells[key]
                s = cell["median"]
                ends = [t["wall_s"] for t in cell["trials"]]
                matching_ids = sum(t["output_sha256"] == u["output_sha256"]
                                   for t, u in zip(cell["trials"], compare_ids[key]["trials"]))
                agreement = "—" if engine == reference_name else f"{matching_ids}/{len(ends)}"
                visible = "—" if s["visible_s"] is None else f"{s['visible_s']*1000:.1f}"
                delays = ("itl_median_ms","itl_p95_ms") + (("itl_max_ms",) if max_gap else ())
                values = ["—" if s.get(k) is None else f"{s[k]:.1f}" for k in delays]
                values.append("—" if s["predicted_per_second"] is None else f"{s['predicted_per_second']:.2f}")
                intervals = " | ".join(values)
                lines.append(f"| {engine} | {label(cell)} | {s['ttft_s']*1000:.1f} | {visible} | "
                             f"{intervals} | {s['wall_s']:.3f} | "
                             f"{min(ends):.3f}–{max(ends):.3f} | {agreement} |")
        if target is not None:
            lines += goal_rows(compare_ids, runs[engines.index("cuda")][1], target)
        drafts = [(engine, cells) for engine, (run, cells) in zip(engines, runs) if run.get("draft")]
        if drafts:
            lines += ["", f"| Proposals | In → out | Accepted | Offered | Acceptance | Same IDs as {engines[0]} | Time saved |",
                      "|---|---|---:|---:|---:|---:|---:|"]
            for engine, cells in drafts:
                for key, cell in cells.items():
                    timings = [t["timings"] for t in cell["trials"]]
                    accepted = sum(t.get("draft_n_accepted", 0) for t in timings)
                    offered = sum(t.get("draft_n", 0) for t in timings)
                    if not 0 <= accepted <= offered:
                        raise ValueError(f"Invalid proposal counts for {model} {engine} {key}")
                    rate = f"{accepted/offered:.1%}" if offered else "—"
                    base = reference[key]
                    same = sum(t["output_sha256"] == u["output_sha256"]
                               for t, u in zip(cell["trials"], base["trials"]))
                    saved = 1 - cell["median"]["wall_s"] / base["median"]["wall_s"]
                    lines.append(f"| {engine} | {label(cell)} | {accepted} | {offered} | {rate} | "
                                 f"{same}/{len(timings)} | {saved:+.1%} |")
        lines.append("")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--models", nargs="+", default=["inkling2", "qwen4", "qwen38"])
    p.add_argument("--engines", nargs="+", default=["stock", "cpu", "cuda"])
    p.add_argument("--out", type=Path)
    p.add_argument("--target", type=int, help="Compare end time against this multiple of CUDA speed")
    args = p.parse_args()
    if len(args.engines) < 2:
        p.error("Choose two or more engines to compare")
    if args.target is not None and (args.target < 1 or not {"cpu", "cuda"}.issubset(args.engines)):
        p.error("Choose a positive target and include cpu and cuda")
    report = render(args.folder, args.models, args.engines, args.target)
    if args.out:
        args.out.write_text(report, encoding="utf-8")
    else:
        print(report)


if __name__ == "__main__":
    main()
