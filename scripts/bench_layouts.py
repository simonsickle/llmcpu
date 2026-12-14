"""Interleave warm CPU requests in a balanced order and verify all output IDs."""
import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import time
from unittest.mock import patch

import local
from bench_desktop import LAYOUTS, ORIGINAL_LAYOUT, digest, summary, workload, evidence
from check_lossless import (TILE_MODES, data_modes as matrix_modes, describe_layouts, kernel_env, layout_dispatch,
                            schedule_options, storage)
from local import ROOT, cpu_options, measure, resolve_model, running


TRIM_MASKS = {"cpu": 0, "cpu-width4": 7, "cpu-width7": 63, "cpu-width8": 127}
TWIN_MODES = {"cpu-transpose": 0, "cpu-twin": 1, "cpu-integer": 2}


def cycle_length(variants):
    """Williams design, with a second reversed square for odd counts."""
    n = len(variants)
    if n < 2 or len(set(variants)) != n:
        raise ValueError("Use at least two distinct layouts")
    return n*(1+n%2)


def order(variants, trial):
    """Balance position and the immediate predecessor within a round."""
    n = len(variants)
    trial %= cycle_length(variants)
    offsets = ([0] + [j for i in range(1, 1+n//2) for j in (i, -i)])[:n]
    if trial >= n:
        offsets.reverse()
    return [variants[(trial+i) % n] for i in offsets]


VOCABULARY = ("subspace", "fit", "sign", "mixed", "sign-mixed", "affine", "affine-sign", "axis", "axis-sign", "lattice", "lattice-sign")


def data_modes(data):
    method = data.get("vocabulary")
    if data.get("build_mtp") is not None and (not data.get("builds") or data.get("model") != "qwen4" or
                                               data["build_mtp"] not in (1, 3)):
        raise ValueError("Use one or three Qwen4 MTP guesses with a saved CPU build")
    if data.get("bf12") and (data.get("sliced") or data.get("twin") or
                             data.get("transpose_mtp") not in range(1,8)):
        raise ValueError("Use BF16 verification lookup with one to seven guesses and no other comparisons")
    if data.get("sliced") and (data.get("twin") or data.get("transpose_mtp") not in range(2,8)):
        raise ValueError("Choose two through seven guesses for the sliced comparison")
    if data.get("twin") and data.get("transpose_mtp")!=3:
        raise ValueError("Use the two-row comparison with three guesses")
    trim = data.get("trim_mtp")
    if trim is not None:
        if (trim not in (7,15) or data.get("model") != "qwen4" or
                any(data.get(k) for k in ("builds","build_mtp","transpose_mtp","pipe_mtp","draft_q40","q5","dense",
                                         "combined","tiles","routed","diagonal","core_groups","panels","operators",
                                         "vocabulary","prefetch"))):
            raise ValueError("Choose a Qwen4 prefix cap of seven or fifteen and no other layout options")
        return list(TRIM_MASKS)
    transpose = data.get("transpose_mtp")
    guesses = data.get("pipe_mtp")
    if transpose is not None:
        if (transpose not in range(1,8) or guesses is not None or data.get("model")!="qwen4" or
                any(data.get(k) for k in ("builds","draft_q40","q5","dense","combined","tiles","routed",
                                          "diagonal","core_groups","panels","operators","vocabulary","prefetch"))):
            raise ValueError("Use one to seven Qwen4 guesses to compare activation layouts")
        if data.get("bf12"):
            return ["cpu-transpose", "cpu-bf12-group"]
        if data.get("sliced"):
            return ["cpu-transpose", "cpu-sliced"]
        if data.get("twin"):
            return list(TWIN_MODES)
        return ["cpu","cpu-dual","cpu-transpose"] if transpose in (1,3) else ["cpu","cpu-transpose"]
    if guesses is not None:
        if (guesses not in (1, 3, 7) or data.get("model") != "qwen4" or
                any(data.get(k) for k in ("builds","draft_q40","q5","dense","combined","tiles","routed",
                                          "diagonal","core_groups","panels","operators","vocabulary","prefetch"))):
            raise ValueError("Isolate joined experts with one, three or seven Qwen4 guesses")
        return ["cpu", "cpu-pipe"]
    if data.get("builds"):
        if (any(data.get(k) for k in ("q5", "dense", "combined", "tiles", "routed", "diagonal",
                "core_groups", "panels", "operators", "vocabulary", "prefetch", "draft_q40"))
                or data.get("settings", {}).get("base", {}) != data.get("settings", {}).get("test", {})):
            raise ValueError("Keep settings identical across builds")
        return ["base", "test"]
    if data.get("draft_q40"):
        if (data["draft_q40"] not in ("full", "recent") or data.get("model") != "qwen4" or
                any(data.get(key) for key in ("q5", "dense", "combined", "tiles", "routed", "diagonal",
                    "core_groups", "panels", "operators", "vocabulary", "prefetch"))):
            raise ValueError("Compare Qwen4 draft dots separately from target changes")
        return ["cpu", "cpu-q40"]
    if data.get("prefetch") and (data.get("model")!="qwen4" or not method):
        raise ValueError("Q8_0 prefetch requires a Qwen4 vocabulary method")
    if not method:
        return matrix_modes(data)
    if isinstance(method,list):
        if (len(method)<2 or len(set(method))!=len(method) or any(m not in VOCABULARY for m in method)
                or data.get("prefetch")):
            raise ValueError("Choose distinct calibrated estimates and disable prefetch for the direct comparison")
    elif method not in VOCABULARY:
        raise ValueError("Unknown vocabulary method")
    if any(data.get(key) for key in (
            "q5","dense","combined","tiles","routed","diagonal","core_groups","panels","operators")):
        raise ValueError("Compare vocabulary methods separately from matrix layouts")
    if isinstance(method,list):
        return ["cpu",*("cpu-"+m for m in method)]
    modes=["cpu","cpu-"+method,"cpu-"+method+"-balanced"]
    if data.get("prefetch"):
        modes.append("cpu-"+method+"-prefetch")
    return modes


def vocabulary_evidence(method, kind, lines):
    screened = kind != "cpu"
    if ("llmcpu bounded greedy AVX-VNNI" in lines) != screened:
        raise ValueError("Incorrect vocabulary baseline")
    if ("llmcpu sparse Q8_0 AVX-VNNI" in lines) != kind.endswith("-prefetch"):
        raise ValueError("Incorrect sparse vocabulary dispatch")
    if ("llmcpu balanced vocabulary AVX2" in lines) != kind.endswith(("-balanced","-prefetch")):
        raise ValueError("Incorrect vocabulary work partition")
    if any(line.startswith("llmcpu screen check ") for line in lines):
        raise ValueError("Shadow scoring in a timing run")
    if screened:
        if isinstance(method,list):
            if kind[4:] not in method:
                raise ValueError("Unrequested vocabulary method")
            method=kind[4:]
        evidence("cpu-"+method, lines)


def draft_evidence(method, kind, item, count=3, pipe=False):
    from bench_projection import check_q40, check_recent
    recent = method == "recent"
    record = dict(item, name="qwen4", rank=-2 if recent else 0, q40=kind=="cpu-q40", shadow=False)
    lines = record["evidence"]
    if pipe:
        from check_verification import pipe_dispatch
        pipe_dispatch("qwen4",lines,count+1,kind == "cpu-pipe")
        lines = [s for s in lines if not s.startswith("llmcpu Q4_K expert pipeline ")]
    layout_dispatch("cpu", lines)
    check_q40(record)
    if (item.get("draft_tokens") != count or item.get("projection") != (dict(recent=True, keep=4096) if recent else None)
            or any(s.startswith(("llmcpu projection check ", "llmcpu MTP shortlist ",
                                 "llmcpu MTP projection rank ")) for s in lines)
            or ("llmcpu recent target logits AVX2" in lines) != recent):
        raise ValueError("Incorrect Qwen4 draft settings")
    if recent:
        check_recent(record)


def trim_evidence(kind, item, count):
    from check_verification import TRANSPOSE_BITS
    lines = item["evidence"]
    evidence("cpu-trim-recent" if count == 7 else "cpu-trim-long-recent", lines, "qwen4")
    mask = TRIM_MASKS[kind]
    observed = [s for s in lines if s.startswith(("llmcpu Q8_0_transpose", "llmcpu Q8_0_dual"))]
    allowed = {f"llmcpu Q8_0_transpose{width} AVX-VNNI" for width, bit in TRANSPOSE_BITS.items() if mask & bit}
    if (item.get("transpose_mask") != mask or bool(observed) != bool(mask) or
            len(observed) != len(set(observed)) or not set(observed) <= allowed):
        raise ValueError("Missing or unexpected Q8_0 layout during variable-width verification")
    # The budget, cap, prior prefix selection and recent candidates were
    # checked above. Check the remaining matrix settings with the control.
    plain = [s for s in lines if not s.startswith("llmcpu MTP prefix ")]
    draft_evidence("recent", kind, dict(item, evidence=plain), count)


def validate(data):
    variants = data_modes(data)
    settings = data["sessions"]
    n = data["rounds"]
    if n < 1 or n % cycle_length(variants) or sorted(settings) != sorted(variants):
        raise ValueError("Incomplete layout cycle")
    if data.get("builds"):
        hashes = {s.get("sha256", "") for s in settings.values()}
        if len(hashes) != 2 or not all(re.fullmatch("[0-9a-f]{64}", h) for h in hashes):
            raise ValueError("Expected two different CPU binaries with SHA-256 digests")
    for kind in variants:
        item = settings[kind]
        lines = item["evidence"]
        if data.get("builds"):
            evidence("cpu", lines)
            if data.get("build_mtp"):
                draft_evidence("recent", kind, item, data["build_mtp"])
        elif data.get("trim_mtp"):
            trim_evidence(kind,item,data["trim_mtp"])
        elif data.get("transpose_mtp"):
            from check_verification import bf12_dispatch, transpose_dispatch, twin_dispatch, slice_dispatch
            guesses=data["transpose_mtp"]
            layout = "transpose" if kind in TWIN_MODES or kind in ("cpu-sliced","cpu-bf12-group") else "dual" if kind=="cpu-dual" else None
            transpose_dispatch("qwen4",lines,guesses+1,layout)
            twin_dispatch("qwen4",lines,guesses+1,TWIN_MODES.get(kind,0))
            slice_dispatch("qwen4",lines,guesses+1,kind=="cpu-sliced")
            if data.get("bf12"):
                bf12_dispatch("qwen4",lines,guesses+1,True,kind=="cpu-bf12-group")
                # A full run of accepted groups need not invoke the
                # single-column dot. Both controls map the same table.
                plain = [s for s in lines if not s.startswith(("llmcpu mapped dense BF16 ",
                         "llmcpu BF16 high-byte lookup AVX2", "llmcpu BF16 lookup "))]
                item = dict(item,evidence=plain)
            draft_evidence("recent",kind,item,guesses)
        elif data.get("pipe_mtp"):
            draft_evidence("recent",kind,item,data["pipe_mtp"],pipe=True)
        elif data.get("draft_q40"):
            draft_evidence(data["draft_q40"], kind, item)
        elif data.get("vocabulary"):
            vocabulary_evidence(data["vocabulary"],kind,lines)
            layout_dispatch("cpu",lines)
        else:
            longest = max((c["input_tokens"] for c in data["cases"]),default=0)
            layout_dispatch(kind, lines, data.get("tiles"), data.get("panels"),longest)
        if (data.get("tiled_prompt") and LAYOUTS.get(kind, ORIGINAL_LAYOUT)[2] in ("q8", "both") and
                "llmcpu tiled Q8_0 prompt AVX-VNNI" not in lines):
            raise ValueError("Missing packed Q8_0 prompt kernel")
        if not item["checkpoints_disabled"] or any(item[key] != settings[variants[0]][key]
                for key in ("batch", "threads", "mask", "weights")):
            raise ValueError("Unmatched CPU settings")
    seen = set()
    for case in data["cases"]:
        key = case["input_tokens"], case["output_tokens"]
        if (key in seen or key[0] < 1 or key[1] < 2 or len(case["trials"]) != n or
                not re.fullmatch("[a-f0-9]{64}", case["input_sha256"])):
            raise ValueError("Incomplete or duplicated comparison")
        seen.add(key)
        token_hash = case["trials"][0][0]["output_sha256"]
        draft_counts = None
        for i, trials in enumerate(case["trials"]):
            if [t["variant"] for t in trials] != order(variants, i):
                raise ValueError("Unbalanced launch order")
            for t in trials:
                raw = t["timings"]
                if data.get("trim_mtp"):
                    sent, kept = raw.get("draft_n", 0), raw.get("draft_n_accepted", 0)
                    if (type(sent) != int or type(kept) != int or sent < 1 or not 0 <= kept <= min(sent,key[1])):
                        raise ValueError("Missing or invalid variable-length proposals")
                if data.get("draft_q40") or data.get("build_mtp") or data.get("pipe_mtp") or data.get("transpose_mtp"):
                    counts = raw.get("draft_n", 0), raw.get("draft_n_accepted", 0)
                    if (counts[0] <= 0 or not 0 <= counts[1] <= min(counts[0], key[1])
                            or (draft_counts is not None and counts != draft_counts)):
                        raise ValueError(f"Missing or changed draft work for {key}")
                    draft_counts = counts
                if (not re.fullmatch("[a-f0-9]{64}", t["output_sha256"]) or t["output_sha256"] != token_hash
                        or t["input_sha256"] != case["input_sha256"] or raw.get("cache_n", 0)
                        or raw["prompt_n"] != key[0] or raw["predicted_n"] != key[1]
                        or not 0 < t["ttft_s"] <= t["wall_s"] or raw["predicted_per_second"] <= 0
                        or not 0 <= t["itl_median_ms"] <= t["itl_p95_ms"]
                        or (t["visible_s"] is not None and not 0 <= t["visible_s"] <= t["wall_s"])):
                    raise ValueError(f"Changed token stream or incomplete timing for {key} on {t['variant']}")
    if not seen:
        raise ValueError("No cases")


def run(name, args):
    model = resolve_model(name)
    threads, mask = cpu_options(model, None, None)
    data = dict(model=name, gguf=model.name, rounds=args.rounds, q5=args.q5, dense=args.dense,
                combined=args.combined, tiles=args.tiles, routed=args.routed, diagonal=args.diagonal,
                core_groups=args.core_groups, panels=args.panels, operators=args.operators,
                tiled_prompt=args.dense and max(args.inputs) > 1,
                vocabulary=args.vocabulary, prefetch=args.prefetch, sessions={}, cases=[])
    draft = getattr(args, "draft_q40", None)
    if draft:
        data["draft_q40"] = draft
    baseline = getattr(args, "baseline", None)
    guesses = getattr(args, "build_mtp", None)
    if guesses is not None:
        data["build_mtp"] = guesses
        draft = "recent"
    if getattr(args, "bf12", False):
        data["bf12"] = True
    if getattr(args, "sliced", False):
        data["sliced"] = True
    if getattr(args, "twin", False):
        data["twin"] = True
    if getattr(args, "trim_mtp", None) is not None:
        data["trim_mtp"] = guesses = args.trim_mtp
        draft = "recent"
    if getattr(args, "transpose_mtp", None) is not None:
        data["transpose_mtp"] = guesses = args.transpose_mtp
        draft = "recent"
    if getattr(args, "pipe_mtp", None) is not None:
        data["pipe_mtp"] = guesses = args.pipe_mtp
        draft = "recent"
    if baseline:
        data["builds"] = True
        binaries = {"base": baseline.resolve(strict=True), "test": local.runtime("cpu", None, {})}
        hashes = {k: hashlib.sha256(path.read_bytes()).hexdigest() for k, path in binaries.items()}
        if hashes["base"] == hashes["test"]:
            raise ValueError("The two CPU executables are identical")
    variants = data_modes(data)
    cycle = cycle_length(variants)
    if args.rounds < cycle or args.rounds % cycle:
        raise ValueError(f"Choose a multiple of {cycle} rounds for {name}")
    with contextlib.ExitStack() as stack, patch.dict(os.environ):
        clients = {}
        for kind in variants:
            upper, palette, dense = LAYOUTS.get(storage(kind), ORIGINAL_LAYOUT)
            if not baseline or guesses:
                os.environ.update(kernel_env("cpu" if args.vocabulary or draft else kind, args.tiles, args.panels))
            options = {}
            if data.get("transpose_mtp"):
                from check_verification import TRANSPOSE_BITS
                mode=str(TRANSPOSE_BITS[guesses+1])
                os.environ["LLMCPU_Q8_DUAL"] = mode if kind=="cpu-dual" else "0"
                os.environ["LLMCPU_Q8_TRANSPOSE"] = mode if kind in TWIN_MODES or kind in ("cpu-sliced","cpu-bf12-group") else "0"
                os.environ["LLMCPU_Q8_TWIN"] = str(TWIN_MODES.get(kind,0))
                os.environ["LLMCPU_Q8_SLICE"] = "1" if kind=="cpu-sliced" else "0"
                if data.get("bf12"):
                    dense = "bf16"
                    os.environ["LLMCPU_BF12_GROUP"] = "3" if kind=="cpu-bf12-group" else "0"
            if data.get("trim_mtp"):
                os.environ["LLMCPU_Q8_TRANSPOSE"] = str(TRIM_MASKS[kind])
            if kind == "cpu-pipe":
                os.environ["LLMCPU_Q4_PIPE"] = str(guesses + 1)
            if draft:
                for key in ("LLMCPU_PROJECTION_CHECK", "LLMCPU_MTP_VOCAB", "LLMCPU_DRAFT_RECENT",
                            "LLMCPU_DRAFT_PROJECTION"):
                    os.environ.pop(key, None)
                os.environ["LLMCPU_Q40"] = "1" if kind == "cpu-q40" else "0"
                options = dict(draft="mtp", draft_tokens=guesses or 3, draft_recent=draft=="recent", extra=["-lv", "4"])
            if data.get("trim_mtp"):
                options.update(draft_trim=True, draft_budget=True)
            screen = args.vocabulary if kind != "cpu" and args.vocabulary else False
            if isinstance(screen,list):
                screen = kind[4:]
            # Both are builds from this repository. Passing --server to
            # local would also disable packing and tuned worker selection.
            with (patch.object(local, "runtime", return_value=binaries[kind]) if baseline else contextlib.nullcontext()):
                clients[kind] = c = stack.enter_context(running(
                    model, "cpu", threads, 4096, bench=True, mask=mask, grouped=True,
                    screen_vocab=screen,
                    screen_balance="prefetch" if kind.endswith("-prefetch") else kind.endswith("-balanced"),
                    lossless_floats=upper, palette_experts=palette, dense_layout=dense, **options))
            data["sessions"][kind] = dict(weights=c.weights, threads=threads, mask=mask, batch=c.batch,
                                          checkpoints_disabled=c.checkpoints_disabled)
            if draft:
                data["sessions"][kind].update(draft_tokens=guesses or 3, projection=c.projection)
            if data.get("trim_mtp"):
                data["sessions"][kind]["transpose_mask"] = int(os.environ["LLMCPU_Q8_TRANSPOSE"])
            if baseline:
                data["sessions"][kind]["sha256"] = hashes[kind]
            print(f"{name} {kind} loaded", flush=True)
        prompts = {}
        for k in args.inputs:
            sets = [workload(c, k) for c in clients.values()]
            if any(p != sets[0] for p in sets[1:]):
                raise ValueError("Tokenizers disagree")
            prompts[k] = sets[0][0], digest(sets[0][1])
        for c in clients.values():
            measure(c, prompts[max(prompts)][0], 8, expected=max(prompts))
        for k in args.inputs:
            for steps in args.outputs:
                prompt, sha = prompts[k]
                case = dict(input_tokens=k, output_tokens=steps, input_sha256=sha, trials=[])
                data["cases"].append(case)
                for i in range(args.rounds):
                    trials = []
                    for kind in order(variants, i):
                        t = measure(clients[kind], prompt, steps, expected=k)
                        t.update(variant=kind, input_sha256=sha, output_sha256=digest(t.pop("tokens")))
                        del t["text"]
                        trials.append(t)
                    case["trials"].append(trials)
                    times = ", ".join(f"{t['variant']} {t['wall_s']:.3f}" for t in trials)
                    print(f"{name} {k} -> {steps}, {i+1}: {times}", flush=True)
    for kind, c in clients.items():
        data["sessions"][kind]["evidence"] = list(dict.fromkeys(c.evidence))
    return data


def render(files):
    records = [json.loads(file.read_text(encoding="utf-8")) for file in files]
    if not records:
        raise ValueError("Missing CPU layout measurements")
    builds = records[0].get("builds", False)
    if any(d.get("builds", False) != builds for d in records):
        raise ValueError("Keep executable comparisons separate from layout tests")
    vocab = bool(records[0].get("vocabulary"))
    if any(bool(data.get("vocabulary")) != vocab for data in records):
        raise ValueError("Keep vocabulary tests separate from exact matrix comparisons")
    title = "greedy vocabulary search" if vocab else "exact CPU layouts"
    note = ("The CPU baseline computes every score. The screened variants share the same calibrated "
            "estimates and bounds. Balanced uses AVX2 to list candidates in ascending row order and "
            "splits the exact dot products evenly. Only the winning greedy tokens need to agree. "
            "No shadow checks run inside these measurements." if vocab else
            describe_layouts(k for data in records for k in data_modes(data)))
    if any(isinstance(d.get("vocabulary"),list) for d in records):
        if not all(isinstance(d.get("vocabulary"),list) for d in records):
            raise ValueError("Keep comparisons across estimates separate from schedule changes")
        note = ("The baseline computes every vocabulary score. Fit uses a three-bit estimate. "
                "Sign adds a second check on uncertain rows. Axis and lattice use two-bit codes "
                "with a shared direction. All winning greedy tokens must match in each round. "
                "The timed servers do not run shadow scoring.")
    if any(data.get("prefetch") for data in records):
        note += " Prefetch adds a Q8_0 loop that issues memory hints two surviving rows in advance."
    draft = records[0].get("draft_q40")
    if any(d.get("draft_q40") != draft for d in records):
        raise ValueError("Keep each draft configuration separate")
    if draft:
        title = f"Qwen4 {draft} MTP with and without Q4_0 assembly"
        note = ("Both servers use the three-token MTP predictor with " +
                ("all vocabulary rows" if draft == "full" else "recent candidates and a fixed 4,096-token prefix") +
                ". The cpu-q40 server uses the signed-nibble AVX-VNNI projection. "
                "The cpu control uses the original dot products. All trials of each case must agree on "
                "the proposed and accepted counts and on every output token. Neither runs shadow scoring.")
    limit = records[0].get("trim_mtp")
    if any(d.get("trim_mtp") != limit for d in records):
        raise ValueError("Mixed variable-width MTP comparisons")
    if limit:
        title = "Qwen4 variable-length MTP verification"
        note = (f"The model proposes up to {limit} guesses from recent candidates. It chooses a prefix using "
                "observed draft and verification time. Consequently proposal counts may differ across runs. "
                "All delivered tokens must still match. The control uses the original layout. The three width "
                "limits enable transposed Q8_0 inputs for every verification group from two positions to "
                "the stated limit, including the anchor. Larger groups use the control layout. The second "
                "table sums counts across rounds and lists kernel widths observed during the entire session.")
    limit = records[0].get("transpose_mtp")
    if any(d.get("transpose_mtp") != limit for d in records):
        raise ValueError("Mixed MTP lengths in the activation comparison")
    if limit:
        title = "Qwen4 activation layouts under speculative decoding"
        note = (f"All servers offer up to {limit} guesses from the same recent vocabulary. "
                f"The full verification group has {limit+1} positions. The original keeps one vector "
                "per token. " + ("Dual shares scales between two halves. " if limit in (1,3) else "") +
                ("Transpose shares one vector of scale products across every four-byte stripe. " if limit in (1,3) else
                 "Transpose shares a weight load between two panels with independent scale vectors. ") +
                "Output tokens and both proposal and "
                "acceptance counts must agree in every trial.")
    if any(d.get("bf12") for d in records):
        if not all(d.get("bf12") for d in records):
            raise ValueError("Separate BF16 lookup and activation comparisons")
        title = f"Qwen4 BF16 verification with up to {limit} guesses"
        note = ("Both servers map the high-byte tables and transpose the same Q8_0 activations. "
                "The control uses compact weights for individual BF16 products where applicable. "
                "Group also shares each decoded vector between two or three positions during "
                "verification. Every output token, proposal count and acceptance count must agree.")
    if any(d.get("sliced") for d in records):
        if not all(d.get("sliced") for d in records):
            raise ValueError("Separate sliced and ordinary comparisons")
        title = f"Qwen4 transposed Q8 inputs with up to {limit} guesses"
        note = ("Both variants transpose the same inputs. Sliced keeps up to 27 KiB of the input "
                "panels in each pass on P-cores when the full panels occupy at least 48 KiB. "
                "Both require identical tokens and counts of proposed and accepted guesses.")
    if any(d.get("twin") for d in records):
        if not all(d.get("twin") for d in records):
            raise ValueError("Separate two-row and single-row comparisons")
        title = "Qwen4 two-row assembly under four-position verification"
        note = ("All three servers transpose four inputs. The control computes one output row at a time. "
                "Twin shares the correction for each stripe between two rows. Integer also shares the "
                "input load and converts the signed integer sums directly on P-cores at widths of 4,096 "
                "and above. Each request uses up to three recent-vocabulary guesses. Every token, "
                "proposal count and acceptance count must match across servers.")
    limit = records[0].get("pipe_mtp")
    if any(d.get("pipe_mtp") != limit for d in records):
        raise ValueError("Mixed MTP lengths in the joined expert comparison")
    if limit:
        title = "joined Qwen4 experts under speculative decoding"
        note = (f"Both servers propose up to {limit} tokens using recent candidates. The cpu-pipe server "
                f"keeps each expert on one worker through verification widths up to {limit+1}. "
                "The control uses separate graph operations. Both must give identical outputs, "
                "proposal counts and accepted counts for every repetition of a case.")
    if builds:
        title = "two CPU builds"
        note = ("Base is an earlier CPU executable. Test is the current executable. Both use the same "
                "launcher options. The individual trial files include SHA-256 hashes of both executables.")
        if len({tuple(d["sessions"][k]["sha256"] for k in ("base", "test")) for d in records}) != 1:
            raise ValueError("Do not mix different builds in one comparison")
        guesses = records[0].get("build_mtp")
        if any(d.get("build_mtp") != guesses for d in records):
            raise ValueError("Mixed MTP lengths in a build comparison")
        if guesses:
            note += (f" The Qwen4 MTP limit is {guesses}. Both use recent candidates and a 4,096-token prefix. "
                     "The proposed and accepted token counts must agree across all trials of each case.")
    lines = [f"# Interleaved measurements of {title}", "",
             "Each layout has a warm server. They share the original memory-mapped files and use the same "
             "worker placement. Only one runs a request at a time. Every round uses the same text, "
             "fixed output length, greedy decoding, and no reused prompt. Orders rotate so each layout "
             "runs first, second and so on equally often. Within a cycle every layout follows each other "
             "layout equally often.", "",
             note, "",
             "Timing columns are medians. The gap columns are the median and 95th percentile of client "
             "token intervals within a request. Savings are the median of paired reductions in total time "
             "relative to the first configuration in the same round. Wins count strictly faster finishes. "
             "The trial range shows how much total time varied. Small differences may be noise.", ""]
    for data in records:
        validate(data)
        name, n = data["model"], data["rounds"]
        lines += [f"## {name}", ""]
        for variant,session in data["sessions"].items():
            for log in session["evidence"]:
                check = re.fullmatch(r"llmcpu sigmoid check ready (\d+\.\d+) ms",log)
                if check:
                    lines += [f"The {variant} server checked all 285,212,672 gate inputs in {float(check[1]):.1f} ms "
                              "before measurement.", ""]
                gate = re.fullmatch(r"llmcpu gate index ready (\d+) exceptions (\d+\.\d+) ms",log)
                if gate:
                    lines += [f"The {variant} server built its 16 KiB tanh index in {float(gate[2]):.1f} ms "
                              f"and tagged {int(gate[1]):,} exceptional magnitudes before measurement.", ""]
                m = re.fullmatch(r"llmcpu repacked (\d+) Q4_K records, (\d+) bytes, (\S+) ms",log)
                if m:
                    lines += [f"The {variant} server allocated {int(m[2])/2**30:.2f} GiB of additional RAM "
                              f"at startup and filled its decode copy in {float(m[3])/1000:.3f} seconds.", ""]
        lines += [f"All {n} rounds per case produced identical token IDs across layouts. "
                  "Launch, file preparation and warm-up are excluded.", "",
                  "| Input → output | Layout | TTFT ms | Visible ms | Gap p50 ms | Gap p95 ms | Tokens/s | End s | Range s | Savings | Wins |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for case in data["cases"]:
            by = {k: [t for trial in case["trials"] for t in trial if t["variant"] == k]
                  for k in data_modes(data)}
            for kind, trials in by.items():
                stats = summary(trials)
                ends = [t["wall_s"] for t in trials]
                visible = "—" if stats["visible_s"] is None else f"{stats['visible_s']*1000:.1f}"
                control = next(iter(by))
                pairs = [1-end/base["wall_s"] for end, base in zip(ends, by[control], strict=True)]
                saved = f"{statistics.median(pairs):+.2%}" if kind != control else "—"
                wins = f"{sum(x > 0 for x in pairs)}/{n}" if kind != control else "—"
                lines.append(f"| {case['input_tokens']} → {case['output_tokens']} | {kind} | "
                             f"{stats['ttft_s']*1000:.1f} | {visible} | {stats['itl_median_ms']:.1f} | "
                             f"{stats['itl_p95_ms']:.1f} | {stats['predicted_per_second']:.2f} | "
                             f"{stats['wall_s']:.3f} | {min(ends):.3f}–{max(ends):.3f} | {saved} | {wins} |")
        lines.append("")
        if data.get("trim_mtp"):
            lines += ["| Input → output | Layout | Accepted | Proposed | Verification widths seen by transposed kernels in session |",
                      "|---|---|---:|---:|---|"]
            for case in data["cases"]:
                for kind in data_modes(data):
                    timings = [t["timings"] for trial in case["trials"] for t in trial if t["variant"] == kind]
                    used = sorted(int(m[1]) for s in data["sessions"][kind]["evidence"]
                                  if (m := re.fullmatch(r"llmcpu Q8_0_transpose([2-8]) AVX-VNNI",s)))
                    accepted = sum(t.get("draft_n_accepted",0) for t in timings)
                    proposed = sum(t["draft_n"] for t in timings)
                    lines.append(f"| {case['input_tokens']} → {case['output_tokens']} | {kind} | "
                                 f"{accepted} | {proposed} | {', '.join(map(str,used)) or '—'} |")
            lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", nargs="+", choices=["inkling2", "qwen4", "qwen38"])
    p.add_argument("--inputs", nargs="+", type=int, default=[32, 512])
    p.add_argument("--outputs", nargs="+", type=int, default=[16, 128])
    p.add_argument("--rounds", type=int, default=8)
    schedule_options(p)
    p.add_argument("--prefetch", action="store_true", help="Add sparse Q8_0 prefetch to the Qwen4 vocabulary comparison")
    vocab = p.add_mutually_exclusive_group()
    vocab.add_argument("--baseline", type=Path, help="Alternate a saved llmcpu server and this build with identical settings")
    p.add_argument("--build-mtp", type=int, choices=[1, 3], help="Use a fixed Qwen4 MTP limit on both builds")
    vocab.add_argument("--trim-mtp", type=int, choices=[7,15], help="Compare Q8_0 layouts with cost-based Qwen4 verification lengths")
    p.add_argument("--bf12", action="store_true", help="Compare BF16 lookup with --transpose-mtp 1 through 7")
    p.add_argument("--sliced", action="store_true", help="Compare wide Q8 panels with --transpose-mtp 2 through 7")
    p.add_argument("--twin", action="store_true", help="Compare two-row loops with --transpose-mtp 3")
    vocab.add_argument("--transpose-mtp", type=int, choices=range(1,8), help="Compare Q8_0 activation layouts with up to seven Qwen4 guesses")
    vocab.add_argument("--pipe-mtp", type=int, choices=[1, 3, 7], help="Isolate joined experts with fixed Qwen4 MTP guesses")
    vocab.add_argument("--draft-q40", choices=["full", "recent"], help="Isolate Q4_0 projection in Qwen4 MTP")
    vocab.add_argument("--vocabulary", choices=VOCABULARY, help="Compare original, screened and balanced greedy searches")
    vocab.add_argument("--compare-vocab", dest="vocabulary", nargs="+", choices=VOCABULARY,
                       help="Compare the complete head directly with several different calibrated estimates")
    p.add_argument("--diagonal", action="store_true", help="Pair neighboring Q5/Q8 rows inside each 8-row panel")
    p.add_argument("--routed", action="store_true", help="Apply Inkling expert dictionaries to groups of tokens")
    p.add_argument("--q5", action="store_true", help="Compare Inkling Q5_0 tables alone and in combination")
    p.add_argument("--dense", action="store_true", help="Compare Qwen4 high-byte tables and Q8_0 tiles")
    p.add_argument("--combined", action="store_true", help="Combine packed floats with BF16 or joint expert dictionaries")
    p.add_argument("--tiles", choices=list(TILE_MODES), help="Test two-dimensional Q4_K scheduling on Qwen3.8")
    p.add_argument("--out", type=Path, default=ROOT / "local-runs" / time.strftime("layouts-%Y%m%d-%H%M%S"))
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    if args.report:
        args.report.write_text(render([args.out / f"{name}.json" for name in args.models]), encoding="utf-8")
    else:
        if (min(args.inputs) < 1 or min(args.outputs) < 2 or max(args.inputs)+max(8, max(args.outputs)) > 4096
                or len(set(args.inputs)) != len(args.inputs) or len(set(args.outputs)) != len(args.outputs)):
            p.error("Use distinct input and output lengths that fit within 4096 tokens.")
        if "qwen38" in args.models and min(args.inputs) < 16:
            p.error("Use at least 16 prompt tokens to test Qwen3.8 Q6_K tiles.")
        args.out.mkdir(parents=True, exist_ok=True)
        for name in args.models:
            path = args.out / f"{name}.json"
            if path.exists():
                raise FileExistsError(path)
            data = run(name, args)
            path.write_text(json.dumps(data, indent=2)+"\n", encoding="utf-8")
            validate(data)
