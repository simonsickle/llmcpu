"""Uncached, single-client latency matrix for a local GGUF and a CUDA reference."""
import argparse
import hashlib
import json
import re
from pathlib import Path
import statistics
import time

import weight_cache
from local import (HEAD_DRAFTS, LOOKUP_DRAFTS, MODELS, ROOT, SUFFIX_LIMIT, SUFFIX_MIN, chat, cpu_options,
                   default_proposals, exact_layout, measure, operator_profile, resolve_model, running)


QUESTION = "What is the capital of France? Reply with the city name only."
EXPERT_ENGINES = {"cuda-host": None, "cuda-upload": 0, "cuda-mixed": 0.5, "cuda-compute": 1}
PACKED_SPANS = {"cpu-trim-pack-span-fit": 7, "cpu-trim-pack-span-long-fit": 15, "cpu-block-pack-span-fit": 7,
                "cpu-trim-pack-span-long-fit-margin": 15, "cpu-block-pack-span-fit-margin": 7,
                "cpu-block-pack-span-fit-adaptive": 7, "cpu-block-pack-span-fit-strict": 7,
                "cpu-block-pack-span-fit-odds": 7, "cpu-block-pack-span-fit-strict-odds": 7}
LOOKUP_MIN = {key:16 for key in PACKED_SPANS if "-strict" in key}
SPANS = dict.fromkeys(("cpu-hybrid-span", "cpu-hybrid-span-recent", "cpu-pack-hybrid-fit",
                       "cpu-trim-span-long-recent", *PACKED_SPANS), 511)
PACKED_DRAFTS = {*PACKED_SPANS, "cpu-pack-recent-fit", "cpu-pack-hybrid-fit", "cpu-trim-pack-long-fit", "cpu-block-pack-fit",
                 "cpu-block-pack-fit-margin", "cpu-trim-pack-long-fit-margin"}
# (request-local vocabulary, timing model, fixed maximum)
PROPOSALS = {
    **{key:(True,True,n) for key,n in PACKED_SPANS.items()},
    "cpu-trim-span-long-recent": (True,True,15),
    "cpu-hybrid-span": (False,False,None), "cpu-hybrid-span-recent": (True,False,None),
    "cpu-block-recent-margin": (True,True,7), "cpu-trim-recent-margin": (True,True,7),
    "cpu-block-pack-fit-margin": (True,True,7), "cpu-trim-pack-long-fit-margin": (True,True,15),
    "cpu-seven": (False,False,7), "cpu-budget": (False,True,7),
    "cpu-recent": (True,False,None), "cpu-budget-recent": (True,True,7),
    "cpu-trim": (False,True,7), "cpu-trim-recent": (True,True,7),
    "cpu-trim-long-recent": (True,True,15),
    "cpu-recent-fit": (True,False,None), "cpu-recent-sign": (True,False,None),
    "cpu-recent-quad": (True,False,None), "cpu-trim-recent-fit": (True,True,7),
    "cpu-block-recent-fit": (True,True,7),
    "cpu-pack-recent-fit": (True,False,None), "cpu-pack-hybrid-fit": (True,False,None),
    "cpu-trim-pack-long-fit": (True,True,15), "cpu-block-pack-fit": (True,True,7),
    "cpu-fifteen": (False,False,15), "cpu-budget-long": (False,True,15),
    "cpu-budget-long-recent": (True,True,15),
    "cpu-block": (False,True,7), "cpu-block-recent": (True,True,7),
    "cpu-block-adaptive": (False,True,7), "cpu-block-recent-adaptive": (True,True,7),
}
RECENT_SCREENS = {**dict.fromkeys(PACKED_DRAFTS,"fit"), "cpu-recent-fit":"fit", "cpu-recent-sign":"sign", "cpu-recent-quad":"fit",
                  "cpu-trim-recent-fit":"fit", "cpu-block-recent-fit":"fit"}
QUAD_SCREENS = {"cpu-splice-quad", "cpu-scan-quad", "cpu-recent-quad"}
SPLICE_SCREENS = {"cpu-splice-quad": "fit", "cpu-splice-fit": "fit", "cpu-splice-sign": "sign", "cpu-splice-subspace": "subspace"}
TARGET_SCANS = {**{k:"hybrid" if k in SPANS else "auto" for k in RECENT_SCREENS}, "cpu-scan-quad": "auto", "cpu-scan": "auto", "cpu-scan-fit": "auto", "cpu-hybrid-fit": "hybrid",
                "cpu-scan-subspace": "auto", "cpu-hybrid-subspace": "hybrid"}
SCREENS = {**SPLICE_SCREENS, **RECENT_SCREENS, "cpu-scan-quad":"fit", "cpu-scan-fit":"fit", "cpu-hybrid-fit":"fit",
           "cpu-scan-subspace":"subspace", "cpu-hybrid-subspace":"subspace", "cpu-screen": 4, "cpu-fast-screen": 4, "cpu-screen3": 3, "cpu-subspace": "subspace",
           "cpu-pack-screen3": 3, "cpu-pack-subspace": "subspace",
           "cpu-lattice":"lattice", "cpu-pack-lattice":"lattice",
           "cpu-lattice-sign":"lattice-sign", "cpu-pack-lattice-sign":"lattice-sign",
           "cpu-axis":"axis", "cpu-pack-axis":"axis",
           "cpu-axis-sign":"axis-sign", "cpu-pack-axis-sign":"axis-sign",
           "cpu-affine":"affine", "cpu-pack-affine":"affine",
           "cpu-affine-sign":"affine-sign", "cpu-pack-affine-sign":"affine-sign",
           "cpu-sign": "sign", "cpu-pack-sign": "sign",
           "cpu-sign-mixed": "sign-mixed", "cpu-pack-sign-mixed": "sign-mixed",
           "cpu-fit": "fit", "cpu-pack-fit": "fit",
           "cpu-mixed": "mixed", "cpu-pack-mixed": "mixed"}
PACKED = {"cpu-exact", *PACKED_DRAFTS, *(name for name in SCREENS if name.startswith("cpu-pack-"))}
# (pack wide FP32 weights, expert table format, dense layout)
LAYOUTS = {
    "cpu-upper": (True, False, None), "cpu-palette": (False, "q8", None), "cpu-compact": (True, "q8", None),
    "cpu-palette5": (False, "q5", None), "cpu-palettes": (False, "both", None),
    "cpu-compact-all": (True, "both", None), "cpu-bf12": (False, False, "bf16"),
    "cpu-q8d": (False, False, "q8d"), "cpu-upper-bf12-q8d": (True, False, "bf16-q8d"),
    "cpu-q8x8": (False, False, "q8"), "cpu-bf12-q8x8": (False, False, "both"),
    "cpu-upper-bf12-q8x8": (True, False, "both"),
    "cpu-upper-bf12": (True, False, "bf16"),
    "cpu-joint8": (True, "joint-q8", None), "cpu-joint": (True, "joint", None),
}
ORIGINAL_LAYOUT = (False, False, None)
ENDING = ("Write a practical guide to investigating intermittent slow queries in a database. "
          "Explain each step and include concrete examples.\n\nA practical guide")
CODE = 'def merge_sorted(left, right):\n    """Merge two sorted iterables without modifying either."""\n    '
COPY = """The following is the exact text to copy without changes.
The migration guide recommends that developers upgrade the database before deploying the new version of the service. Start by backing up the production database. Next, apply the migration script and confirm that the new tables exist. Finally, restart the service and check the logs for any errors. Keep the backup until all the checks pass.

Here is the exact same text:
The migration guide recommends that"""
EDIT = ("Rewrite the following code, preserving content and comments. Change row to record everywhere.\n\n" +
        "\n".join(f'def item_{i}(row):\n    """Extract item {i}."""\n    return row["field_{i}"]\n'
                  for i in range(12)) +
        "\nUpdated code:\n\ndef item_0(record):\n")

SERIES = ("Continue writing the code following the pattern used above.\n\n" +
          "\n".join(f'def item_{i}(row):\n    """Extract item {i}."""\n    return row["field_{i}"]\n'
                    for i in range(8)) +
          "\ndef item_8(row):")


def layout(engine, model=None):
    if engine in PACKED:
        if model is None:
            raise ValueError("The exact pack requires a model name")
        return exact_layout(Path(model))
    return LAYOUTS.get(engine, ORIGINAL_LAYOUT)


def layout_evidence(engine, lines, model=None):
    data = "\n".join(lines)
    upper, palette, dense = layout(engine, model)
    for required, kind in ((palette in ("joint", "joint-q8"), "Q8_0"), (palette == "joint", "Q5_0")):
        if (f"llmcpu joint {kind} palette decode" in lines) != required:
            raise ValueError(f"Unexpected joint {kind} table for {engine}")
    for required, pattern, dispatch in (
            (upper, r"llmcpu reversible FP32 [1-9]\d*/", "llmcpu reversible FP32 decode"),
            (palette in ("q8", "both", "joint", "joint-q8"), r"llmcpu mapped Q8_0 palettes [1-9]\d* matrices",
             "llmcpu exact Q8_0 palette decode"),
            (palette in ("q5", "both", "joint"), r"llmcpu mapped Q5_0 palettes [1-9]\d* matrices",
             "llmcpu exact Q5_0 palette decode"),
            (dense in ("bf16", "both", "bf16-q8d"), r"llmcpu mapped dense BF16 [1-9]\d* matrices",
             "llmcpu BF16 high-byte lookup AVX2"),
            (dense in ("q8d", "bf16-q8d"), r"llmcpu mapped dense Q8D [1-9]\d* matrices",
             "llmcpu paired Q8_0 AVX-VNNI"),
            (dense in ("q8", "both"), r"llmcpu mapped dense Q8_0 [1-9]\d* matrices",
             "llmcpu tiled Q8_0 AVX-VNNI")):
        if bool(re.search(pattern, data)) != required or (dispatch in lines) != required:
            raise ValueError(f"Unexpected weight layout for {engine}, expected {dispatch} active={required}")


def pause_mode(engine):
    for mode in ("margin","odds"):
        if engine.endswith("-"+mode):
            return mode
    return engine.endswith("-adaptive")


def validate_proposals(p, args):
    if PACKED_DRAFTS.intersection(args.engines) and "qwen38" in args.models:
        p.error("Fitted search with reversible packing requires Qwen4 or Inkling 2.")
    if any(e.startswith("cpu-trim") for e in args.engines) and "inkling2" in args.models:
        p.error("MTP prefix trimming requires Qwen4 or Qwen3.8.")
    if any(e.startswith("cpu-block") for e in args.engines) and set(args.models)!={"inkling2"}:
        p.error("The DSpark block policies require Inkling 2.")
    if "inkling2" in args.models and any((PROPOSALS[e][2] or 0)>7 for e in PROPOSALS.keys() & set(args.engines)):
        p.error("The fifteen-token comparisons require a Qwen MTP head.")


def operator_evidence(engine, filename, operators, lines):
    """Check active kernels, including when the output layer uses a different packing."""
    if operators is None:
        return
    if engine.partition("-")[0] != "cpu" or operators != operator_profile(filename):
        raise ValueError("Unexpected tuned operator settings")
    required = ["llmcpu grouped KV F16C"]
    if "LLMCPU_RMS" in operators:
        required.extend(("llmcpu RMS norm AVX2 mode 2", "llmcpu expert selection AVX2",
                         "llmcpu row_prefetch AVX-VNNI", "llmcpu Q8_0_stream AVX-VNNI"))
    if "LLMCPU_DELTA_PIPE" in operators:
        required.append("llmcpu pipelined delta AVX2-FMA")
    if "LLMCPU_DEPTH_MIX" in operators:
        required.extend(("llmcpu depth mix AVX2-FMA", "llmcpu four-tap convolution AVX2",
                         "llmcpu dynamic taps AVX2", "llmcpu controller AVX2 mode 3",
                         "llmcpu Q5_0_stream AVX-VNNI"))
    if "LLMCPU_HC_PRE" in operators:
        required.extend(("llmcpu four-stream mixer AVX2", "llmcpu guarded sigmoid AVX2"))
    for trace in required:
        if lines.count(trace) != 1:
            raise ValueError(f"Unexpected tuned CPU dispatch for {filename} on {engine} ({trace})")


def operator_description(records):
    cpu = [r.get("operators") for r in records if r["engine"].partition("-")[0] == "cpu"]
    if not any(cpu):
        return []
    if not all(s == cpu[0] for s in cpu):
        raise ValueError("Cannot mix CPU operator presets for the same model")
    settings = ", ".join(f"`{k.removeprefix('LLMCPU_')}={v}`" for k,v in sorted(cpu[0].items()))
    return ["All CPU variants use the same additional kernels from `--tuned-ops` "
            f"with these `LLMCPU_` settings, {settings}.", ""]


def evidence(engine, lines, model=None):
    data = "\n".join(lines)
    if engine.startswith("cuda"):
        match = re.search(r"offloaded (\d+)/(\d+) layers to GPU", data)
        if not match or int(match[1]) == 0 or match[1] != match[2]:
            raise ValueError("Incomplete CUDA offload")
        if engine in EXPERT_ENGINES:
            share = EXPERT_ENGINES[engine]
            if share is None:
                if ("MoE cache size =" in data or
                        not re.search(r"CPU\S*\s+model buffer size\s*=\s*[\d.]+ MiB", data)):
                    raise ValueError("Missing host expert buffer")
            elif not re.search(rf"MoE cache size =\s*[\d.]+ MiB for [\d.]+ MiB of host experts, {share:.0%} of the misses on the CPU", data):
                raise ValueError("Missing or mismatched expert cache")
    elif engine.startswith("stock"):
        if " stock" not in data or "AVX-VNNI" in data:
            raise ValueError("Invalid stock CPU run")
    elif "AVX-VNNI" not in data:
        raise ValueError("Missing AVX-VNNI dispatch")
    if engine in ("cpu-fast", "cpu-fast-screen") and "block sums" not in data:
        raise ValueError("Missing regrouped prompt dispatch")
    if engine in SCREENS:
        if "llmcpu bounded greedy AVX-VNNI" not in lines:
            raise ValueError("Missing vocabulary screen dispatch")
        if engine in SPLICE_SCREENS or engine in TARGET_SCANS:
            kernel = "four-column" if engine in QUAD_SCREENS else "paired"
            if f"llmcpu {kernel} vocabulary screen AVX-VNNI" not in lines:
                raise ValueError(f"Missing {kernel} vocabulary verification")
        which = SCREENS[engine]
        lattice = which in ("lattice","lattice-sign")
        if ("llmcpu octet lattice AVX-VNNI" in lines) != lattice:
            raise ValueError("Unexpected vocabulary lattice dispatch")
        axis = lattice or which in ("axis","axis-sign")
        if ("llmcpu vocabulary rank-one correction AVX2" in lines) != axis:
            raise ValueError("Unexpected vocabulary axis dispatch")
        affine = axis or which in ("affine","affine-sign")
        if ("llmcpu affine 2-bit screen AVX-VNNI" in lines) != affine:
            raise ValueError("Unexpected affine estimate dispatch")
        if ("llmcpu residual sign screen AVX-VNNI" in lines) != (which in ("sign","sign-mixed","affine-sign","axis-sign","lattice-sign")):
            raise ValueError("Unexpected residual sign dispatch")
        if ("llmcpu 3-bit screen AVX-VNNI" in lines) != (which in (3,"subspace","fit","sign")):
            raise ValueError("Unexpected vocabulary screen width")
        if ("llmcpu fitted vocabulary estimates" in lines) != (affine or which in ("fit","sign")):
            raise ValueError("Unexpected fitted vocabulary estimates")
        if ("llmcpu mixed 3/2-bit screen AVX-VNNI" in lines) != (which in ("mixed","sign-mixed")):
            raise ValueError("Unexpected mixed screen dispatch")
        if ("llmcpu vocabulary subspace rank 8" in lines) != (affine or which in ("subspace","mixed","fit","sign","sign-mixed")):
            raise ValueError("Unexpected vocabulary projection dispatch")
    if engine in LAYOUTS or engine in PACKED:
        layout_evidence(engine, lines, model)
    if engine in TARGET_SCANS and "llmcpu neural target greedy AVX2" not in lines:
        raise ValueError("Missing neural target greedy scan")
    trims=[s for s in lines if s.startswith("llmcpu MTP prefix ")]
    if bool(trims)!=engine.startswith("cpu-trim"):
        raise ValueError("Unexpected MTP prefix selection")
    for line in trims:
        m=re.fullmatch(r"llmcpu MTP prefix (\d+) (\d+)",line)
        if not m or not (0 <= int(m[2]) <= int(m[1]) <= PROPOSALS[engine][2]) or not int(m[1]):
            raise ValueError("Invalid MTP prefix")
    if engine in PROPOSALS:
        recent, budget, cap = PROPOSALS[engine]
        if (("llmcpu recent screened target AVX2" in lines) != (engine in RECENT_SCREENS)
                or any(line.startswith(("llmcpu screen check ", "llmcpu masked reference")) for line in lines)):
            raise ValueError("Incorrect screened candidate history or live shadow")
        caps=[s for s in lines if s.startswith("llmcpu MTP cost cap ")]
        if caps!=([f"llmcpu MTP cost cap {cap}"] if budget and cap and cap>7 else []):
            raise ValueError("Unexpected MTP cost cap")
        if ("llmcpu draft cost window" in lines)!=budget:
            raise ValueError("Unexpected cost-based draft window")
        prefixes=[s for s in lines if s.startswith("llmcpu block prefix ")]
        if bool(prefixes)!=engine.startswith("cpu-block"):
            raise ValueError("Unexpected DSpark block selection")
        for line in prefixes:
            pair=re.fullmatch(r"llmcpu block prefix ([1-7]) ([0-7])",line)
            if not pair or int(pair[2])>int(pair[1]):
                raise ValueError("Invalid DSpark block prefix")
        if ("llmcpu adaptive neural draft" in lines)!=bool(pause_mode(engine)):
            raise ValueError("Unexpected adaptive draft dispatch")
        minimum=[s for s in lines if s.startswith("llmcpu lookup minimum ")]
        if (engine in LOOKUP_MIN or minimum) and engine in SPANS:
            expected=LOOKUP_MIN.get(engine,(cap or (4 if model and Path(model).name==MODELS["inkling2"] else 3))+1)
            if minimum!=[f"llmcpu lookup minimum {expected}"]:
                raise ValueError("Unexpected hybrid lookup minimum")
        odds=[s for s in lines if s.startswith("llmcpu draft odds ")]
        if bool(odds)!=engine.endswith("-odds"):
            raise ValueError("Unexpected draft odds dispatch")
        for line in odds:
            match=re.fullmatch(r"llmcpu draft odds ([01]) (\d+)",line)
            if not match or int(match[2])>127 or (match[1]=="0" and match[2]!="0"):
                raise ValueError("Invalid draft odds decision")
        margin=engine.endswith("-margin")
        decisions=[s for s in lines if s.startswith("llmcpu draft margin ")]
        if (("llmcpu target margin AVX2" in lines)!=margin or bool(decisions)!=margin or
                (margin and not all(any(s.startswith(f"llmcpu draft margin {d} ") for s in decisions) for d in (0,1)))):
            raise ValueError("Missing or unexpected target margin dispatch")
        for line in decisions:
            match=re.fullmatch(r"llmcpu draft margin ([01]) (\d+) ([012])",line)
            if (not match or int(match[2])>63 or
                    (match[1]=="0" and (match[2]!="0" or match[3]!="0"))):
                raise ValueError("Invalid target margin decision")
        mtp = any(s.startswith("llmcpu recent MTP AVX2 ") for s in lines)
        spark = [s for s in lines if s.startswith("llmcpu DSpark recent AVX2 ")]
        if (("llmcpu recent target logits AVX2" in lines)!=recent or (mtp or bool(spark))!=recent or
                (spark and (mtp or {s.rsplit(" ",2)[-2] for s in spark}!={"2304","256"}))):
            raise ValueError("Unexpected recent draft candidate set")
    if (engine=="cpu-extrapolate" or engine in SPANS) and "llmcpu sequence drafter" not in lines:
        raise ValueError("No evidence of the sequence drafter")
    if engine == "cpu-consensus" and "llmcpu suffix vote AVX2" not in lines:
        raise ValueError("Missing consensus draft dispatch")
    if engine == "cpu-hybrid-extend" and "llmcpu hybrid suffix vote AVX2" not in lines:
        raise ValueError("Missing neural extension search")
    if engine == "cpu-hybrid-adaptive" and "llmcpu adaptive neural draft" not in lines:
        raise ValueError("Missing adaptive draft dispatch")
    if engine.removeprefix("cpu-") in weight_cache.PREPARED and "llmcpu mapped " not in data:
        raise ValueError("Missing SSD mapping")


def digest(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def delivered(record, lines, warm):
    """Check delivery count, keep ID hashes and remove the per-token trace from reports."""
    ids = []
    trace = []
    for line in lines:
        if not line.startswith("llmcpu delivered "):
            trace.append(line)
            continue
        match=re.fullmatch(r"llmcpu delivered (\d+)",line)
        if not match or int(match[1]) >= 1048576:
            raise ValueError("Invalid delivered token")
        ids.append(int(match[1]))
    start=warm
    for r in record["trials"]:
        end=start+r["timings"]["predicted_n"]
        if end>len(ids):
            raise ValueError(f"Short token delivery trace at {r['case']} ({end} > {len(ids)})")
        r["output_sha256"]=digest(ids[start:end])
        start=end
    if start!=len(ids):
        raise ValueError("Unexpected extra delivered tokens")
    return trace


def workload(client, size):
    # Build deterministic, tokenizer-specific lengths from a log excerpt.
    # The actual timed request sends text so the runtime pays tokenization cost.
    def tokenize(s):
        return client.json("/tokenize", dict(content=s, add_special=True))["tokens"]

    if size == "code":
        return CODE, tokenize(CODE)
    if size == "copy":
        return COPY, tokenize(COPY)
    if size == "edit":
        return EDIT, tokenize(EDIT)
    if size == "series":
        return SERIES, tokenize(SERIES)
    size = int(size)
    records = "".join(f"Query {i} read {17*i+9} rows from shard {i % 11} in {3+i*i % 997} ms.\n"
                      for i in range(1, size // 8 + 3))
    document = records + ENDING
    source = tokenize(document)
    if size < 1 or len(source) < size:
        raise ValueError("Insufficient source tokens")
    ids = source[-size:]
    text = client.json("/detokenize", dict(tokens=ids))["content"]
    if tokenize(text) == ids:
        return text, ids
    # A SentencePiece suffix can start inside a word. Tokenizing it
    # independently can insert a space or change the first piece.
    # Try nearby text boundaries, keeping the same end of the prompt.
    start = len(document) - len(text)
    tail = min(8, size)
    for shift in [0, *(j for i in range(1, 17) for j in (i, -i))]:
        if not 0 <= start + shift < len(document):
            continue
        candidate = document[start + shift:]
        actual = tokenize(candidate)
        if len(actual) == size and actual[-tail:] == ids[-tail:]:
            return candidate, actual
    raise ValueError(f"Could not construct an exact {size}-token text prompt")


def summary(trials):
    fields = ("wall_s", "ttft_s", "visible_s", "itl_median_ms", "itl_p95_ms")
    if any("itl_max_ms" in t for t in trials):
        if not all("itl_max_ms" in t for t in trials):
            raise ValueError("Incomplete longest-gap samples")
        fields += ("itl_max_ms",)
    stats = {k: statistics.median(t[k] for t in trials) if all(t[k] is not None for t in trials) else None
             for k in fields}
    for k in ("prompt_ms", "predicted_per_second"):
        values = [t["timings"][k] for t in trials]
        stats[k] = statistics.median(values) if None not in values else None
    return stats


def run(model_name, variant, args):
    backend, _, draft = variant.partition("-")
    match_workers = variant == "stock-tuned"
    if match_workers:
        draft = ""
    model = resolve_model(model_name)
    threads, mask = (8, None) if backend == "cuda" else cpu_options(model, args.threads, args.mask)
    extra = ["-lv", "4"]
    host = None
    if variant in EXPERT_ENGINES:
        draft = ""
        share = EXPERT_ENGINES[variant]
        extra += ["--cpu-moe"]
        if share is not None:
            extra += ["--moe-cache-mib", str(args.moe_cache_mib), "--moe-cache-cpu-share", str(share)]
        host = dict(cache_mib=args.moe_cache_mib if share is not None else 0, cpu_share=share)
    weights = "auto"
    if draft in ("mapped", "stream-gguf", "resident", "repack", *weight_cache.PREPARED):
        weights = draft
        draft = ""
    upper, palette, dense = layout(variant, model)
    if variant in LAYOUTS or variant in SCREENS or draft in ("fast", "exact"):
        draft = ""
    if variant in SPLICE_SCREENS:
        draft = "splice"
    draft = "hybrid" if variant == "cpu-hybrid-extend" else TARGET_SCANS.get(variant,draft)
    recent, budget, cap = PROPOSALS.get(variant,(False,False,None))
    block=variant.startswith("cpu-block")
    adaptive=(pause_mode(variant) or args.draft_adaptive) if backend=="cpu" else False
    if variant in SPANS:
        draft = "hybrid"
    elif variant in PROPOSALS or draft == "auto":
        draft = "dspark" if model_name == "inkling2" else "mtp"
    count = cap or args.draft_tokens or default_proposals(model, draft)
    out = args.out / f"{model_name}-{variant}.json"
    if out.exists():
        raise FileExistsError(f"Choose a new --out directory to avoid overwriting {out}")
    print(f"{model_name} {variant}, {threads} threads, mask {mask}", flush=True)
    with running(model, backend, threads, args.ctx, extra=extra, mask=mask,
                 batch_threads=args.batch_threads, batch_mask=args.batch_mask, batch_min=args.batch_min,
                 expert_rows=args.expert_rows, matrix_rows=args.matrix_rows, expert_strip=args.expert_strip,
                 draft=draft or None, draft_tokens=count, draft_min=args.draft_min,
                 ubatch_size=args.ubatch_size, draft_p_min=args.draft_p_min if draft in HEAD_DRAFTS else None,
                 draft_joint=args.draft_joint if backend == "cpu" and draft in HEAD_DRAFTS else None,
                 draft_adaptive=adaptive if draft in HEAD_DRAFTS else False,
                 draft_lookup_min=LOOKUP_MIN.get(variant),
                 draft_recent=recent, draft_budget=budget, draft_block=block, draft_trim=variant.startswith("cpu-trim"), draft_span=SPANS.get(variant), draft_scan=variant in TARGET_SCANS, draft_extend=variant=="cpu-hybrid-extend",
                 draft_rank=args.draft_rank if draft in ("mtp", "hybrid") else None,
                 draft_candidates=args.draft_candidates if draft in ("mtp", "hybrid") else None,
                 draft_keep=args.draft_keep if draft in ("mtp", "hybrid") else None,
                 bench=True, weights=weights, match_workers=match_workers,
                 tuned_ops=args.tuned_ops and backend == "cpu",
                 fast_prefill=variant in ("cpu-fast", "cpu-fast-screen"),
                 lossless_floats=upper, palette_experts=palette, dense_layout=dense,
                 screen_vocab=SCREENS.get(variant,False),screen_quad=variant in QUAD_SCREENS) as c:
        # First request in a fresh process, before any warm-up requests from
        # this script. We never flush system-wide caches.
        first = chat(c, [dict(role="user", content=QUESTION)], 512, display=False, cache=False)
        first["start_to_finish_s"] = time.perf_counter() - c.started
        first["start_to_visible_s"] = first["start_to_finish_s"] - first["wall_s"] + first["visible_s"]
        print(f"  start through chat answer: {first['start_to_finish_s']:.3f}s {first['text'][:60]!r}",
              flush=True)
        record = dict(model=model.name, engine=variant, threads=threads, mask=mask, batch=c.batch,
                      host_experts=host, projection=c.projection, screen_quad=variant in QUAD_SCREENS, draft_budget=budget, draft_block=block, draft_trim=variant.startswith("cpu-trim"), draft_span=SPANS.get(variant), draft_scan=variant in TARGET_SCANS, draft_extend=variant=="cpu-hybrid-extend",
                      checkpoints_disabled=c.checkpoints_disabled,
                      ctx=args.ctx, draft=draft or None, draft_tokens=count if draft else None,
                      draft_min=args.draft_min if draft in (*LOOKUP_DRAFTS, "hybrid") else None,
                      draft_p_min=args.draft_p_min if draft in HEAD_DRAFTS else None,
                      draft_adaptive=adaptive if draft in HEAD_DRAFTS else False,
                      draft_lookup_min=LOOKUP_MIN.get(variant),
                      draft_joint=args.draft_joint if backend == "cpu" and draft in HEAD_DRAFTS else None,
                      ubatch_size=c.ubatch_size, setup_s=c.setup, weights=c.weights, first_chat=first, cells=[])
        cases = [(str(n), steps) for n in args.inputs for steps in args.outputs]
        if args.code:
            cases.append(("code", 96))
        if args.copy:
            cases.append(("copy", 48))
        if args.edit:
            cases.append(("edit", 112))
        if args.series:
            cases.append(("series", 160))
        for size, steps in cases:
            text, ids = workload(c, size)
            if len(ids) + steps > args.ctx:
                raise ValueError(f"Insufficient context for {size} + {steps} tokens")
            trials = []
            for _ in range(args.trials):
                trial = measure(c, text, steps, expected=len(ids))
                trial["output_sha256"] = digest(trial.pop("tokens"))
                del trial["text"]
                trials.append(trial)
            medians = summary(trials)
            rate = f"  decode {medians['predicted_per_second']:.2f} t/s" if steps > 1 else ""
            print(f"  {size} -> {steps}  first {medians['ttft_s']:.3f}s  "
                  f"end {medians['wall_s']:.3f}s{rate}", flush=True)
            record["cells"].append(dict(case=size, input_tokens=len(ids), output_tokens=steps,
                                        input_sha256=digest(ids), median=medians, trials=trials))
    if c.operators:
        record["operators"] = c.operators
        operator_evidence(variant, model.name, c.operators, c.evidence)
    record["runtime"] = c.binary.parent.name
    record["evidence"] = c.evidence
    evidence(variant, c.evidence, model)
    if c.projection and not recent and not any("llmcpu MTP projection rank " in line for line in c.evidence):
        raise RuntimeError("The requested projection did not run")
    if record["draft_adaptive"] and "llmcpu adaptive neural draft" not in c.evidence:
        raise RuntimeError("The requested adaptive drafter did not run")
    if record["draft_joint"] and f"llmcpu draft joint {round(record['draft_joint']*1000)}" not in c.evidence:
        raise RuntimeError("The requested draft stopping rule did not run")
    if c.weights in weight_cache.PREPARED and not any(line.startswith("llmcpu mapped ") for line in c.evidence):
        raise RuntimeError("Missing mapped weight evidence")
    out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", nargs="+", choices=["inkling2", "qwen4", "qwen38"])
    p.add_argument("--engines", nargs="+", default=["stock", "cpu", "cuda"],
                   choices=["stock", "stock-tuned", "cpu", "cuda", "cpu-suffix", "cpu-edit", "cpu-splice", "cpu-consensus", "cpu-extrapolate", "cpu-hybrid-extend", "cpu-auto", "cuda-auto", "cpu-hybrid",
                            "cpu-fast", "cpu-exact", "cpu-scan", *SCREENS, *LAYOUTS, *PROPOSALS,
                            "cpu-mapped", "cpu-stream-gguf", "cpu-resident", "cpu-packed", "cpu-repack",
                            "cpu-stream", "cpu-preload", "cpu-adaptive", *EXPERT_ENGINES])
    p.add_argument("--tuned-ops", action="store_true", help="Use the extra model-specific kernels on every llmcpu CPU variant")
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--threads", type=int)
    p.add_argument("--mask")
    p.add_argument("--batch-threads", type=int)
    p.add_argument("--batch-mask")
    p.add_argument("--ubatch-size", type=int)
    p.add_argument("--batch-min", type=int)
    p.add_argument("--expert-rows", type=int)
    p.add_argument("--matrix-rows", type=int)
    p.add_argument("--expert-strip", type=int)
    p.add_argument("--inputs", type=int, nargs="+", default=[32, 1024])
    p.add_argument("--outputs", type=int, nargs="+", default=[16, 256])
    p.add_argument("--ctx", type=int, default=4096)
    p.add_argument("--draft-p-min", type=float)
    p.add_argument("--draft-adaptive", action="store_true")
    p.add_argument("--draft-joint", type=float)
    p.add_argument("--draft-rank", type=int)
    p.add_argument("--draft-candidates", type=int)
    p.add_argument("--draft-keep", type=int)
    p.add_argument("--moe-cache-mib", type=int, default=2048)
    p.add_argument("--draft-tokens", type=int)
    p.add_argument("--draft-min", type=int, default=SUFFIX_MIN)
    p.add_argument("--code", action="store_true", help="Also test free-form Python completion")
    p.add_argument("--copy", action="store_true", help="Also test a high-reuse copying task")
    p.add_argument("--edit", action="store_true", help="Also test a variable rename with partial reuse")
    p.add_argument("--series", action="store_true", help="Also continue a series of numbered functions")
    p.add_argument("--out", type=Path, default=ROOT / "local-runs" / time.strftime("latency-%Y%m%d-%H%M%S"))
    args = p.parse_args()
    validate_proposals(p, args)
    if PROPOSALS.keys() & set(args.engines):
        if any(v is not None for v in (args.draft_rank,args.draft_joint,args.draft_tokens,args.draft_candidates,
                                        args.draft_p_min,args.draft_keep)) or args.draft_adaptive:
            p.error("The named draft comparisons use their own lengths and acceptance settings.")
    if any(e in EXPERT_ENGINES for e in args.engines) and ("qwen38" in args.models or args.moe_cache_mib < 1):
        p.error("Host expert tests require a sparse model and a positive cache size.")
    if args.draft_rank is not None and ("inkling2" in args.models or not {"cpu-auto", "cpu-hybrid"}.intersection(args.engines)):
        p.error("A draft rank requires a CPU Qwen prediction head.")
    if args.draft_adaptive and not {"cpu-auto", "cpu-hybrid"}.intersection(args.engines):
        p.error("Adaptive drafting requires a CPU neural draft engine.")
    if args.draft_joint is not None and (not 0.001 <= args.draft_joint <= 1 or
                                         not {"cpu-auto", "cpu-hybrid"}.intersection(args.engines)):
        p.error("Use a threshold from 0.001 to 1 with a CPU neural draft engine.")
    if (args.trials < 1 or min(args.inputs) < 1 or min(args.outputs) < 1
            or max(args.inputs) + max(args.outputs) > args.ctx):
        p.error("Check the trial count, positive lengths and available context.")
    if args.draft_p_min is not None and (not 0 <= args.draft_p_min <= 1 or
                                         not any(e in TARGET_SCANS or e.endswith(("-auto", "-hybrid")) for e in args.engines)):
        p.error("Use --draft-p-min between 0 and 1 with a neural draft engine.")
    if args.ubatch_size is not None and not 1 <= args.ubatch_size <= 2048:
        p.error("Use a prompt microbatch of 1-2048 tokens.")
    if not 1 <= args.draft_min <= 32 or (args.draft_tokens is not None and not 1 <= args.draft_tokens <= SUFFIX_LIMIT):
        p.error(f"Use 1-32 matching tokens and 1-{SUFFIX_LIMIT} proposal tokens.")
    neural_cap=7 if "inkling2" in args.models else 15
    if args.draft_tokens and args.draft_tokens > neural_cap and any(
            e in TARGET_SCANS or e.endswith(("-auto", "-hybrid", "-hybrid-extend")) for e in args.engines):
        p.error(f"Use at most {neural_cap} neural proposal tokens with these models.")
    args.out.mkdir(parents=True, exist_ok=True)
    print(args.out, flush=True)
    for engine in args.engines:
        for model in args.models:
            run(model, engine, args)


if __name__ == "__main__":
    main()
