"""Test reversible matrix layouts against the same complete CPU score vectors."""
import argparse
import json
import os
from pathlib import Path
import re
import time
from unittest.mock import patch

from bench_desktop import LAYOUTS, ORIGINAL_LAYOUT, evidence, layout_evidence
from bench_tiles import parse as parse_tile
from check_desktop import compute
from local import ROOT, resolve_model


TILE_MODES = {"prompt": 1, "decode": 2, "both": 3}
BF_PANELS = {"weights": "1", "tokens": "2", "balanced": "3"}
CONTROLLER = {"gate": "1", "rank": "2", "short": "3"}
QSA = {"union": "1", "fullset": "2", "qsa": "3"}
QSA_TILES = {"cache2": "2", "cache4": "4", "cache8": "8"}
CORE_PANELS = {"core16": "1", "core32": "2"}
INPUT_PLANS = {"reuse": "1", "reuse16": "2", "reuse32": "3"}
INKLING_OPS = {
    "depth": ("LLMCPU_DEPTH_MIX", "llmcpu depth mix AVX2-FMA"),
    "planes": ("LLMCPU_DEPTH_PLANES", "llmcpu depth planes AVX2"),
    "pair": ("LLMCPU_PAIR", "llmcpu paired RMS AVX2"),
    "index": ("LLMCPU_GATE_INDEX", "llmcpu indexed tanh AVX2"),
    "conv": ("LLMCPU_CONV4", "llmcpu four-tap convolution AVX2"),
}


def schedule_options(p):
    probe = p.add_mutually_exclusive_group()
    probe.add_argument("--core-groups", nargs="+", help="Compare cores per Q4 and Q5/Q8 expert, e.g. 1x0 0x1 1x1")
    probe.add_argument("--panels", nargs="+", help="Compare Q8_0 tiles such as 64x32x2, shape or carry, long prompts with long, offline layout with stored, or BF16 staging with weights tokens balanced")
    probe.add_argument("--operators", nargs="+",
                       help="RMS work distribution (rows), certified sum (rms), sequential Q5/Q8 dots (stream5 or stream8, optionally with ahead), Q4 metadata (records) or paired nibbles (split), sparse expert selection (router), joined Qwen4 experts (pipe), grouped attention (kv), Qwen4 sparse attention (union, fullset or qsa), cache strips (kv+cache2, kv+cache4 or kv+cache8), Qwen4 panels (long, core16 or core32), shared inputs (reuse, reuse16 or reuse32), Qwen recurrence (delta), Qwen4 four-stream mixing (streams or sigmoid) or Inkling depth, depth+planes, pair, conv, gate, rank, short, gate+index joined by +")


def operator_set(label):
    parts = label.split("+")
    if len(INPUT_PLANS.keys() & set(parts)) > 1:
        raise ValueError("Choose one Q8 input reuse schedule")
    if len((CORE_PANELS.keys() | {"long"}) & set(parts)) > 1:
        raise ValueError("Use one of long, core16 or core32 for Q8 panels")
    if QSA_TILES.keys() & set(parts) and ("kv" not in parts or len(QSA_TILES.keys() & set(parts))!=1):
        raise ValueError("A QSA cache strip needs kv and exactly one of cache2, cache4, cache8")
    if "ahead" in parts and not ({"stream5","stream8"} & set(parts)):
        raise ValueError("Use ahead with stream5 or stream8")
    if "planes" in parts and "depth" not in parts:
        raise ValueError("Use planes with depth to store each depth query in a separate plane")
    if "index" in parts and not (CONTROLLER.keys() & set(parts)):
        raise ValueError("Use index with gate, rank or short to verify the controller tanh")
    if (len(set(parts)) != len(parts) or not set(parts) <= (INKLING_OPS.keys() | CONTROLLER.keys() | QSA.keys() | QSA_TILES.keys() | CORE_PANELS.keys() | INPUT_PLANS.keys() | {"long","rows","rms","records","split","delta","kv","streams","sigmoid","router","pipe","stream5","stream8","ahead"})
            or len(CONTROLLER.keys() & set(parts)) > 1 or len(QSA.keys() & set(parts)) > 1
            or ("streams" in parts and "sigmoid" in parts)
            or ("records" in parts and "split" in parts)
            or ("rows" in parts and "rms" in parts)):
        raise ValueError("Choose distinct operators with at most one implementation each for RMS, QSA and the controller")
    return frozenset(parts)


def groups(plan):
    if not re.fullmatch(r"[01248]x[01248]",plan) or plan == "0x0":
        raise ValueError("Use Q4 cores x Q5/Q8 cores with 1, 2, 4, 8 or 0 to disable a path")
    return plan.split("x")


def modes(name, q5=False, dense=False, combined=False, tiles=None, routed=False, diagonal=False,
          core_groups=None, panels=None, operators=None):
    if operators:
        settings = [operator_set(label) for label in operators]
        if any((q5,dense,combined,tiles,routed,diagonal,core_groups,panels)):
            raise ValueError("Use --operators by itself")
        if name != "inkling2" and any(s & (INKLING_OPS.keys() | CONTROLLER.keys()) for s in settings):
            raise ValueError("Only Inkling 2 uses the depth, conv and controller kernels")
        if name!="inkling2" and any("stream5" in s for s in settings):
            raise ValueError("Q5_0 expert rows require Inkling 2")
        if name not in ("inkling2","qwen4") and any("stream8" in s for s in settings):
            raise ValueError("Sequential Q8_0 strips require Qwen4 or Inkling 2")
        if name != "qwen4" and any("pipe" in s for s in settings):
            raise ValueError("Only Qwen4 uses joined Q4_K experts")
        if name not in ("qwen4","inkling2") and any("router" in s for s in settings):
            raise ValueError("Expert routing requires a sparse model")
        if name != "qwen4" and any(s & (QSA.keys() | QSA_TILES.keys() | CORE_PANELS.keys() | INPUT_PLANS.keys() | {"long"}) for s in settings):
            raise ValueError("Use the QSA indexer and Q8 panel presets with Qwen4")
        if name != "qwen4" and any(s & {"streams","sigmoid"} for s in settings):
            raise ValueError("Four-stream mixing applies to Qwen4 only")
        if name not in ("qwen4","qwen38") and any("delta" in s for s in settings):
            raise ValueError("Only Qwen4 and Qwen3.8 use the gated delta recurrence")
        if len(set(settings)) != len(operators):
            raise ValueError("Choose distinct operator combinations")
        return ["cpu"]+["cpu-op-"+label for label in operators]
    if core_groups or panels:
        options = core_groups or panels
        if (q5 or dense or combined or tiles or routed or diagonal or (core_groups and panels) or
                len(set(options)) != len(options) or name not in ("qwen4", "inkling2")):
            raise ValueError("Compare one schedule at a time with distinct settings on Inkling 2 or Qwen4")
        if panels:
            if name != "qwen4":
                raise ValueError("Use the panel experiment with Qwen4")
            if all(p in BF_PANELS for p in panels):
                return ["cpu"]+["cpu-stage-"+p for p in panels]
            if tuple(panels) == ("stored",):
                return ["cpu","cpu-q8x8","cpu-q8d"]
            if tuple(panels) == ("long",):
                return ["cpu","cpu-panel-long"]
            for setting in panels:
                if setting not in ("shape","carry"):
                    parse_tile("q8",setting)
            return ["cpu"]+["cpu-panel-"+p for p in panels]
        for setting in core_groups:
            _, raw = groups(setting)
            if name == "qwen4" and raw != "0":
                raise ValueError("Qwen4 has Q4_K experts only. Use a second field of zero.")
        return ["cpu"]+["cpu-cores-"+p for p in core_groups]
    if diagonal:
        if name not in ("inkling2", "qwen4") or q5 or dense or combined or tiles or routed:
            raise ValueError("Compare diagonal panel packing alone on Inkling 2 or Qwen4")
        return ["cpu", "cpu-diagonal"]
    if routed:
        if name != "inkling2" or q5 or dense or combined or tiles:
            raise ValueError("Compare batched expert lookups alone on Inkling 2")
        return ["cpu", "cpu-joint8", "cpu-routed8", "cpu-routed"]
    if tiles:
        if tiles not in TILE_MODES or q5 or dense or combined or name != "qwen38":
            raise ValueError("Compare Q4_K scheduling alone on Qwen3.8")
        return ["cpu", "cpu-tiles-" + tiles]
    if combined:
        if q5 or dense or name not in ("qwen4", "inkling2"):
            raise ValueError("Use --combined alone with Qwen4 or Inkling 2")
        if name == "inkling2":
            return ["cpu", "cpu-compact", "cpu-joint8", "cpu-joint"]
        return ["cpu", "cpu-upper", "cpu-bf12", "cpu-upper-bf12"]
    if dense:
        if name != "qwen4" or q5:
            raise ValueError("Dense layouts require Qwen4")
        return ["cpu", "cpu-bf12", "cpu-q8x8", "cpu-bf12-q8x8"]
    if q5:
        if name != "inkling2":
            raise ValueError("Q5_0 expert layouts require Inkling 2")
        return ["cpu", "cpu-palette5", "cpu-palettes", "cpu-compact-all"]
    if name == "qwen38":
        return ["cpu", "cpu-fold6"]
    return ["cpu", "cpu-upper", "cpu-palette", "cpu-compact"] if name == "inkling2" else ["cpu", "cpu-upper"]


def kernel_env(kind, tiles=None, panels=None):
    # Isolate a single change. A schedule comparison keeps Q6 folding on
    # in both arms. All other experiments control it explicitly.
    split = TILE_MODES[tiles] if tiles and kind == "cpu-tiles-" + tiles else 0
    q4, raw = groups(kind[10:]) if kind.startswith("cpu-cores-") else ("0","0")
    adaptive = kind == "cpu-panel-shape"
    long_input = kind == "cpu-panel-long"
    carry = kind == "cpu-panel-carry" or long_input
    schedule = parse_tile("q8",kind[10:]) if kind.startswith("cpu-panel-") and not (adaptive or carry) else None
    diagonal = kind == "cpu-diagonal" or panels and panels[0] not in BF_PANELS and panels[0] not in ("long","stored")
    stage = BF_PANELS[kind[10:]] if kind.startswith("cpu-stage-") else "0"
    env = dict(LLMCPU_UPPER="0", LLMCPU_BLOCK_SUM="0", LLMCPU_BF_PANEL=stage,
                LLMCPU_Q8_DUAL="0", LLMCPU_Q8_TRANSPOSE="0", LLMCPU_Q8_TWIN="0", LLMCPU_Q8_SLICE="0", LLMCPU_BF12_GROUP="0",
                LLMCPU_DIRECT_Q4=q4, LLMCPU_DIRECT_RAW=raw,
                LLMCPU_Q8_TILES="2" if adaptive else "1" if schedule else "0",
                LLMCPU_DIAGONAL="5" if long_input else "3" if diagonal else "0", LLMCPU_K_CHUNK="1" if carry else "0",
                LLMCPU_JOINT_BATCH="7" if kind.startswith("cpu-routed") else "0",
                LLMCPU_FOLD6="1" if tiles or kind == "cpu-fold6" else "0", LLMCPU_Q4_TILES=str(split))
    if schedule:
        env.update(zip(("LLMCPU_Q8_TILE_ROWS","LLMCPU_Q8_TILE_TOKENS","LLMCPU_Q8_TILE_TAIL"),
                       map(str,schedule)))
    chosen = operator_set(kind[7:]) if kind.startswith("cpu-op-") else set()
    if "long" in chosen:
        env.update(LLMCPU_DIAGONAL="5", LLMCPU_K_CHUNK="1")
    env["LLMCPU_Q8_REUSE"] = next((INPUT_PLANS[k] for k in chosen if k in INPUT_PLANS), "0")
    env["LLMCPU_Q8_CORES"] = next((CORE_PANELS[k] for k in chosen if k in CORE_PANELS), "0")
    if env["LLMCPU_Q8_CORES"] != "0":
        env["LLMCPU_K_CHUNK"] = "1"
    env["LLMCPU_QSA_TILE"] = next((QSA_TILES[k] for k in chosen if k in QSA_TILES), "0")
    env["LLMCPU_QSA"] = next((QSA[k] for k in chosen if k in QSA), "0")
    for name, (key, _) in INKLING_OPS.items():
        env[key] = "1" if name in chosen else "0"
    env["LLMCPU_CTRL"] = next((CONTROLLER[c] for c in chosen if c in CONTROLLER), "0")
    env["LLMCPU_GROUPED_KV"] = "1" if "kv" in chosen else "0"
    env["LLMCPU_HC_PRE"] = "2" if "sigmoid" in chosen else "1" if "streams" in chosen else "0"
    env["LLMCPU_DELTA_PIPE"] = "1" if "delta" in chosen else "0"
    env["LLMCPU_STREAM_ROWS"] = str(int("stream8" in chosen)+2*int("stream5" in chosen)+4*int("ahead" in chosen))
    env["LLMCPU_Q4_PIPE"] = "1" if "pipe" in chosen else "0"
    env["LLMCPU_TOP_K"] = "1" if "router" in chosen else "0"
    env["LLMCPU_Q4_RECORDS"] = "2" if "split" in chosen else "1" if "records" in chosen else "0"
    env["LLMCPU_RMS"] = "2" if "rms" in chosen else "1" if "rows" in chosen else "0"
    return env


def data_modes(data):
    return modes(data["model"], data.get("q5", False), data.get("dense", False),
                 data.get("combined", False), data.get("tiles"), data.get("routed", False),
                 data.get("diagonal", False), data.get("core_groups"), data.get("panels"), data.get("operators"))


def storage(kind):
    return kind.replace("cpu-routed", "cpu-joint")


def layout_dispatch(kind, lines, tiles=None, panels=None, prompt=None):
    evidence(storage(kind), lines)
    layout_evidence(storage(kind), lines)
    if panels == ["stored"] and prompt and prompt>1:
        channel = {"cpu-q8x8":"tiled","cpu-q8d":"paired"}.get(kind)
        if channel and f"llmcpu {channel} Q8_0 prompt AVX-VNNI" not in lines:
            raise ValueError(f"Missing offline Q8 prompt path for {kind}")
    fold_evidence(kind, lines, tiles)
    config = kernel_env(kind,tiles,panels)
    if lines.count("llmcpu row_prefetch AVX-VNNI") != int(bool(int(config["LLMCPU_STREAM_ROWS"])&4)):
        raise ValueError(f"Incorrect weight prefetch dispatch for {kind}")
    for bits,flag in ((8,1),(5,2)):
        active = bool(int(config["LLMCPU_STREAM_ROWS"]) & flag)
        if lines.count(f"llmcpu Q{bits}_0_stream AVX-VNNI") != int(active):
            raise ValueError(f"Missing or unexpected Q{bits}_0 streaming projection in {kind}")
    for name, (key, trace) in INKLING_OPS.items():
        if lines.count(trace) != int(config[key]):
            raise ValueError(f"Unexpected {name} kernel for {kind}")
    if lines.count("llmcpu dynamic taps AVX2") != int(config["LLMCPU_CONV4"]):
        raise ValueError(f"Missing or unexpected dynamic convolution in {kind}")
    pipeline = [line for line in lines if line.startswith("llmcpu Q4_K expert pipeline ")]
    if pipeline != ["llmcpu Q4_K expert pipeline AVX-VNNI 1"] * int(config["LLMCPU_Q4_PIPE"]):
        raise ValueError(f"Incorrect Q4_K expert pipeline for {kind}")
    if lines.count("llmcpu expert selection AVX2") != int(config["LLMCPU_TOP_K"]):
        raise ValueError(f"Unexpected expert selection for {kind}")
    tile = config["LLMCPU_QSA_TILE"]
    cache = [line for line in lines if line.startswith("llmcpu QSA cache strip ")]
    if cache != ([] if tile=="0" else [f"llmcpu QSA cache strip {tile} heads"]):
        raise ValueError(f"Missing or unexpected QSA cache strip for {kind}")
    qsa = int(config["LLMCPU_QSA"])
    for level, trace in enumerate(("compact pool union", "full pool set", "bounded mask F16C"), 1):
        if lines.count("llmcpu QSA "+trace) != int(qsa >= level):
            raise ValueError(f"Missing or unexpected QSA {trace} for {kind}")
    if lines.count("llmcpu grouped KV F16C") != int(config["LLMCPU_GROUPED_KV"]):
        raise ValueError(f"Unexpected grouped KV implementation for {kind}")
    if lines.count("llmcpu pipelined delta AVX2-FMA") != int(config["LLMCPU_DELTA_PIPE"]):
        raise ValueError(f"Unexpected pipelined state update for {kind}")
    mixer = int(config["LLMCPU_HC_PRE"])
    checks = [s for s in lines if s.startswith("llmcpu sigmoid check ")]
    if (lines.count("llmcpu four-stream mixer AVX2") != int(mixer>0)
            or lines.count("llmcpu guarded sigmoid AVX2") != int(mixer==2)
            or len(checks) != int(mixer==2)):
        raise ValueError(f"Unexpected stream mixer or sigmoid for {kind}")
    if checks:
        m = re.fullmatch(r"llmcpu sigmoid check ready (\d+\.\d+) ms",checks[0])
        if not m or float(m[1]) <= 0:
            raise ValueError(f"Missing complete sigmoid check for {kind}")
    records = int(config["LLMCPU_Q4_RECORDS"])
    copies = [s for s in lines if s.startswith("llmcpu repacked ") and "Q4_K records" in s]
    if (len(copies) != int(records != 0) or lines.count("llmcpu Q4_K records AVX-VNNI") != int(records == 1)
            or lines.count("llmcpu Q4_K split AVX-VNNI") != int(records == 2)):
        raise ValueError(f"Unevidenced or unexpected Q4 record kernel for {kind}")
    if records:
        m = re.fullmatch(r"llmcpu repacked ([1-9]\d*) Q4_K records, ([1-9]\d*) bytes, (\d+\.\d+) ms",copies[0])
        if not m or int(m[1])*1152 > int(m[2]) or float(m[3]) <= 0:
            raise ValueError(f"Invalid Q4 record allocation for {kind}")
    ctrl = config["LLMCPU_CTRL"]
    index = [s for s in lines if s.startswith("llmcpu gate index ")]
    if len(index)!=int(config["LLMCPU_GATE_INDEX"]):
        raise ValueError(f"Missing or unexpected tanh calibration for {kind}")
    if index:
        m = re.fullmatch(r"llmcpu gate index ready (\d+) exceptions (\d+\.\d+) ms",index[0])
        if not m or int(m[1])>32768 or float(m[2])<=0:
            raise ValueError(f"No usable tanh index for {kind}")
    active = [s for s in lines if s.startswith("llmcpu controller AVX2 mode ")]
    if active != ([] if ctrl == "0" else ["llmcpu controller AVX2 mode "+ctrl]):
        raise ValueError(f"Unexpected controller kernel for {kind}")
    short = [s for s in lines if s.startswith("llmcpu compact controller ")]
    if ((ctrl == "3" and (len(short) != 1 or not re.fullmatch(r"llmcpu compact controller [1-9]\d* matrices",short[0])))
            or (ctrl != "3" and short)):
        raise ValueError(f"Unexpected short projection storage for {kind}")
    rms = config["LLMCPU_RMS"]
    active = [s for s in lines if s.startswith("llmcpu RMS norm AVX2 mode ")]
    if active != ([] if rms == "0" else ["llmcpu RMS norm AVX2 mode "+rms]):
        raise ValueError(f"Unexpected RMS norm kernel for {kind}")
    for key, label in (("LLMCPU_DIRECT_Q4","Q4_K"), ("LLMCPU_DIRECT_RAW","raw")):
        group = config[key]
        traces = [s for s in lines if s.startswith(f"llmcpu direct {label} expert group ")]
        if traces != ([] if group == "0" else [f"llmcpu direct {label} expert group {group}"]):
            raise ValueError(f"Unexpected {label} expert assignment for {kind}")
    traces = [s for s in lines if s.startswith("llmcpu 2D Q8_0 AVX-VNNI ")]
    expected = []
    if config["LLMCPU_Q8_TILES"] == "1":
        r,t,h = parse_tile("q8",kind[10:])
        expected = [f"llmcpu 2D Q8_0 AVX-VNNI {r}x{t} tail {h}"]
    elif config["LLMCPU_Q8_TILES"] == "2":
        expected = ["llmcpu 2D Q8_0 AVX-VNNI shape"]
    if traces != expected:
        raise ValueError(f"Unexpected Q8_0 panel size for {kind}")
    if config["LLMCPU_DIAGONAL"]=="5" and (prompt is None or prompt < 1):
        raise ValueError("Missing input width for the long-prompt threshold")
    use_long = config["LLMCPU_DIAGONAL"]=="5" and prompt>=256
    reuse = config["LLMCPU_Q8_REUSE"]
    hits = [s for s in lines if s.startswith("llmcpu Q8 reused input panel mode ")]
    if reuse != "0" and (prompt is None or prompt < 192):
        raise ValueError("Use at least 192 input tokens to exercise the Q8 input queue")
    if hits != ([f"llmcpu Q8 reused input panel mode {reuse}"] if reuse != "0" else []):
        raise ValueError(f"Missing or unexpected Q8 input reuse for {kind}")
    mode = config["LLMCPU_Q8_CORES"]
    per_core = mode != "0"
    traces = [s for s in lines if s.startswith("llmcpu Q8 per-core panels mode ")]
    if traces != ([f"llmcpu Q8 per-core panels mode {mode}"] if per_core else []):
        raise ValueError(f"Missing or unexpected per-core panels for {kind}")
    if ("llmcpu diagonal prompt AVX-VNNI" in lines) != (use_long or per_core or config["LLMCPU_DIAGONAL"]=="3"):
        raise ValueError(f"Unexpected diagonal dispatch for {kind}")
    if lines.count("llmcpu carried K panel AVX-VNNI") != int(use_long or per_core or kind=="cpu-panel-carry"):
        raise ValueError(f"Unexpected K partition for {kind}")
    stage = config["LLMCPU_BF_PANEL"]
    logs = [s for s in lines if s.startswith("llmcpu staged BF16 prompt ")]
    if logs != ([] if stage == "0" else [f"llmcpu staged BF16 prompt {stage}"]):
        raise ValueError(f"Unexpected BF16 staging for {kind}")
    used = "llmcpu joint routed batch" in lines or "llmcpu joint ordered prompt" in lines
    if used != kind.startswith("cpu-routed"):
        raise ValueError(f"Unexpected batched expert dictionary for {kind}")


def fold_evidence(kind, lines, tiles=None):
    used = any(re.fullmatch(r"llmcpu folded Q6_K tiled prompt (?:AVX2|AVX-VNNI|AVX-512 VNNI)"
                            r" \d+x\d+ (fma|separate)( tail \d+)?", line)
               for line in lines)
    if used != bool(tiles or kind == "cpu-fold6"):
        raise ValueError(f"Unexpected folded Q6_K prompt dispatch for {kind}")
    split = any(re.fullmatch(r"llmcpu 2D Q4_K AVX-VNNI \d+x\d+ tail \d+", line) for line in lines)
    if split != bool(tiles and kind == "cpu-tiles-" + tiles):
        raise ValueError(f"Unexpected Q4_K schedule for {kind}")


def check_run(data):
    runs = data["runs"]
    if [r["variant"] for r in runs] != data_modes(data):
        raise ValueError("Incomplete layout comparison")
    reference = runs[0]
    for r in runs:
        kind = r["variant"]
        layout_dispatch(kind, r["evidence"], data.get("tiles"), data.get("panels"), data["prefix"])
        if (data.get("tiled_prompt") and data["prefix"] > 1 and
                LAYOUTS.get(kind, ORIGINAL_LAYOUT)[2] in ("q8", "both") and
                "llmcpu tiled Q8_0 prompt AVX-VNNI" not in r["evidence"]):
            raise ValueError("Missing packed Q8_0 prompt kernel")
        if (r["prefix"] != data["prefix"] or r["positions"] != 64 or r["width"] < 1 or
                r["logits"] != r["width"]*64 or r["different_rows"] or r["different_top"]):
            raise ValueError(f"Changed or incomplete scores for {kind}")
        for key in ("prefix_sha256", "input_sha256", "top_sha256", "logits_sha256"):
            if not re.fullmatch("[0-9a-f]{64}", r[key]) or r[key] != reference[key]:
                raise ValueError(f"Different {key} for {kind}")
        for key in ("threads", "batch_threads", "width", "weights", "expert_rows", "expert_strip",
                    "batch_min", "matrix_rows"):
            if r[key] != reference[key]:
                raise ValueError(f"Unmatched {key} for {kind}")


def compare(name, prefix, q5=False, dense=False, combined=False, tiles=None, routed=False, diagonal=False,
            core_groups=None, panels=None, operators=None):
    model = resolve_model(name)
    runs = []
    for variant in modes(name, q5, dense, combined, tiles, routed, diagonal, core_groups, panels, operators):
        upper, palette, layout = LAYOUTS.get(storage(variant), ORIGINAL_LAYOUT)
        with patch.dict(os.environ, kernel_env(variant, tiles, panels)):
            run, rows = compute(model, "tuned", 1, prefix, upper=upper, palette=palette, dense=layout)
        layout_dispatch(variant, run["evidence"], tiles, panels, prefix)
        if not runs:
            reference = rows
        run.update(variant=variant, different_rows=sum(a[1] != b[1] for a, b in zip(rows, reference, strict=True)),
                   different_top=sum(a[0] != b[0] for a, b in zip(rows, reference, strict=True)))
        print(f"{name} {variant}, prefix {prefix}, {run['logits']:,} scores, "
              f"{run['different_rows']} changed rows, {run['different_top']} changed choices", flush=True)
        runs.append(run)
    return dict(model=name, prefix=prefix, q5=q5, dense=dense, combined=combined, tiles=tiles, routed=routed,
                diagonal=diagonal, core_groups=core_groups, panels=panels, operators=operators,
                tiled_prompt=dense, runs=runs)


def describe_layouts(variants):
    """Explain only the mechanisms exercised by this set of trials."""
    variants = set(variants)-{"cpu"}
    names = {v.removeprefix("cpu-") for v in variants}
    ops = {op for name in names if name.startswith("op-") for op in name[3:].split("+")}
    notes = []
    if any(n.startswith(("upper","compact","joint","routed")) for n in names):
        notes.append("Upper omits the zero low halves of eligible FP32 weights and restores them before arithmetic.")
    if any(n.startswith(("palette","compact")) for n in names):
        notes.append("Palette and palette5 store Q8_0 and Q5_0 experts with reversible lookup tables. "
                     "Palettes includes both. Compact adds upper to palette. Compact-all adds upper to both.")
    if any(n.startswith(("joint","routed")) for n in names):
        notes.append("Joint8 combines upper with one dictionary per Q8_0 expert for both coefficients and scales. "
                     "Joint includes Q5_0 as well.")
    if any(n.startswith("routed") for n in names):
        notes.append("Routed8 and routed also use the corresponding joint dictionaries on groups of prompt tokens.")
    if any("bf12" in n for n in names):
        notes.append("BF12 stores BF16 high bytes with reversible lookup tables.")
    if any("q8d" in n for n in names):
        notes.append("Q8D interleaves two neighboring stripes offline and reuses an eight-byte activation broadcast.")
    if any("q8x8" in n for n in names):
        notes.append("Q8x8 groups eight rows of Q8_0 coefficients and scales for vectorized dot products.")
    if "fold6" in names or any(n.startswith("tiles-") for n in names):
        notes.append("Fold6 multiplies each signed Q6_K code by its group scale once per prompt tile.")
    if any(n.startswith("tiles-") for n in names):
        notes.append("Tiles changes the Q4_K work allocation. Both runs use Fold6.")
    if "diagonal" in names:
        notes.append("Diagonal shares each Q5/Q8 activation broadcast between neighboring rows.")
    if any(n.startswith("cores-") for n in names):
        notes.append("Cores labels give workers per Q4_K expert followed by workers per Q5/Q8 expert. "
                     "Zero keeps the reference schedule for that format.")
    if any(n.startswith("stage-") for n in names):
        notes.append("Stage labels identify the BF16 operand widened once per tile. "
                     "Balanced retains tokens through width 512 and weights for wider matrices.")
    if INPUT_PLANS.keys() & ops:
        notes.append("Reuse visits consecutive output strips for the same 32-token input panel. "
                     "Workers keep the last prepared panel within one matrix call. Reuse16 and "
                     "reuse32 also give E-cores groups of 16 or 32 output rows, while P-cores can "
                     "claim up to 64 rows at once. Each trace requires an actual reuse.")
    if CORE_PANELS.keys() & ops:
        notes.append("Core16 and core32 use diagonal Q8_0 panels on P-cores except for eight inputs "
                     "at widths 1,024 through 2,304. There they pack the inputs. On E-cores they "
                     "pack inputs in full groups of eight up to 16 or 32 tokens respectively. "
                     "All other E-core cases keep the original panel. The presets require a hybrid "
                     "processor with CPUID leaf 1A. Wide diagonal products use 96-block segments.")
    if "panel-long" in names or "long" in ops:
        notes.append("Long packs diagonal Q8_0 panels for batches of at least 256 tokens, with "
                     "96-block segments for wide matrices. The control uses the standard ordered panel.")
    if any(n.startswith("panel-") and n not in ("panel-carry","panel-long") for n in names):
        notes.append("Panel labels specify the maximum rows, tokens and tail jobs per worker for Q8_0. "
                     "Shape selects the strip by matrix dimensions and input length. Both sides use diagonal packing.")
    if "panel-carry" in names:
        notes.append("Carry retains all partial sums across 96-block chunks for wide Q8_0 dot products. "
                     "Both the control and candidate use diagonal packing.")
    if ops & QSA_TILES.keys():
        notes.append("Cache2, cache4 and cache8 share a 32-cell strip across eight query tokens and "
                     "the indicated number of heads. Every query keeps its own mask and online softmax.")
    if ops & QSA.keys():
        notes.append("Union pads only the maximum possible union of distinct Qwen4 pools and query tails.")
        if "fullset" in ops or "qsa" in ops:
            notes.append("Fullset also skips sorting when all pools fit. The mask still decides visibility.")
        if "qsa" in ops:
            notes.append("QSA adds a finite-range test. If all pools fit and all unmasked scores are "
                         "guaranteed finite, only the original attention mask needs to be widened.")
    for key, explanation in (
        ("depth","Depth computes the weighted combination of prior Inkling states without copying them."),
        ("planes","Planes stores each mixed query as a contiguous matrix for the next operation."),
        ("pair","Pair normalizes controller inputs directly into the two halves of the projection input."),
        ("conv","Conv accumulates four successive convolution inputs in registers."),
        ("pipe","Pipe keeps each selected Qwen4 expert on one worker through gate, up, activation and down at decode."),
        ("rows","Rows distributes RMS normalization across all tensor rows."),
        ("rms","RMS also requires both endpoints of an error interval to round to the same float "
               "before accepting a parallel sum of squares."),
        ("gate","Gate fuses two tanh calls with the residual mix."),
        ("rank","Rank combines the gate with both 64-wide projections."),
        ("short","Short uses the same fused projections and omits zero low bits from eligible weights during decode."),
        ("index","Index computes tanh with AVX2 after checking all eligible FP32 magnitudes against the "
                 "local scalar function. Possible exceptions use the scalar call."),
        ("records","Records rearranges four six-bit Q4_K fields into three bytes in a separate RAM copy "
                   "for generation. The original prompt mapping stays intact."),
        ("split","Split pairs nibbles from two Q4_K rows at one input coordinate. A full-byte dot minus the "
                 "low-nibble dot recovers the other row. Its decode copy includes the same compact scale records."),
        ("kv","KV widens each cached half-precision vector once for two or three query heads. "
              "The attention partitions and per-head FP32 reduction order stay fixed."),
        ("ahead","Ahead prefetches two weight lines 1,536 bytes ahead within each worker strip."),
        ("stream5","Stream5 processes contiguous Q5_0 rows with one prepared activation and exact integer offsets."),
        ("stream8","Stream8 applies the same sequential traversal to Q8_0 with an unsigned offset of 128."),
        ("streams","Streams groups four residual streams in contiguous strips with scalar expf and vector mixing."),
        ("sigmoid","Sigmoid adds a guarded polynomial and a one-time comparison with the local scalar "
                   "library on both signs of every binary32 magnitude in [2⁻¹², 32)."),
        ("router","Router takes the minimum of eight independent maxima, selects every score at or "
                  "above it, and uses the original full sort if any winning order is ambiguous."),
        ("delta","Delta combines a recurrent state update with the next token’s key projection. "
                 "The order of the individual FP32 dot products stays fixed.")):
        if key in ops:
            notes.append(explanation)
    return " ".join(notes)


def render(folder):
    records = [json.loads(file.read_text(encoding="utf-8")) for file in sorted(folder.glob("*.json"))]
    lines = ["# Bitwise checks for CPU matrix operations", "",
             "The baseline uses the original weight layouts. All variants process the same prefix "
             "then feed the same 64 continuation tokens, one at a time. The checker hashes every FP32 score, "
             "including losing vocabulary entries, and requires evidence that each requested kernel ran. "
             "The reported comparisons use the stored GGUF as their starting point.", "",
             describe_layouts(k for data in records for k in data_modes(data)), "",
             "Regrouped prompt sums and vocabulary screening are disabled.", "",
             "| Model | Prefix | Layout | Scores | Changed rows | Changed top IDs |",
             "|---|---:|---|---:|---:|---:|"]
    total = 0
    for data in records:
        check_run(data)
        for run in data["runs"][1:]:
            total += run["logits"]
            lines.append(f"| {data['model']} | {data['prefix']} | {run['variant']} | {run['logits']:,} | "
                         f"{run['different_rows']} | {run['different_top']} |")
    if not total:
        raise ValueError("Missing reversible weight comparisons")
    lines += ["", f"All {total:,} paired scores matched bit for bit. Layouts at a given prefix reuse the "
              "same reference logits. The results cover these prompts, models and CPU build.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", nargs="+", choices=["inkling2", "qwen4", "qwen38"])
    p.add_argument("--prefixes", nargs="+", type=int, default=[32, 248, 509])
    schedule_options(p)
    p.add_argument("--diagonal", action="store_true", help="Pair neighboring Q5/Q8 rows inside each 8-row panel")
    p.add_argument("--routed", action="store_true", help="Apply Inkling expert dictionaries to groups of tokens")
    p.add_argument("--q5", action="store_true", help="Compare Inkling Q5_0 tables alone and with the other layouts")
    p.add_argument("--dense", action="store_true", help="Compare Qwen4 high-byte tables and Q8_0 tiles")
    p.add_argument("--combined", action="store_true", help="Combine packed floats with BF16 or joint expert dictionaries")
    p.add_argument("--tiles", choices=list(TILE_MODES), help="Test two-dimensional Q4_K scheduling on Qwen3.8")
    p.add_argument("--out", type=Path, default=ROOT / "local-runs" / time.strftime("exact-%Y%m%d-%H%M%S"))
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    if args.report:
        args.report.write_text(render(args.out), encoding="utf-8")
    else:
        if any(n < 1 or n > 8128 for n in args.prefixes):
            p.error("Use prefix lengths between 1 and 8128 tokens.")
        if "qwen38" in args.models and min(args.prefixes) < 16:
            p.error("Use at least 16 prompt tokens to test Qwen3.8 Q6_K tiles.")
        args.out.mkdir(parents=True, exist_ok=True)
        for model in args.models:
            for length in args.prefixes:
                path = args.out / f"{model}-p{length:03d}.json"
                if path.exists():
                    raise FileExistsError(path)
                result = compare(model, length, args.q5, args.dense, args.combined, args.tiles, args.routed, args.diagonal,
                                 args.core_groups, args.panels, args.operators)
                path.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
                check_run(result)
