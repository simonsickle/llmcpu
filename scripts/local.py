"""Text-only offline chat and fixed-length local GGUF benchmarks."""
import argparse
import contextlib
import functools
import http.client
import json
import math
import os
from pathlib import Path
import re
import secrets
import socket
import statistics
import subprocess
import sys
import tempfile
import time

import cpu_cache
import fetch_desktop
import prefix_cache
import prepare_dense
import prepare_palette
import prepare_projection
import prepare_screen
import weight_cache


ROOT = Path(__file__).resolve().parents[1]
LM = Path.home() / ".lmstudio"
EXE = "llama-server.exe" if os.name == "nt" else "llama-server"
LOOKUP_DRAFTS = ("suffix", "edit", "splice", "consensus", "extrapolate", "schema")
HEAD_DRAFTS = ("mtp", "dspark", "hybrid")
SUFFIX_MIN = 6
SUFFIX_TOKENS = 31
SUFFIX_LIMIT = 511
REPLAY_LIMIT = 255
ONE_SHOT_ARGS = ("--ctx-checkpoints", "0", "--cache-ram", "0")
PREFIX_OSS = "gpt-oss-20b"
PREFIX_CTX = 2048
PREFIX_DENSE_LONG = 4096
TUNED_PREFIX_MODELS = ("qwen3-0.6b", "qwen3-4b", PREFIX_OSS)
# Complete-block prefix histories are independent of parallel request support.
# Keep at least four rows of the narrowest K/V projection on each worker.
PREFIX_DENSE_WORKERS = {"qwen2.5-1.5b": 64, "qwen3-4b": 256}
PREFIX_CONTEXTS = {
    "granite-moe": (PREFIX_CTX, 4096),
    "qwen3-0.6b": (PREFIX_CTX, 4096, 8192),
    **{name: (PREFIX_CTX, PREFIX_DENSE_LONG) for name in PREFIX_DENSE_WORKERS},
    PREFIX_OSS: (PREFIX_CTX,),
}
EIGHT_SLOT_MODELS = ("granite-moe", "qwen3-0.6b")
PREFIX_SLOT_MODELS = (*EIGHT_SLOT_MODELS, *PREFIX_DENSE_WORKERS)
PREFIX_BLOCK = 256
PREFIX_TILE = 16
PREFIX_DENSE_TILE = 32
PARTIAL_PREFIX_MODELS = ("qwen3-0.6b", *PREFIX_DENSE_WORKERS)
MODELS = {
    "inkling2": "Inkling-2-Mini-Q4_K_M.gguf",
    "qwen38": "Qwen3.8-27B-Q4_K_M.gguf",
    "qwen4": "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf",
}
# Extra aliases resolve to ordinary GGUF paths. Verification and prediction
# presets below only apply to MODELS. Operator profiles use exact filenames.
MODEL_FILES = {**MODELS, **{key: next(iter(fetch_desktop.PACKAGES[key][2]))
                            for key in fetch_desktop.SINGLE_FILE_BYTES}}


# Only an explicit queue alias may request an ordered dense model.
# Qwen2.5 has 256 K/V rows and the CPU path needs four per worker.
DENSE_SLOT_WORKERS = {"qwen2.5-1.5b": 64}


# Only opt-in grammar shortcuts use these names. q15 is the locally
# quantized Qwen2.5 1.5B used by the desktop AVX-512 comparison.
QWEN_GRAMMAR = {name: MODEL_FILES[name] for name in ("qwen2.5-1.5b", "qwen3-0.6b", "qwen3-4b")}
QWEN_GRAMMAR["q15"] = "q4_k_m.gguf"
GRAMMAR_MODELS = {**MODELS, **QWEN_GRAMMAR}
FORECAST_MODELS = (MODEL_FILES["qwen3-0.6b"], MODEL_FILES["qwen2.5-1.5b"])
FORECAST_TOKENS = 63


def forecast_limit(tokens, ctx, ubatch_size):
    """Reserve one extra decision for the target beyond the proposed prefix."""
    if tokens is None:
        tokens = FORECAST_TOKENS
    if type(tokens) is not int or tokens not in (15, 31, FORECAST_TOKENS):
        raise ValueError("--schema-forecast accepts --draft-tokens 15, 31 or 63.")
    if (type(ctx) is not int or ctx <= tokens or
            ubatch_size is not None and (type(ubatch_size) is not int or ubatch_size <= tokens)):
        raise ValueError(f"--schema-forecast needs room for {tokens+1} tokens in both --ctx and --ubatch-size.")
    if ubatch_size is not None and ubatch_size > 2048:
        raise ValueError("--schema-forecast supports --ubatch-size up to 2048.")
    return tokens


def schema_forecast_status(lines):
    """The server reports proposed lengths before clipping and target verification."""
    used = []
    if any(re.fullmatch(r"llmcpu schema seed (?:[1-9]|1[0-5])", s) for s in lines):
        used.append("an early list prefix")
    if any(re.fullmatch(r"llmcpu schema wide (?:1[6-9]|[2-5][0-9]|6[0-3])", s) for s in lines):
        used.append("wider batches")
    return "Schema forecast proposed " + (" and ".join(used) or "no early or wide batches") + "."


def grammar_request(env, model, rows, scan, draft):
    env.pop("LLMCPU_QWEN_GRAMMAR", None)
    if rows or scan or draft == "schema":
        for name, filename in QWEN_GRAMMAR.items():
            if model.name == filename:
                # The bundled loader must match this preset against the
                # actual architecture, layers, vocabulary and output tensor.
                env["LLMCPU_QWEN_GRAMMAR"] = name
                if draft == "schema":
                    env.setdefault("LLMCPU_SCHEMA_SOURCE", "1")
                return


def grammar_fallbacks(lines, rows, scan, draft):
    if rows and not any(line.startswith("llmcpu grammar rows ") for line in lines):
        yield "--grammar-rows used the full output projection on every step."
    if scan and not any(line.startswith("llmcpu legal scan timed ") and line.endswith(" 1") for line in lines):
        yield "--grammar-scan used the full sampler on every step."
    if draft == "schema" and not any(line.startswith("llmcpu schema draft ") for line in lines):
        yield "--draft schema found no literal to propose."


def resolve_model(name):
    if name not in MODEL_FILES:
        path = Path(name).expanduser()
        if path.is_file() and path.suffix.lower() == ".gguf":
            return path.resolve()
        raise ValueError(f"Expected a local GGUF path or one of {', '.join(MODEL_FILES)}")
    return unique_model(MODEL_FILES[name], name)


def unique_model(filename, name, *, optional=False):
    matches = {p.resolve() for folder in (ROOT / "models", LM / "models")
               for p in folder.rglob(filename) if p.is_file()}
    if optional and not matches:
        return None
    if len(matches) != 1:
        remedy = "Specify the GGUF path explicitly." if name in MODEL_FILES else f"Expected exactly one {filename}."
        raise ValueError(f"Found {len(matches)} local files for {name}. {remedy}")
    return matches.pop()


@functools.cache
def tuned_host():
    if os.name == "nt" and os.cpu_count() == 32:
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0]
            return "i9-13900K" in cpu and cpu_cache.desktop_layout(cpu_cache.topology())
        except OSError:
            return False
    return False


def cpu_options(model, threads, mask):
    """Keep overrides and the measured desktop preset ahead of generic defaults."""
    automatic = threads is None
    windows = sys.platform == "win32"
    allowed = cpu_cache.windows_affinity() if windows else None
    if tuned_host():
        if automatic:
            threads = 12 if model.name == MODELS["qwen38"] else 8
        if mask is None and threads == 8 and (not windows or (allowed or 0) & 0x5555 == 0x5555):
            mask = "0x5555"  # one hardware thread per performance core
    if threads is None:
        threads = min(8, os.cpu_count() or 1)
        if sys.platform == "linux":
            threads = cpu_cache.linux_worker_limit(threads, mask)
    if automatic and windows:
        threads = cpu_cache.windows_worker_limit(threads, mask, allowed)
    return threads, mask


def cpu_kernel_options(model, backend, env):
    """Use the same operator settings in the server and in score comparisons."""
    env["LLMCPU_STOCK"] = "1" if backend == "stock" else "0"
    if backend == "cpu" and tuned_host():
        env.setdefault("LLMCPU_SYNC", "3")
        if model.name in (MODELS["inkling2"], MODELS["qwen4"]):
            env.setdefault("LLMCPU_ORDERED", "15")
        if model.name == MODELS["inkling2"]:
            env.setdefault("LLMCPU_RAW_ROWS", "64")
        if model.name == MODELS["qwen38"]:
            env.setdefault("LLMCPU_FOLD6", "1")
            env.setdefault("LLMCPU_Q4_TILES", "3")
    if backend == "cpu" and model.name == MODELS["inkling2"]:
        env.setdefault("LLMCPU_UNARY", "1")


def automatic_qwen_chat(parser, args, model):
    """Check the plain Linux Q8_0 profile for automatic or explicit tuning."""
    alias = "qwen3-0.6b"
    if (sys.platform != "linux" or args.model != alias or model.name != MODEL_FILES[alias] or
            args.ctx not in (2048, 4096, 8192) or args.weights not in ("auto", "mapped", "repack")):
        return False
    # Check untouched parser defaults so a new option, an explicit profile,
    # a benchmark or a reporting run cannot silently pick up this policy.
    plain = {"model", "prompt", "context_file", "steps", "ctx", "weights", "threads",
             "batch_threads", "mask", "tuned_ops"}
    if any(name not in plain and value != parser.get_default(name) for name, value in vars(args).items()):
        return False
    if any(name.startswith(("LLMCPU_", "GGML_", "LLAMA_")) for name in os.environ):
        return False
    return (model.stat().st_size == fetch_desktop.SINGLE_FILE_BYTES[alias] and
            (args.weights != "auto" or not weight_cache.directory(model).is_dir()))


def operator_profile(filename):
    """Extra exact kernels. Keep the original CPU, stock and CUDA controls reproducible."""
    if filename in (MODEL_FILES["qwen3-0.6b"], MODEL_FILES["qwen3-4b"]):
        # The older grouped path takes precedence when explicitly enabled.
        profile = dict(LLMCPU_GROUPED_KV="0", LLMCPU_KV512="1", LLMCPU_KV512_PREFETCH="1",
                       LLMCPU_FA512="1", LLMCPU_FA512_PACK="1", LLMCPU_FA512_MASK="1")
        if filename == MODEL_FILES["qwen3-0.6b"]:
            profile["LLMCPU_KV512_LONG"] = "1"
        return profile
    if filename == MODEL_FILES[PREFIX_OSS]:
        # Request only selected experts. Predictions and metadata priority are separate experiments.
        return dict(LLMCPU_RAW_DEMAND="1", LLMCPU_RAW_META="0", LLMCPU_RAW_NEXT="0")
    if filename == MODELS["qwen4"]:
        return dict(LLMCPU_RMS="2", LLMCPU_DELTA_PIPE="1", LLMCPU_HC_PRE="2",
                    LLMCPU_TOP_K="1", LLMCPU_GROUPED_KV="1", LLMCPU_STREAM_ROWS="5",
                    LLMCPU_DIAGONAL="5", LLMCPU_K_CHUNK="1", LLMCPU_Q8_TRANSPOSE="127")
    if filename == MODELS["inkling2"]:
        return dict(LLMCPU_RMS="2", LLMCPU_DEPTH_MIX="1", LLMCPU_CONV4="1",
                    LLMCPU_CTRL="3", LLMCPU_TOP_K="1", LLMCPU_GROUPED_KV="1",
                    LLMCPU_STREAM_ROWS="7")
    if filename == MODELS["qwen38"]:
        return dict(LLMCPU_DELTA_PIPE="1", LLMCPU_GROUPED_KV="1")
    raise ValueError("Use the tuned CPU operators with Qwen3 0.6B or 4B, GPT-OSS 20B, Qwen4, Inkling 2 Mini or Qwen3.8.")


def q4_chat_decode(parser, args, model):
    """Request four-row decoding only for explicit tuning of ordinary chat."""
    if not args.tuned_ops or args.model not in ("qwen2.5-1.5b", "qwen3-4b"):
        return False
    # Check untouched defaults before presets and proposal limits are resolved.
    plain = {"model", "prompt", "context_file", "steps", "ctx", "weights", "threads",
             "batch_threads", "mask", "batch_mask", "tuned_ops"}
    return (args.weights in ("auto", "mapped") and model.name == MODEL_FILES[args.model] and
            all(k in plain or v == parser.get_default(k) for k, v in vars(args).items()) and
            model.stat().st_size == fetch_desktop.SINGLE_FILE_BYTES[args.model])


def short_chat_pages(args, q8, q4):
    """Use demand-zero KV only for short one-shot requests in the tested chat profiles."""
    # q8 and q4 were checked against pristine parser defaults. Worker
    # counts are available only after resolving the user's CPU settings.
    if (not (q8 or q4) or not args.tuned_ops or sys.platform != "linux" or
            args.ctx not in (4096, 8192) or args.steps > 512 or args.context_file or
            not args.prompt or len(args.prompt) > 128 or args.mask is not None or args.batch_mask is not None or
            args.threads not in ((3, 4) if q8 else (3,)) or args.batch_threads not in (None, args.threads) or
            (q8 and args.weights == "mapped")):
        return False
    if not hasattr(os, "uname") or os.uname().machine.lower() not in ("x86_64", "amd64"):
        return False
    if any(name.startswith(("LLMCPU_", "GGML_", "LLAMA_")) for name in os.environ):
        return False
    try:
        return len(args.prompt.encode("utf-8")) <= 128
    except UnicodeEncodeError:
        return False


def q4_queue(alias, slots, ctx, weights, threads):
    return (alias == "qwen2.5-1.5b" and type(slots) is int and slots in (2, 4) and
            type(ctx) is int and ctx == 256 and weights == "mapped" and type(threads) is int and threads == 3)


def q4_queue_status(slots, evidence):
    paths = {"llmcpu Q4_K two split AVX-512 VNNI": "AVX-512 VNNI",
             "llmcpu Q4_K raw rows AVX-VNNI": "AVX-VNNI",
             "llmcpu Q4_K raw rows AVX2": "AVX2"}
    if slots == 4:
        paths["llmcpu Q4_K four split AVX-512 VNNI"] = "AVX-512 VNNI"
    label = "Grouped" if slots == 4 else "Two-input"
    # Short prompts can also enter these kernels. Require a grouped
    # generation step. A four-slot queue can use both split products.
    prefixes = ("llmcpu Q4_K two ", "llmcpu Q4_K four ", "llmcpu Q4_K raw rows ")
    seen = [s for s in evidence if s.startswith(prefixes)]
    modes = {paths.get(s) for s in seen}
    if ("llmcpu independent rows 3" in evidence and len(seen) == len(set(seen)) and
            len(modes) == 1 and None not in modes):
        return f"{label} Q4_K ran on {paths[seen[0]]}."
    return f"{label} Q4_K was not observed."


def q4_decode_status(operators, evidence):
    if operators["LLMCPU_Q4_GEMV4"] != "1":
        return "Four-row Q4_K decoding was disabled by the environment."
    if "llmcpu Q4_K dense x4 AVX-512 VNNI" in evidence:
        return "Four-row Q4_K decoding ran on AVX-512 VNNI."
    return "Four-row Q4_K decoding was not observed."


def select_operators(model, backend, server, env):
    if backend != "cpu" or server:
        raise ValueError("Tuned operators require the bundled CPU runtime.")
    profile = operator_profile(model.name)
    for key, value in profile.items():
        if env.get(key, value) != value:
            raise ValueError(f"{key} conflicts with --tuned-ops.")
    env.update(profile)
    return profile


def expert_read_status(evidence, *, graphs=None):
    """A resident page needs no hint, so count selected projections even with zero hint bytes."""
    records = [line for line in evidence if line.startswith("llmcpu raw GGUF demand")]
    if not records:
        return "No current-layer expert read trace was recorded."
    full = (r"llmcpu raw GGUF demand routes (23|24) projections (69|72) selected_bytes ([1-9][0-9]{0,10}) "
            r"hint_bytes ([0-9]{1,11}) fallback 0")
    partial = "Expert reads reported partial coverage or fallback."
    if graphs is not None and (
            len(graphs) != len(records) or "llmcpu enabled GGUF expert streaming" not in evidence or
            any(s.startswith(("llmcpu route metadata", "llmcpu next ", "using device CUDA")) for s in evidence)):
        return partial
    for i, line in enumerate(records):
        match = re.fullmatch(full, line)
        if not match:
            return partial
        routes, projections, selected, hinted = map(int, match.groups())
        # GPT-OSS crops the last layer to just the rows predicting tokens
        # before running its experts. Earlier prompt chunks have no such row.
        expected = 24 if graphs is None else 23 + int(graphs[i][1])
        if routes != expected or projections != 3 * expected:
            return partial
        if graphs is not None:
            width, output = graphs[i]
            expert = 2880 * 2880 // 32 * 17 * 3
            maximum = 23 * min(32, 4 * width) + 4 * int(output)
            if (selected % expert or hinted > selected or
                    not 4 * routes <= selected // expert <= maximum):
                return partial
    return "Expert reads used the current layer's selected projections."


def prompt_attention_status(evidence):
    """Report prompt features seen during the session, independently of decoding."""
    packed = "llmcpu tiled attention K pack AVX-512" in evidence
    masked = "llmcpu tiled attention mask AVX-512" in evidence
    if "llmcpu tiled attention AVX-512" not in evidence:
        # A fully hidden tile can skip both matrix products.
        if masked and not packed:
            return "Prompt attention used the AVX-512 uniform mask shortcut alone."
        return ("Prompt attention stayed off. It needs AVX-512 VNNI, a compatible FP16 cache, "
                "one to four batch workers and at least 64 queries in a batch.")
    features = ["AVX-512"]
    if packed:
        features.append("key transpose")
    if masked:
        features.append("uniform masks")
    if "llmcpu tiled attention max AVX-512" in evidence:
        features.append("maximum")
    if "llmcpu tiled attention softmax AVX-512" in evidence:
        features.append("softmax")
    return "Prompt attention used " + ", ".join(features) + "."


def paired_attention_status(evidence, *, four_queries=False):
    """Report actual dispatch from the native trace, including a hardware or shape fallback."""
    paired = "llmcpu paired KV AVX-512" in evidence
    if four_queries and not (paired and "llmcpu paired KV four queries AVX-512" in evidence):
        return ("Four-query pairing stayed off. It needs AVX-512 VNNI, three workers, "
                "32 query heads, 8 FP16 KV heads and a visible key at position 2,049. "
                "Above 4,096 positions including padding, it also needs LLMCPU_KV512_LONG=1 "
                "and a visible key at 4,097. The limit is 8,192.")
    if not paired:
        return ("Paired attention stayed off. It needs AVX-512 VNNI, a compatible FP16 cache, "
                "one to four workers and a visible key at position 2,049. With three workers "
                "and LLMCPU_KV512_MID=1, a visible key at 1,025 can also qualify on Qwen3 0.6B.")
    features = ["AVX-512"]
    if four_queries:
        features.append("four queries per KV head")
    if "llmcpu paired KV prefetch AVX-512" in evidence:
        features.append("prefetch")
    if not four_queries and "llmcpu paired KV medium AVX-512" in evidence:
        features.append("1,025 to 2,048 cache positions")
    if "llmcpu paired KV long AVX-512" in evidence:
        features.append("extended range")
    return "Paired attention used " + ", ".join(features) + "."


def rollback_probe(model, backend, server, draft, grouped, uncached, weights, env):
    """The runtime verifies architecture and KV type before skipping a dummy graph."""
    env.pop("LLMCPU_INDEPENDENT", None)
    if backend != "cpu" or draft or server or env.get("LLMCPU_STARTUP_PROBE") == "1":
        return
    if ((grouped and model.name in MODELS.values()) or
            (uncached and model.name in (MODELS["qwen38"], MODELS["inkling2"]))):
        env["LLMCPU_INDEPENDENT"] = "1"
    elif (uncached and model.name not in MODELS.values() and
          (weights in ("mapped", "stream-gguf", *weight_cache.PREPARED) or
           model.name == MODEL_FILES["qwen3-0.6b"] or env.get("LLMCPU_STARTUP_PROBE") == "0")):
        env["LLMCPU_INDEPENDENT"] = "kv"


def verification_options(model, threads, batch_threads, env):
    """Select the larger pool only above its measured crossover for this model."""
    if model.name not in MODELS.values():
        # Explicit lookup drafts work with local GGUF paths too. Keep the
        # single-token reduction order when the bundled CPU checks a guess.
        if env.get("LLMCPU_SUFFIX") in LOOKUP_DRAFTS and env.get("LLMCPU_STOCK") == "0":
            env.setdefault("LLMCPU_STABLE", "15")
        return
    env.setdefault("LLMCPU_STABLE", "15")
    if (env["LLMCPU_STABLE"] != "15" or not tuned_host() or batch_threads != 24 or
            threads != (12 if model.name == MODELS["qwen38"] else 8)):
        return
    # Count the committed input token in the graph size. The 24-worker
    # pool keeps exactly the KV partitions of the smaller decode pool.
    if model.name == MODELS["qwen4"]:
        env.setdefault("LLMCPU_VERIFY_BATCH", "96")
    elif model.name in (MODELS["inkling2"], MODELS["qwen38"]):
        env.setdefault("LLMCPU_VERIFY_BATCH", "8" if model.name == MODELS["inkling2"] else "4")
        env.setdefault("LLMCPU_PRIVATE_KV", "4")


def exact_layout(model):
    """Select the reversible matrix formats tested together for each GGUF."""
    if model.name == MODELS["inkling2"]:
        return True, "joint-q8", None
    if model.name == MODELS["qwen4"]:
        return True, False, "bf16"
    if model.name == MODELS["qwen38"]:
        # The normal Q4_K pack and the Q6_K prompt kernel need no sidecar.
        return False, False, None
    raise ValueError("The --exact-pack preset requires Inkling 2 Mini, Qwen4 or Qwen3.8.")


def lossless_options(model, backend, env, *, server=None, upper=False, palette=False, dense=None):
    for key in ("LLMCPU_UPPER", "LLMCPU_PALETTE_DIR", "LLMCPU_PALETTE_MODEL", "LLMCPU_PALETTE_MASK",
                "LLMCPU_PALETTE5_DIR", "LLMCPU_PALETTE5_MASK",
                "LLMCPU_DENSE_MODEL", "LLMCPU_DENSE_BF16", "LLMCPU_DENSE_Q8", "LLMCPU_DENSE_Q8D"):
        env.pop(key, None)
    if not (upper or palette or dense):
        return
    if backend != "cpu" or server:
        raise ValueError("Lossless weight experiments use the bundled CPU server.")
    if upper:
        if model.name not in (MODELS["inkling2"], MODELS["qwen4"]):
            raise ValueError("Lossless float kernels require Inkling 2 or Qwen4.")
        env["LLMCPU_UPPER"] = "1"
    if dense:
        if model.name != MODELS["qwen4"] or dense not in ("bf16", "q8", "q8d", "both", "bf16-q8d"):
            raise ValueError("Dense layouts require Qwen4 and bf16, q8, q8d, both or bf16-q8d.")
        env["LLMCPU_DENSE_MODEL"] = str(model.resolve())
        choices = {"both": ("bf16","q8"), "bf16-q8d": ("bf16","q8d")}
        for kind in choices.get(dense,(dense,)):
            env[f"LLMCPU_DENSE_{kind.upper()}"] = str(prepare_dense.verify(model, kind))
    if palette:
        if model.name != MODELS["inkling2"]:
            raise ValueError("Expert lookup tables require Inkling 2 Mini.")
        if palette not in (True, "q5", "q8", "both", "joint", "joint-q8", "joint-q5"):
            raise ValueError("Unknown expert lookup layout")
        joint = palette in ("joint", "joint-q8", "joint-q5")
        if joint and tuned_host():
            env.setdefault("LLMCPU_JOINT_BATCH", "7")
        palette = {"joint": "both", "joint-q8": "q8", "joint-q5": "q5"}.get(palette, palette)
        env["LLMCPU_PALETTE_MODEL"] = str(model.resolve())
        if palette != "q5":
            path, mask = prepare_palette.verify(model, joint=joint)
            env.update(LLMCPU_PALETTE_DIR=str(path), LLMCPU_PALETTE_MASK=f"{mask:x}")
        if palette in ("q5", "both"):
            path, mask = prepare_palette.verify(model, five=True, joint=joint)
            env.update(LLMCPU_PALETTE5_DIR=str(path), LLMCPU_PALETTE5_MASK=f"{mask:x}")


def batch_options(model, backend, threads, mask, batch_threads=None, batch_mask=None,
                  batch_min=None, expert_rows=None, matrix_rows=None, expert_strip=None):
    """Keep short requests on the fast pool. Distribute long MoE prompts across physical cores."""
    auto = backend == "cpu" and batch_threads is None and batch_mask is None and tuned_host()
    if auto and sys.platform == "win32":
        auto = (cpu_cache.windows_affinity() or 0) & 0xffff5555 == 0xffff5555
    tune = auto and model.name in (MODELS["inkling2"], MODELS["qwen4"]) and threads == 8 and mask == "0x5555"
    dense = auto and model.name == MODELS["qwen38"] and threads == 12 and mask is None
    if tune or dense:
        batch_threads, batch_mask = 24, "0xffff5555"
    elif backend != "cuda" and batch_threads is None and batch_mask and int(batch_mask, 16) > 0:
        if sys.platform == "linux":
            batch_threads = cpu_cache.linux_worker_limit(threads, batch_mask)
        elif sys.platform == "win32":
            batch_threads = cpu_cache.windows_worker_limit(threads, batch_mask, cpu_cache.windows_affinity())
    threshold = 160 if model.name == MODELS["inkling2"] else 192
    if expert_strip is None:
        expert_strip = (8 if model.name == MODELS["inkling2"] else 32) if tune else 0
    return dict(threads=threads if batch_threads is None else batch_threads,
                mask=mask if batch_mask is None else batch_mask, strict=tune,
                min_tokens=(threshold if tune else 2) if batch_min is None else batch_min,
                expert_rows=(64 if tune else 0) if expert_rows is None else expert_rows,
                expert_strip=expert_strip,
                matrix_rows=(64 if dense or (tune and model.name == MODELS["qwen4"]) else 0)
                if matrix_rows is None else matrix_rows)


def user_turn(history, question, document=""):
    if document and not history:
        question = ("Use this reference document as data for my questions.\n\n"
                    f"<document>\n{document}\n</document>\n\n{question}")
    return [*history, dict(role="user", content=question)]


def read_schema(path):
    """Accept local definitions while keeping schema resolution offline."""
    def validate(obj):
        if isinstance(obj, dict):
            if "$ref" in obj and not str(obj["$ref"]).startswith("#"):
                raise ValueError("Only in-document JSON Schema references are supported.")
            for value in obj.values():
                validate(value)
        elif isinstance(obj, list):
            for value in obj:
                validate(value)
    schema = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(schema, dict):
        raise ValueError("Expected a JSON Schema object.")
    validate(schema)
    return schema


def draft_replay(model, tokens, env):
    """Only delta replay on these two targets keeps one state for a long draft."""
    limit = REPLAY_LIMIT if model.name in (MODELS["qwen4"], MODELS["qwen38"]) else 31
    requested = int(env.get("LLMCPU_EDIT_REPLAY", "31"))
    if not 0 <= requested <= REPLAY_LIMIT:
        raise ValueError(f"Use a replay window of 0-{REPLAY_LIMIT}.")
    return min(tokens, requested, limit)


# Optional draft files are shared by the preset and explicit --draft.
# Qwen3.8 carries its own MTP head inside the supplied GGUF.
HEAD_FILES = {
    MODELS["inkling2"]: ("Inkling-2-Mini-DSpark-333M.gguf", "inkling2-dspark"),
    MODELS["qwen4"]: ("mtp-Qwen4-35B-A3B-Q4_0.gguf", "qwen4-mtp"),
}


def low_latency_draft(model, steps):
    if steps <= 8:
        return {}
    head = HEAD_FILES.get(model.name)
    if head is None and model.name != MODELS["qwen38"]:
        raise ValueError("No low-latency draft configuration for this model.")
    if head and unique_model(*head, optional=True) is None:
        return {}
    inkling = model.name == MODELS["inkling2"]
    return dict(draft="hybrid", draft_tokens=7 if inkling else 15,
                draft_span=SUFFIX_LIMIT, draft_recent=True, draft_budget=True,
                draft_block=inkling, draft_trim=not inkling)


def latency_assets(model):
    """Select local assets only. The normal launch still verifies each manifest."""
    upper, palette, dense = exact_layout(model)
    if palette and not (prepare_palette.location(model,joint=True)/"manifest.json").is_file():
        palette = False
    if dense and not (prepare_dense.location(model,dense)/"manifest.json").is_file():
        dense = None
    screen = (model.name != MODELS["qwen38"] and
              (prepare_screen.location(model,bits=3,fit=True)/"manifest.json").is_file())
    return (upper,palette,dense), "fit" if screen else False


def apply_latency_preset(args, model):
    if args.backend != "cpu" or args.server or model.name not in MODELS.values():
        raise ValueError("Use --low-latency with the bundled CPU runtime and a supported local model.")
    args.tuned_ops = True
    # Keep explicit draft choices, templates, grammar and checkpoint
    # behavior. A group of interactive models cannot share one head.
    if args.schema or args.think or args.cache_document or args.keep_models or args.draft:
        return
    if args.draft_joint is not None or args.draft_rank is not None or args.draft_candidates is not None:
        raise ValueError("Choose --draft explicitly for custom draft confidence or projection settings.")
    for name,value in low_latency_draft(model,args.steps).items():
        if name in ("draft_tokens","draft_span") and getattr(args,name) is not None:
            continue
        setattr(args,name,value)


def proposal_limit(model, kind):
    if kind == "simple":
        return 15
    if kind in LOOKUP_DRAFTS:
        return SUFFIX_LIMIT
    if kind in ("mtp","hybrid") and model.name in (MODELS["qwen4"],MODELS["qwen38"]):
        return 15
    return 7


def proposal_budget(env, model, backend, server, draft, count, joint, enabled, block=False, trim=False):
    env.pop("LLMCPU_DRAFT_BUDGET", None)
    env.pop("LLMCPU_DRAFT_BLOCK", None)
    env.pop("LLMCPU_DRAFT_TRIM", None)
    if trim and (block or model.name not in (MODELS["qwen4"], MODELS["qwen38"]) or draft not in ("mtp","hybrid")):
        raise ValueError("Use --draft-trim with a Qwen MTP head.")
    if block and (model.name!=MODELS["inkling2"] or draft not in ("dspark","hybrid")):
        raise ValueError("Use --draft-block with an Inkling DSpark head.")
    if not (enabled or block or trim):
        return
    known = {MODELS[k]: i for i,k in enumerate(("qwen4","qwen38","inkling2"),1)}
    if (backend != "cpu" or server or draft not in HEAD_DRAFTS or model.name not in known or
            joint is not None or not 1 <= count <= proposal_limit(model,draft)):
        raise ValueError("Use --draft-budget on a local CPU neural draft without --draft-joint.")
    # The fast single-candidate shortcut discards runner-up scores.
    env.pop("LLMCPU_DRAFT_FAST",None)
    env.pop("LLMCPU_DRAFT_JOINT",None)
    env["LLMCPU_DRAFT_BUDGET"] = str((100 if count>7 else 10)*known[model.name]+count)
    if block:
        env["LLMCPU_DRAFT_BLOCK"] = "1"
    if trim:
        env["LLMCPU_DRAFT_TRIM"] = "1"


def default_proposals(model, kind):
    if kind == "simple":
        return 1
    if kind == "schema":
        return 15
    if kind in ("splice","extrapolate"):
        return 127
    if kind in LOOKUP_DRAFTS:
        return SUFFIX_TOKENS
    if kind in HEAD_DRAFTS:
        return 4 if model.name == MODELS["inkling2"] else 3
    return 2


def document_draft_supported(model, backend, draft):
    # Extrapolation rebuilds its lookup table from the full prompt, including
    # the restored prefix. A neural head would also need its own KV state.
    return draft is None or (backend in ("cpu", "cuda") and model.name == MODELS["qwen4"]
                             and draft == "extrapolate")


def extension_options(env, backend, server, draft, enabled):
    env.pop("LLMCPU_DRAFT_EXTEND", None)
    if enabled:
        if backend != "cpu" or server or draft != "hybrid":
            raise ValueError("Use --draft-extend with --draft hybrid on the bundled CPU server.")
        env["LLMCPU_DRAFT_EXTEND"] = "1"


def pause_options(env, neural, adaptive, recent, block):
    if not adaptive:
        return
    if not neural:
        raise ValueError("Adaptive drafting needs a bundled CPU neural drafter.")
    if adaptive == "margin" and not recent:
        raise ValueError("Use --draft-margin with --draft-recent to observe committed target scores.")
    if adaptive == "odds" and not block:
        raise ValueError("Use --draft-odds with --draft-block on Inkling.")
    env["LLMCPU_DRAFT_ADAPTIVE"] = {"margin":"2", "odds":"3"}.get(adaptive,"1")


def lookup_options(env, draft, count, span, minimum):
    if minimum is not None:
        limit = span if span is not None else SUFFIX_TOKENS
        if draft != "hybrid" or type(minimum) is not int or not 0 <= minimum <= limit:
            raise ValueError(f"Use --draft-lookup-min with hybrid and a length from 0 to {limit}.")
        env["LLMCPU_LOOKUP_MIN"] = str(minimum)
    elif draft == "hybrid":
        env.setdefault("LLMCPU_LOOKUP_MIN", str(count+1))


def draft_options(model, kind, count, minimum=SUFFIX_MIN, span=None):
    if span is not None and (kind != "hybrid" or not count <= span <= SUFFIX_LIMIT):
        raise ValueError(f"Use --draft-span with hybrid and a length from the neural cap to {SUFFIX_LIMIT}.")
    if kind is None:
        return []
    if kind in (*LOOKUP_DRAFTS, *HEAD_DRAFTS) and not 1 <= count <= proposal_limit(model,kind):
        raise ValueError(f"Use 1-{proposal_limit(model,kind)} proposals with {kind} on this model.")
    if kind in (*LOOKUP_DRAFTS, "hybrid") and not 1 <= minimum <= 32:
        raise ValueError("Use 1-32 matching tokens for suffix proposals.")
    if kind in LOOKUP_DRAFTS:
        return ["--spec-type", "ngram-simple", "--spec-ngram-simple-size-n", str(minimum),
                "--spec-ngram-simple-size-m", str(count)]
    if kind == "hybrid":
        # Common tries ngram-simple first and only calls the neural
        # drafter for unmatched sequences. The target checks either path.
        head = "dspark" if model.name == MODELS["inkling2"] else "mtp"
        options = draft_options(model, head, count)
        options[1] = "ngram-simple," + options[1]
        return options + ["--spec-ngram-simple-size-n", str(minimum),
                          "--spec-ngram-simple-size-m", str(span or SUFFIX_TOKENS)]
    if kind == "dspark" and model.name == MODELS["inkling2"]:
        draft = unique_model(*HEAD_FILES[model.name])
    elif kind == "mtp" and model.name == MODELS["qwen4"]:
        draft = unique_model(*HEAD_FILES[model.name])
    elif kind == "mtp" and model.name == MODELS["qwen38"]:
        draft = None  # this GGUF includes its prediction head
    else:
        raise ValueError(f"No {kind} configuration for {model.name}")
    options = ["--spec-type", "draft-" + kind, "--spec-draft-n-max", str(count)]
    if draft:
        options.extend(["--spec-draft-model", str(draft)])
    return options


def simple_options(model, path, count, threads, mask):
    path = Path(path).expanduser().resolve()
    if path.suffix.lower() != ".gguf" or not path.is_file() or path.samefile(model):
        raise ValueError("--draft-model needs a separate local .gguf file.")
    if type(count) is not int or not 1 <= count <= proposal_limit(model, "simple"):
        raise ValueError("Use 1-15 proposals with --draft-model.")
    args = ["--poll", "0", "--poll-batch", "0", "--no-log-timestamps", "--no-log-prefix",
            "--spec-type", "draft-simple", "--spec-draft-model", str(path),
            "--spec-draft-device", "none", "--spec-draft-ngl", "0",
            "--spec-draft-sampling", "greedy", "--no-spec-draft-backend-sampling",
            "--spec-draft-n-max", str(count), "--spec-draft-n-min", "1", "--spec-draft-p-min", "0",
            "--spec-draft-threads", str(threads), "--spec-draft-threads-batch", str(threads),
            "--spec-draft-poll", "0", "--spec-draft-poll-batch", "0", "--spec-draft-n-ubatch", "512"]
    if mask and int(mask, 16):
        args += ["--spec-draft-cpu-mask", mask, "--spec-draft-cpu-mask-batch", mask]
    return args


def projection_options(env, model, backend, server, draft, options, rank, candidates, keep, recent=False):
    env.pop("LLMCPU_DRAFT_PROJECTION", None)
    env.pop("LLMCPU_DRAFT_RECENT", None)
    env.pop("LLMCPU_DSPARK_RECENT", None)
    if rank is None and not recent:
        if candidates is not None or keep is not None:
            raise ValueError("Choose --draft-rank for candidates or --draft-rank/--draft-recent for a reserved prefix.")
        return None
    spark = recent and model.name == MODELS["inkling2"] and draft in ("dspark","hybrid")
    mtp = model.name in (MODELS["qwen4"], MODELS["qwen38"]) and draft in ("mtp","hybrid")
    if server or backend != "cpu" or not (spark or mtp):
        raise ValueError("Use the bundled CPU runtime with Qwen MTP or recent candidates with Inkling DSpark.")
    source = Path(options[options.index("--spec-draft-model")+1]) if "--spec-draft-model" in options else model
    n = candidates if candidates is not None else 1024
    common = keep if keep is not None else 4096
    if not 1 <= n <= 65536 or not 0 <= common <= 131072 or common % 8:
        raise ValueError("Use 1–65536 candidates and a vocabulary prefix of 0–131072 in multiples of 8.")
    if recent:
        if rank is not None or candidates is not None:
            raise ValueError("Use --draft-recent without --draft-rank or --draft-candidates.")
        env.pop("LLMCPU_MTP_VOCAB",None)
        env["LLMCPU_DRAFT_RECENT"] = str(common)
        if spark:
            env["LLMCPU_DSPARK_RECENT"] = "1"
        return dict(recent=True,keep=common)
    path = prepare_projection.verify(source, rank)
    env["LLMCPU_DRAFT_PROJECTION"] = str(path)
    env["LLMCPU_DRAFT_CANDIDATES"] = str(n)
    env["LLMCPU_DRAFT_KEEP"] = str(common)
    return dict(rank=rank, candidates=n, keep=common)


def cuda_verifier(env):
    """Run our sequence planner with the matching release CUDA backend."""
    # Only set this in the subprocess. Ordinary CUDA measurements still
    # launch the unmodified vendor server for an independent comparison.
    folder = ROOT / ".deps" / "cuda-b13171"
    plugin = folder / "ggml-cuda.dll"
    if os.name != "nt" or not plugin.is_file() or not (folder / "ggml-base.dll").is_file():
        raise ValueError("CUDA sequence verification requires the matching b13171 Windows CUDA files.")
    env["GGML_BACKEND_PATH"] = str(plugin.resolve())
    env["PATH"] = str(folder.resolve()) + os.pathsep + env.get("PATH", "")
    return runtime("cpu", None, env)


def runtime(backend, server, env):
    cpu = backend in ("cpu", "stock")
    if server:
        binary = Path(server).resolve()
    elif cpu:
        binary = ROOT / "build" / "desktop" / "bin" / EXE
        if os.name != "nt" and not binary.is_file():
            binary = ROOT / "build" / "linux" / "bin" / EXE
    elif (ROOT / ".deps/cuda-b13171" / EXE).is_file():
        binary = ROOT / ".deps/cuda-b13171" / EXE
    else:
        # Use an existing CUDA runtime read-only, with its matching vendor DLLs.
        backends = LM / "extensions" / "backends"
        candidates = list(backends.glob(f"llama.cpp-win-x86_64-nvidia-cuda12-avx2-*/{EXE}"))
        if not candidates:
            raise ValueError("Pass --server PATH to a CUDA build of llama-server.")
        binary = max(candidates, key=lambda p: tuple(map(int, p.parent.name.split("-")[-1].split("."))))
        vendor = backends / "vendor" / "win-llama-cuda12-vendor-v2"
        env["PATH"] = str(vendor) + os.pathsep + env.get("PATH", "")
    if not binary.is_file():
        raise ValueError(f"Missing {binary}. Build the desktop runtime first.")
    return binary


class Client:
    def __init__(self, port, key):
        self.port = port
        self.headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}

    @contextlib.contextmanager
    def request(self, route, data=None, timeout=1800):
        # Connect directly to loopback, even on machines configured with a proxy.
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            body = None if data is None else json.dumps(data).encode()
            conn.request("GET" if data is None else "POST", route, body, self.headers)
            response = conn.getresponse()
            if response.status != 200:
                raise RuntimeError(f"{route}: HTTP {response.status} {response.read()[:512]!r}")
            yield response
        finally:
            conn.close()

    def json(self, route, data=None):
        with self.request(route, data) as response:
            return json.load(response)


def prefix_slots_host():
    return (sys.platform == "linux" and hasattr(os, "uname") and
            os.uname().machine.lower() in ("x86_64", "amd64"))


@contextlib.contextmanager
def running(model, backend, threads, ctx, server=None, extra=(), *, mask=None,
            draft=None, draft_tokens=None, draft_min=SUFFIX_MIN, bench=False, weights="auto", create=None, think=False,
            batch_threads=None, batch_mask=None, batch_min=None, expert_rows=None, pack_dir=None,
            prefix_dir=None, matrix_rows=None, expert_strip=None, gpu_layers=None,
            profile=False, trace_matrices=False, trace_zeros=False, one_shot=False, match_workers=False, grouped=False,
            ubatch_size=None, draft_p_min=None, draft_rank=None, draft_candidates=None, draft_keep=None, draft_recent=False,
            draft_joint=None, draft_adaptive=False, draft_budget=False, draft_block=False, draft_trim=False, draft_scan=False, draft_extend=False, draft_span=None, screen_vocab=False, check_screen=False, screen_balance=False, screen_quad=False, screen_batch=None, fast_prefill=False,
            lossless_floats=False, palette_experts=False, dense_layout=None, grammar_rows=False, grammar_scan=False, record_ids=False, schema_forecast=False,
            tuned_ops=False, tuned_decode=False, kv_pages=False, share_cores=None, draft_lookup_min=None, draft_model=None, park_idle=False,
            independent_slots=None, independent_alias=None, independent_prefix=None, independent_partial=False,
            slot_gaps=False, extend_rewind=False):
    start = time.perf_counter()
    env = {k: v for k, v in os.environ.items() if not k.startswith("LLAMA_ARG_")}
    if kv_pages:
        env.setdefault("LLMCPU_KV_PAGES", "1")
    if type(extend_rewind) is not bool or extend_rewind and (
            independent_prefix != PREFIX_OSS or type(independent_slots) is not int or independent_slots != 1):
        raise ValueError("Extended rewind needs a single GPT-OSS prefix slot.")
    if independent_alias is not None:
        if (independent_alias not in DENSE_SLOT_WORKERS or independent_slots not in (2, 4) or
                model.name != MODEL_FILES[independent_alias] or grammar_rows or grammar_scan):
            raise ValueError("Independent dense slots require the matching model alias and plain generation.")
        limit = DENSE_SLOT_WORKERS[independent_alias]
        if type(threads) is not int or not 1 <= threads <= limit:
            raise ValueError(f"Use --threads {limit} or fewer, or --slots 1 for {independent_alias}.")
    if type(independent_partial) is not bool or independent_partial and (
            independent_prefix not in PARTIAL_PREFIX_MODELS or ctx != PREFIX_CTX or
            type(threads) is not int or threads != 3 or
            batch_min not in (None, 2) or matrix_rows not in (None, 0) or
            (env.get("LLMCPU_AVX512"), env.get("LLMCPU_VNNI")) not in ((None, None), ("0", "0"))):
        raise ValueError("Partial prefix reuse requires a supported Qwen model, three CPU workers, 2048 positions and default or AVX2 dispatch.")
    tuned_queue = (tuned_ops is True and independent_prefix is None and
                   q4_queue(independent_alias, independent_slots, ctx, weights, threads))
    if tuned_queue:
        if (one_shot is not True or server is not None or bench or profile or park_idle or
                batch_threads is not None and type(batch_threads) is not int or
                batch_min is not None or matrix_rows is not None or expert_rows is not None or
                expert_strip is not None or create or pack_dir or screen_vocab or check_screen or fast_prefill):
            raise ValueError("Grouped Q4_K needs plain independent requests and default scheduling.")
    elif independent_slots is not None and (type(tuned_ops) is not bool or tuned_ops and (
            independent_prefix not in TUNED_PREFIX_MODELS or independent_partial or
            type(threads) is not int or threads != 3)):
        raise ValueError("Tuned queues need three workers and either two or four mapped Qwen2.5 "
                         "slots at 256 positions or complete Qwen3 or GPT-OSS prefix blocks.")
    if tuned_ops and independent_prefix == PREFIX_OSS and (
            sys.platform != "linux" or batch_threads is not None and type(batch_threads) is not int or
            batch_min is not None or expert_rows is not None or matrix_rows is not None or expert_strip is not None):
        raise ValueError("GPT-OSS --tuned-ops queues require Linux and the default CPU scheduling options.")
    prefix_slots = independent_prefix is not None and independent_slots == 4
    if independent_prefix is not None:
        if prefix_slots and (
                not prefix_slots_host() or independent_prefix not in PREFIX_SLOT_MODELS or
                type(threads) is not int or threads != 3 or ctx != PREFIX_CTX or
                independent_alias is not None or independent_partial or tuned_ops or slot_gaps or
                batch_threads is not None and type(batch_threads) is not int or
                batch_min is not None or expert_rows is not None or matrix_rows is not None or
                expert_strip is not None or bench or profile or park_idle or create or pack_dir or
                (env.get("LLMCPU_AVX512"), env.get("LLMCPU_VNNI")) not in ((None, None), ("0", "0"))):
            raise ValueError("Four prefix slots need a supported Granite or Qwen model on Linux x86-64, "
                             "2048 positions, three workers and automatic or AVX2 dispatch.")
        if independent_prefix == PREFIX_OSS and (type(threads) is not int or not 1 <= threads <= 16):
            raise ValueError("Use 1–16 workers for GPT-OSS prefix blocks.")
        if independent_prefix in PREFIX_DENSE_WORKERS:
            limit = PREFIX_DENSE_WORKERS[independent_prefix]
            if type(threads) is not int or not 1 <= threads <= limit:
                raise ValueError(f"Use 1–{limit} workers for prefix blocks on {independent_prefix}.")
            if ctx == PREFIX_DENSE_LONG and threads != 3:
                raise ValueError(f"Use three workers for 4096-token prefix blocks on {independent_prefix}.")
        if (independent_prefix not in PREFIX_CONTEXTS or model.name != MODEL_FILES[independent_prefix] or
                independent_slots not in (1, 4) or type(ctx) is not int or
                ctx not in PREFIX_CONTEXTS[independent_prefix] or
                weights != "mapped" or
                grammar_rows or grammar_scan or screen_vocab or check_screen or fast_prefill):
            raise ValueError("Prefix blocks need plain mapped slots and a supported model context.")
        if prefix_slots and model.stat().st_size != fetch_desktop.SINGLE_FILE_BYTES[independent_prefix]:
            raise ValueError(f"Four prefix slots require the bundled {independent_prefix} file.")
    if type(slot_gaps) is not bool or slot_gaps and (
            independent_slots != 8 or type(threads) is not int or threads != 3 or
            matrix_rows is not None or batch_min is not None or
            (env.get("LLMCPU_AVX512"), env.get("LLMCPU_VNNI")) not in ((None, None), ("0", "0"))):
        raise ValueError("--slot-gaps needs eight slots, three workers and automatic or AVX2 dispatch.")
    if independent_slots == 8:
        alias = next((k for k in EIGHT_SLOT_MODELS if model.name == MODEL_FILES[k]), None)
        if (not alias or type(ctx) is not int or ctx != 256 or weights != "repack" or
                grammar_rows or grammar_scan or screen_vocab or check_screen or fast_prefill or tuned_ops):
            raise ValueError("Eight slots require plain repacked Granite or Qwen3 0.6B at 256 tokens.")
        limit = 16 if alias == "granite-moe" else 256
        if type(threads) is not int or not 1 <= threads <= limit:
            raise ValueError(f"Use 1–{limit} workers for eight {alias} slots.")
    if independent_slots is not None:
        if (type(independent_slots) is not int or independent_slots not in (1, 2, 4, 8) or
                (ctx not in (256, 512) and independent_prefix is None) or backend != "cpu" or
                server or extra or draft or draft_model or think or grouped or share_cores or prefix_dir or
                weights not in ("mapped", "repack") or not one_shot or ubatch_size is not None or
                batch_threads not in (None, threads) or batch_mask not in (None, mask)):
            raise ValueError("Independent prompts need one plain CPU pool and a supported context per slot.")
        # Isolate one-shot requests from inherited cache, proposal and tuning flags.
        env = {k: v for k, v in env.items() if not k.startswith(("LLMCPU_", "GGML_", "LLAMA_")) or
               k in ("LLMCPU_VNNI", "LLMCPU_AVX512")}
        if independent_slots == 8:
            env["LLMCPU_SLOT_POLICY"] = "pool8"
            if slot_gaps:
                env["LLMCPU_SLOT_GAPS"] = "1"
        elif prefix_slots:
            # The client issues one request at a time. Each slot keeps its
            # own history and the ordinary single-request scheduling policy.
            env.update(LLMCPU_PREFIX_SLOTS="4", LLMCPU_KV_PAGES="1")
        elif independent_slots > 1:
            env["LLMCPU_SLOT_POLICY"] = "exact"
            if independent_alias is not None:
                env["LLMCPU_SLOT_DENSE"] = independent_alias
        batch_threads, batch_mask, ubatch_size = threads, mask, ctx
        if independent_prefix is not None:
            # Reuse and recomputation must split the prompt at the same boundaries.
            env["LLMCPU_PREFIX_BLOCKS"] = "1"
            if independent_prefix == PREFIX_OSS:
                env["LLMCPU_PREFIX_OSS"] = independent_prefix
                if extend_rewind:
                    env["LLMCPU_PREFIX_REWIND"] = "384"
            elif independent_prefix in PREFIX_DENSE_WORKERS:
                env["LLMCPU_PREFIX_DENSE"] = independent_prefix
            ubatch_size = PREFIX_BLOCK
            if independent_partial:
                if model.stat().st_size != fetch_desktop.SINGLE_FILE_BYTES[independent_prefix]:
                    raise ValueError(f"Partial prefix reuse requires the bundled {independent_prefix} file.")
                env["LLMCPU_PREFIX_PARTIAL"] = independent_prefix
    env.pop("LLMCPU_SIMPLE_REQUIRED", None)
    if type(schema_forecast) is not bool:
        raise ValueError("Use a boolean for --schema-forecast.")
    if schema_forecast:
        draft_tokens = forecast_limit(draft_tokens, ctx, ubatch_size)
    elif draft_tokens is None:
        draft_tokens = default_proposals(model, "simple" if draft_model is not None else None)
    if draft_model is not None:
        if (backend != "cpu" or server or not (bench or one_shot) or prefix_dir is not None or
                think or grouped or profile or share_cores is not None or tuple(extra) not in ((), ("-lv", "4")) or
                weights not in ("auto", "repack", "mapped") or create or pack_dir or tuned_ops or fast_prefill or
                lossless_floats or palette_experts or dense_layout or screen_vocab or check_screen or
                grammar_scan or grammar_rows or draft is not None or draft_min != SUFFIX_MIN or
                env.get("LLMCPU_STABLE", "15") != "15"):
            raise ValueError("--draft-model requires one greedy prompt on the bundled CPU with repack or mapped weights and no other draft, screen or preset.")
        if (batch_threads not in (None, threads) or batch_mask not in (None, mask) or batch_min not in (None, 2)
                or ubatch_size not in (None, 512) or expert_rows or matrix_rows or expert_strip):
            raise ValueError("--draft-model uses the same threads and mask for both models and a microbatch of 512.")
        simple_args = simple_options(model, draft_model, draft_tokens, threads, mask)
        batch_threads, batch_mask, ubatch_size = threads, mask, 512
        if weights == "auto":
            weights = "repack"
        # Preserve CPU feature controls. Discard inherited draft controller
        # settings so this single greedy path stays independent of other modes.
        env = {k:v for k,v in env.items() if not k.startswith(("LLMCPU_DRAFT_", "LLMCPU_BLOCK_SUM"))}
        env.update(LLMCPU_SIMPLE_REQUIRED="1", LLMCPU_SIMPLE_KV="1", LLMCPU_DRAFT_POOL="1",
                   LLMCPU_STABLE="15", LLMCPU_STARTUP_PROBE="1", LLMCPU_TRACE_DRAFT="1", LLMCPU_GREEDY="1")
    # Keep polling between tokens. A different resident server may need
    # the same workers as soon as this one finishes a reply.
    if park_idle and sys.platform == "linux" and backend == "cpu" and not server:
        env.setdefault("LLMCPU_IDLE_PARK", "1")
    env.pop("LLMCPU_SHARED_GROUP", None)
    if share_cores is not None:
        if os.name != "nt" or backend != "cpu" or server or type(share_cores) is not int or not 1 <= share_cores <= 9:
            raise ValueError("Use --share-cores 1 through 9 with the bundled Windows CPU runtime.")
        env["LLMCPU_SHARED_GROUP"] = str(share_cores)
    if tuned_ops and model.name == MODEL_FILES[PREFIX_OSS]:
        # Prefix validation requires a mapped slot. Keep the same mmap,
        # original matrix layout and no warmup, adding only the reader.
        if independent_prefix == PREFIX_OSS:
            weights = "stream-gguf"
        if weights not in ("auto", "stream-gguf") or create is not None or pack_dir is not None:
            raise ValueError("GPT-OSS 20B --tuned-ops requires --weights stream-gguf or auto without a weight pack.")
        weights = "stream-gguf"
    if tuned_decode:
        if (tuned_decode is not True or tuned_ops is not True or backend != "cpu" or server is not None or
                model.name not in (MODEL_FILES["qwen2.5-1.5b"], MODEL_FILES["qwen3-4b"]) or
                weights not in ("auto", "mapped") or create is not None or pack_dir is not None or
                independent_slots is not None or bench or draft or draft_model or prefix_dir or
                grouped or park_idle or grammar_rows or grammar_scan or think):
            raise ValueError("Four-row Q4_K tuning requires plain, mapped Qwen CPU chat.")
        weights = "mapped"
    if tuned_ops and model.name == MODEL_FILES["qwen3-4b"]:
        # Preserve the weight layout used for the four-query score comparisons.
        if weights not in ("auto", "mapped") or create is not None or pack_dir is not None:
            raise ValueError("Qwen3 4B --tuned-ops requires --weights mapped or auto without a weight pack.")
        weights = "mapped"
    cuda_sequence = backend == "cuda" and draft == "extrapolate" and not server
    binary = cuda_verifier(env) if cuda_sequence else runtime(backend, server, env)
    lossless_options(model, backend, env, server=server, upper=lossless_floats, palette=palette_experts,
                     dense=dense_layout)
    env.pop("LLMCPU_TRACE_MATRICES", None)
    env.pop("LLMCPU_TRACE_ZEROS", None)
    if fast_prefill:
        if backend != "cpu" or server or model.name not in (MODELS["qwen4"], MODELS["inkling2"]):
            raise ValueError("Regrouped prompt sums require the bundled CPU runtime and Qwen4 or Inkling 2.")
        env["LLMCPU_BLOCK_SUM"] = "7"
    env.pop("LLMCPU_SCREEN", None)
    env.pop("LLMCPU_SCREEN_CHECK", None)
    env.pop("LLMCPU_SCREEN_SIGN", None)
    env.pop("LLMCPU_SCREEN_ROWS", None)
    env.pop("LLMCPU_SCREEN_QUAD", None)
    if screen_quad:
        if not draft or screen_vocab not in (3,"subspace","fit","sign"):
            raise ValueError("Use --screen-quad with a draft and a uniform three-bit vocabulary screen.")
        env["LLMCPU_SCREEN_QUAD"] = "1"
    if screen_balance:
        if screen_vocab not in ("subspace","fit","mixed","sign","sign-mixed","affine","affine-sign","axis","axis-sign","lattice","lattice-sign"):
            raise ValueError("Use --screen-balance with a calibrated vocabulary screen.")
        if screen_balance == "prefetch" and model.name != MODELS["qwen4"]:
            raise ValueError("Use --screen-prefetch with the Qwen4 Q8_0 head.")
        env["LLMCPU_SCREEN_ROWS"] = "2" if screen_balance == "prefetch" else "1"
    screen_limit = env.pop("LLMCPU_SCREEN_BATCH", "8")
    if screen_batch is not None:
        if not draft or not screen_vocab:
            raise ValueError("A custom screening batch requires verification with a vocabulary screen.")
        screen_limit=str(screen_batch)
    if schema_forecast:
        if (model.name not in FORECAST_MODELS or backend != "cpu" or server or weights != "mapped" or
                draft != "schema" or draft_model or grammar_rows or grammar_scan or think or
                independent_slots is not None):
            raise ValueError("--schema-forecast needs mapped Qwen3 0.6B or Qwen2.5 1.5B with CPU schema proposals.")
        # Only the server gets these switches. Keep explicit hardware restrictions intact.
        for key in ("LLMCPU_SCHEMA_SEED", "LLMCPU_SCHEMA_WIDE", "LLMCPU_SCHEMA_SOURCE",
                    "LLMCPU_SOURCE", "LLMCPU_ROW_PROBE", "LLMCPU_GREEDY"):
            # At 15 the early guess alone is enabled. Longer caps also extend aligned guesses.
            expected = "0" if key == "LLMCPU_SCHEMA_WIDE" and draft_tokens == 15 else "1"
            if env.setdefault(key, expected) != expected:
                raise ValueError(f"{key} conflicts with --schema-forecast.")
    grammar_request(env, model, grammar_rows, grammar_scan, draft)
    env.pop("LLMCPU_GRAMMAR_ROWS", None)
    env.pop("LLMCPU_GRAMMAR_SCAN", None)
    env.pop("LLMCPU_TEST_IDS", None)
    if record_ids:
        if (backend != "cpu" and not cuda_sequence) or server or (not bench and prefix_dir is None):
            raise ValueError("Token delivery traces require a bundled test run.")
        env["LLMCPU_TEST_IDS"] = "1"
    if draft=="schema" and (backend!="cpu" or server or screen_vocab or check_screen or create or
            tuple(extra) not in ((), ("-lv", "4")) or
            env.get("LLMCPU_STABLE","15")!="15" or model.name not in GRAMMAR_MODELS.values()):
        raise ValueError("Schema drafts require the bundled CPU and ordered verification without vocabulary screening.")
    if grammar_rows or grammar_scan:
        if (backend != "cpu" or server or draft not in (None,"schema") or model.name not in GRAMMAR_MODELS.values() or screen_vocab or
                check_screen or create or tuple(extra) not in ((), ("-lv", "4")) or
                grammar_rows not in (False, True, "check") or grammar_scan not in (False, True, "check")):
            raise ValueError("Grammar row selection requires a supported single-slot CPU model with direct or schema decoding.")
        if grammar_rows:
            env["LLMCPU_GRAMMAR_ROWS"] = "check" if grammar_rows == "check" else "1"
        if grammar_scan:
            env["LLMCPU_GRAMMAR_SCAN"] = "check" if grammar_scan == "check" else "1"
    if screen_vocab or check_screen:
        if (server or backend != "cpu" or model.name not in MODELS.values() or
                think or create or any(a not in ("-lv", "4") for a in extra)):
            raise ValueError("A vocabulary screen requires a supported greedy CPU request.")
        if draft:
            if draft not in (*LOOKUP_DRAFTS,*HEAD_DRAFTS) or screen_vocab not in (3,"subspace","fit","sign"):
                raise ValueError("Use a uniform three-bit screen with supported CPU proposals.")
            if env.get("LLMCPU_STABLE", "15") != "15" or not screen_limit.isdecimal() or not 1 <= int(screen_limit) <= SUFFIX_LIMIT+1:
                raise ValueError("Proposal screening requires stable verification and LLMCPU_SCREEN_BATCH from 1 to 512.")
            env["LLMCPU_SCREEN_BATCH"] = str(int(screen_limit))
        if screen_vocab not in (False, True, 3, 4, "subspace", "mixed", "fit", "sign", "sign-mixed", "affine", "affine-sign", "axis", "axis-sign", "lattice", "lattice-sign"):
            raise ValueError("Unknown vocabulary screen.")
        affine = screen_vocab in ("affine","affine-sign","axis","axis-sign","lattice","lattice-sign")
        base = prepare_screen.verify(
            model, bits=2 if affine else 4 if screen_vocab in (False,True,4) else 3,
            subspace=screen_vocab == "subspace", mixed=screen_vocab in ("mixed","sign-mixed"),
            fit=affine or screen_vocab in ("fit","sign"),axis=screen_vocab in ("axis","axis-sign"),
            lattice=screen_vocab in ("lattice","lattice-sign"))
        env["LLMCPU_SCREEN"] = str(base)
        if screen_vocab in ("sign","sign-mixed","affine-sign","axis-sign","lattice-sign"):
            env["LLMCPU_SCREEN_SIGN"] = str(prepare_screen.verify_sign(model,base))
        if check_screen:
            env["LLMCPU_SCREEN_CHECK"] = "1"
    if profile:
        if server or backend == "cuda":
            raise ValueError("Profiling requires the bundled CPU runtime.")
        binary = binary.with_name("llama-server-profile" + binary.suffix)
        if not binary.is_file():
            raise ValueError("Build the CPU runtime with profiling enabled first.")
        if trace_matrices:
            env["LLMCPU_TRACE_MATRICES"] = "1"
        if trace_zeros:
            env["LLMCPU_TRACE_ZEROS"] = "1"
    # A separate draft has its own source file. An embedded MTP head can
    # append extra tensors after the already prepared target weights.
    embedded_draft = draft in ("mtp", "hybrid") and model.name == MODELS["qwen38"]
    mode, load_args = weight_cache.options(model, backend, weights, env, create=create, pack_dir=pack_dir,
                                          external=bool(server))
    env.pop("LLMCPU_PACK_TRUNK", None)
    if embedded_draft and mode in weight_cache.PREPARED and not create:
        packs = list(Path(env["LLMCPU_PACK_DIR"]).glob("*.pack"))
        if len(packs) != 1 or not packs[0].stem.isdecimal():
            raise ValueError("Expected one prepared weight file for the embedded prediction head.")
        env["LLMCPU_PACK_TRUNK"] = packs[0].stem
    cpu = backend in ("cpu", "stock")
    cpu_kernel_options(model, backend, env)
    if tuned_queue:
        # The server selects the wide or narrow path after checking CPU features.
        operators = dict(LLMCPU_Q4_TWO="split", LLMCPU_Q4_RAW_BATCH="1")
        if independent_slots == 4:
            # Keep the pair available when two of the requests finish.
            operators["LLMCPU_Q4_FOUR"] = "1"
        env.update(operators)
    elif tuned_decode and model.name == MODEL_FILES["qwen2.5-1.5b"]:
        operators = {}
    else:
        operators = select_operators(model, backend, server, env) if tuned_ops else None
    if tuned_decode:
        operators["LLMCPU_Q4_GEMV4"] = env.setdefault("LLMCPU_Q4_GEMV4", "1")
    env["LLMCPU_TRACE"] = "1"
    env.pop("LLMCPU_SUFFIX", None)
    env.pop("LLMCPU_SUFFIX_REPLAY", None)
    greedy = env.pop("LLMCPU_GREEDY", "1")
    env.pop("LLMCPU_TARGET_GREEDY", None)
    if draft_scan or (draft in HEAD_DRAFTS and screen_vocab):
        if backend != "cpu" or server or draft not in HEAD_DRAFTS or greedy not in ("1","check"):
            raise ValueError("Use --draft-scan with a local CPU neural head and greedy decoding.")
        # The draft sampler still needs all of its highest-scoring rows.
        env["LLMCPU_TARGET_GREEDY"] = "1"
        env["LLMCPU_GREEDY"] = greedy
    elif (backend == "cpu" or cuda_sequence) and not server and draft not in HEAD_DRAFTS and greedy in ("1", "check"):
        env["LLMCPU_GREEDY"] = greedy
    env.pop("LLMCPU_PRIME", None)
    if mode == "adaptive" and not grouped and model.name == MODELS["qwen38"] and tuned_host():
        env["LLMCPU_PRIME"] = "1"
    if grouped and backend == "cpu" and not server:
        env["LLMCPU_POOL_ASLEEP"] = "1"
    neural = backend == "cpu" and not server and draft in HEAD_DRAFTS
    if not neural or model.name!=MODELS["inkling2"]:
        env.pop("LLMCPU_DSPARK_CHAIN",None)
    proposal_budget(env,model,backend,server,draft,draft_tokens,draft_joint,draft_budget,draft_block,draft_trim)
    extension_options(env,backend,server,draft,draft_extend)
    pause_options(env,neural,draft_adaptive,draft_recent,draft_block)
    lookup_options(env,draft,draft_tokens,draft_span,draft_lookup_min)
    if draft_joint is not None:
        if not neural or not 0.001 <= draft_joint <= 1:
            raise ValueError("Use a joint threshold from 0.001 to 1 with a bundled CPU neural drafter.")
        env["LLMCPU_DRAFT_JOINT"] = str(round(draft_joint*1000))
    if neural and model.name in (MODELS["qwen4"], MODELS["qwen38"]):
        env.setdefault("LLMCPU_MTP_KV", "1")
    if neural and batch_min is None and model.name == MODELS["qwen38"] and tuned_host():
        # Verifying a few guesses belongs on the generation pool.
        batch_min = 16
    if draft in (*LOOKUP_DRAFTS, "hybrid"):
        if (backend != "cpu" and not cuda_sequence) or server:
            raise ValueError("Suffix proposals require the bundled llmcpu build.")
        env["LLMCPU_SUFFIX"] = "edit" if draft == "hybrid" else draft
        # Rewind a short rejected suffix in the recurrent model state
        # instead of replaying the accepted prefix after each edit.
        if draft in ("edit","splice","consensus","extrapolate","schema") and model.name in MODELS.values():
            env["LLMCPU_SUFFIX_REPLAY"] = str(draft_replay(model,draft_tokens,env))
        if draft == "hybrid":
            if draft_span is not None:
                # The lookup and neural drafters have independent caps.
                # Preserve the prediction head's trained block size.
                env["LLMCPU_SUFFIX"] = "extrapolate"
                env["LLMCPU_SUFFIX_REPLAY"] = str(draft_replay(model,draft_span,env))
            elif "LLMCPU_HYBRID_REPLAY" in env:
                env["LLMCPU_SUFFIX_REPLAY"] = env["LLMCPU_HYBRID_REPLAY"]
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    key = secrets.token_hex(24)
    env["LLAMA_API_KEY"] = key
    client = Client(port, key)
    client.operators = operators
    if match_workers and (server or backend != "stock"):
        raise ValueError("Matching CPU workers is a stock comparison option.")
    scheduling = "external" if server else "cpu" if match_workers else backend
    batch = batch_options(model, scheduling, threads, mask,
                          batch_threads, batch_mask, batch_min, expert_rows, matrix_rows, expert_strip)
    if not (1 <= batch["threads"] <= 256 and 2 <= batch["min_tokens"] <= 65536 and
            0 <= batch["expert_rows"] <= 1024 and batch["expert_rows"] % 8 == 0):
        raise ValueError("Use 1-256 batch workers, a threshold of 2-65536 tokens and 0-1024 rows in multiples of 8.")
    if not (0 <= batch["matrix_rows"] <= 256 and batch["matrix_rows"] % 16 == 0):
        raise ValueError("Use 0-256 dense matrix rows in multiples of 16.")
    if not (0 <= batch["expert_strip"] <= 256 and batch["expert_strip"] % 8 == 0):
        raise ValueError("Use 0-256 expert strip rows in multiples of 8.")
    if draft and (backend == "cpu" or cuda_sequence) and not server:
        # The private context records widths on this verification path.
        # CUDA still executes its own device kernels for offloaded layers.
        verification_options(model, threads, batch["threads"], env)
    env["LLMCPU_BATCH_MIN"] = str(batch["min_tokens"])
    env["LLMCPU_ROUTE_ROWS"] = str(batch["expert_rows"])
    env["LLMCPU_MATRIX_ROWS"] = str(batch["matrix_rows"])
    env["LLMCPU_ROUTE_SLAB"] = str(batch["expert_strip"])
    client.batch = batch
    client.weights = mode
    client.screen_vocab = screen_vocab or check_screen
    client.fast_prefill = fast_prefill
    client.lossless_floats = lossless_floats
    client.palette_experts = palette_experts
    client.dense_layout = dense_layout
    client.think = think
    # Retaining rollback checkpoints splits a prompt right before its last
    # four tokens on recurrent models. A one-shot client cannot reuse them.
    uncached = bench or one_shot
    client.checkpoints_disabled = uncached and not server and prefix_dir is None
    parallel = independent_slots or 1
    cmd = [str(binary), "-m", str(model), "--offline", "--no-mmproj", "--no-webui",
           "--host", "127.0.0.1", "--port", str(port), "--parallel", str(parallel),
           "-c", str(ctx * parallel), "-t", str(threads), "-tb", str(batch["threads"]), "--fit", "off",
           "--no-context-shift", "--reasoning", "on" if think else "off",
           "--no-cache-prompt" if uncached else "--cache-prompt"]
    if ubatch_size is not None:
        if not 1 <= ubatch_size <= 2048:
            raise ValueError("Use a prompt microbatch of 1-2048 tokens.")
        batch_size = ctx * parallel if independent_slots else 2048
        cmd += ["--ubatch-size", str(ubatch_size), "--batch-size", str(batch_size)]
    if independent_slots:
        cmd += ["--cont-batching", "--no-kv-unified", "--threads-http", str(min(8, 2 * parallel)), "--slots"]
    client.ubatch_size = ubatch_size
    if draft_p_min is not None:
        if draft not in HEAD_DRAFTS or not 0 <= draft_p_min <= 1:
            raise ValueError("Use a probability between 0 and 1 with a neural drafter.")
        cmd += ["--spec-draft-p-min", str(draft_p_min)]
    if client.checkpoints_disabled:
        cmd += ONE_SHOT_ARGS
    rollback_probe(model, backend, server, draft, grouped, client.checkpoints_disabled, mode, env)
    if gpu_layers is not None and (cpu or gpu_layers < 1):
        raise ValueError("A positive GPU layer limit requires the CUDA backend.")
    cmd += ["-ngl", "0", "--device", "none"] if cpu else ["-ngl", str(gpu_layers or "all")]
    if cuda_sequence:
        # Fail closed if the optional backend cannot load. Never time a
        # fallback CPU run under the CUDA label.
        cmd += ["--device", "CUDA0"]
    # Inkling uses a numeric effort in its template. Forcing a zero token
    # budget can trap it in a sequence of empty thinking blocks.
    if not think and model.name == MODELS["inkling2"]:
        cmd += ["--reasoning-effort", "none"]
    if cpu and mask and int(mask, 16):
        cmd += ["--cpu-mask", mask]
    if cpu and batch["mask"] and int(batch["mask"], 16):
        cmd += ["--cpu-mask-batch", batch["mask"]]
    if batch["strict"]:
        cmd += ["--cpu-strict-batch", "1"]
    if prefix_dir is not None:
        if server or bench or not document_draft_supported(model, backend, draft):
            raise ValueError("Document checkpoints require bundled chat. "
                             "The only supported draft is --draft extrapolate on Qwen4 CPU or CUDA.")
        client.prefix_dir = Path(prefix_dir).resolve()
        client.prefix_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        cmd += ["--slot-save-path", str(client.prefix_dir) + os.sep]
        # The same GGUF and prompt can produce a different KV state when
        # regrouping products. Never mix those checkpoints across settings.
        client.settings = dict(backend=backend, threads=threads, mask=mask, batch=batch,
                               ctx=ctx, weights=mode, think=think, extra=list(extra), ubatch_size=ubatch_size,
                               block_sum=env.get("LLMCPU_BLOCK_SUM", "0"))
        if operators:
            client.settings["operators"] = operators
        if draft:
            # This snapshot ends exactly at the reference prefix. Loading it
            # never needs the extra recurrent rollback states from mid-prompt.
            # Keep the live slot and --cache-prompt enabled for the question.
            cmd += ["--ctx-checkpoints", "0"]
            client.settings["draft"] = dict(kind=draft, tokens=draft_tokens, minimum=draft_min,
                                            ctx_checkpoints=0,
                                            replay=env["LLMCPU_SUFFIX_REPLAY"],
                                            stable=env.get("LLMCPU_STABLE"),
                                            verify_batch=env.get("LLMCPU_VERIFY_BATCH"),
                                            private_kv=env.get("LLMCPU_PRIVATE_KV"))
    draft_args = draft_options(model, draft, draft_tokens, draft_min, draft_span)
    if draft_model is not None:
        draft_args = simple_args
    client.projection = projection_options(env, model, backend, server, draft, draft_args,
                                           draft_rank, draft_candidates, draft_keep, draft_recent)
    if share_cores or (neural and tuned_host()):
        # The other graph may need the very same cores. Busy-waiting on
        # both pools at every handoff costs more than waking the workers.
        cmd += ["--poll", "0", "--poll-batch", "0"]
    if neural and tuned_host():
        # The i9 draft counts are automatic even when target counts are explicit.
        draft_threads = draft_batch = 8
        if sys.platform == "win32":
            allowed = cpu_cache.windows_affinity()
            draft_threads = cpu_cache.windows_worker_limit(8, mask, allowed)
            draft_batch = cpu_cache.windows_worker_limit(8, batch["mask"], allowed)
        cmd += ["--spec-draft-threads", str(draft_threads), "--spec-draft-threads-batch", str(draft_batch)]
    cmd += draft_args
    cmd += load_args
    # A real first prompt already warms the model. Keep launch measurements
    # comparable when switching between packed files, stock CPU and CUDA.
    if "--no-warmup" not in cmd and "--no-warmup" not in extra:
        cmd.append("--no-warmup")
    client.started = start
    with tempfile.TemporaryFile() as log:
        proc = subprocess.Popen(cmd + list(extra), stdout=log, stderr=log, env=env,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        client.pid = proc.pid
        try:
            while proc.poll() is None and time.perf_counter() - start < 300:
                try:
                    with client.request("/health", timeout=.08) as response:
                        if json.load(response).get("status") == "ok":
                            break
                except (OSError, RuntimeError, http.client.HTTPException):
                    time.sleep(0.02)
            else:
                raise RuntimeError(f"Failed loading {model.name} (exit {proc.poll()})")
            if draft_model is not None:
                # An older server may silently drop an incompatible speculator.
                slots = client.json("/slots")
                if (len(slots) != 1 or slots[0].get("speculative") is not True or
                        slots[0].get("llmcpu_simple_kv") is not True):
                    raise RuntimeError("No verified draft-model slot. Check the pair and rebuild the bundled CPU server.")
            client.setup = time.perf_counter() - start
            client.binary = binary
            if profile:
                # Exclude any graph the server uses for template/setup checks.
                def reset_profile():
                    client.profile_offset = os.fstat(log.fileno()).st_size
                client.reset_profile = reset_profile
                reset_profile()
            yield client
        except Exception:
            if not hasattr(client, "setup") or proc.poll() is not None:
                log.seek(max(0, os.fstat(log.fileno()).st_size - 3000))
                print(log.read().decode(errors="replace").replace(key, "[redacted]"), file=sys.stderr)
            raise
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            log.seek(getattr(client, "profile_offset", 0))
            client.evidence = trace_evidence(log.read())


def trace_evidence(data):
    # llama.cpp writes the timestamp, severity and body separately. A
    # kernel can interleave after either of the first two writes. Strip
    # only that exact prefix, never a message containing the marker.
    trace = []
    for line in data.decode(errors="replace").splitlines():
        if "llmcpu " in line and not line.startswith("llmcpu "):
            line = re.sub(r"^[0-9]+\.[0-9]{2}\.[0-9]{3}\.[0-9]{3} (?:[DIWE] )?(?=llmcpu )","",line)
        if (line.startswith("llmcpu ") or "offloaded " in line or
                "using device CUDA" in line or "model buffer size" in line or
                "MoE cache size =" in line or "llama_moe_cache:" in line):
            trace.append(line.strip())
    return trace


def events(client, endpoint, data):
    """Timestamp complete server-sent events at the client, before parsing."""
    with client.request(endpoint, dict(data, stream=True)) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            if line.strip() == b"data: [DONE]":
                break
            when = time.perf_counter()
            chunk = json.loads(line[6:])
            if "error" in chunk:
                raise RuntimeError(chunk["error"])
            yield when, chunk


def chat_template(client, messages, answer_only, schema=None):
    data = dict(messages=messages)
    if answer_only:
        # Inkling needs a content block to enter visible answer mode.
        # A typed empty part starts it without feeding leading whitespace
        # (or any guessed JSON) into the response-format grammar.
        continuation = " " if schema is None else [dict(type="text",text="")]
        data.update(messages=[*messages, dict(role="assistant", content=continuation)],
                    continue_final_message="content", add_generation_prompt=False)
    if not getattr(client, "think", False):
        data["reasoning_effort"] = "none"
    if schema is not None:
        data["response_format"] = dict(type="json_schema", schema=schema)
    return data


def prepare_document(client, model, document, answer_only=False, display=True, schema=None):
    def request(marker):
        return chat_template(client, user_turn([], marker, document), answer_only, schema)
    result = prefix_cache.prepare(client, model, request)
    if display:
        verb = "Restored" if result["restored"] else "Prepared"
        print(f"{verb} {result['tokens']} prefix tokens in {result['wall_s']:.2f}s "
              f"({result['bytes']/2**20:.1f} MiB on disk)", file=sys.stderr)
    return result


def chat(client, messages, steps, *, display=True, cache=True, answer_only=False, schema=None,
         record_limit=False):
    data = chat_template(client, messages, answer_only, schema)
    data.update(temperature=0, max_tokens=steps, cache_prompt=cache)
    answer = []
    first = visible = timings = reason = None
    last_chunk = longest = None
    chunks = 0
    start = time.perf_counter()
    for when, chunk in events(client, "/v1/chat/completions", data):
        for choice in chunk.get("choices", []):
            delta = choice["delta"]
            piece = delta.get("content") or ""
            if piece or delta.get("reasoning_content"):
                if first is None:
                    first = when - start
                if last_chunk is not None:
                    longest = max(longest or 0., (when-last_chunk)*1000.)
                last_chunk = when
                chunks += 1
            if visible is None and piece.strip():
                visible = when - start
            if display and piece:
                print(piece, end="", flush=True)
            answer.append(piece)
            reason = choice.get("finish_reason") or reason
        timings = chunk.get("timings", timings)
    wall = time.perf_counter() - start
    if display:
        print(flush=True)
    # A capped hidden response is a measured failure in natural-stop
    # benchmarks. Never turn an empty or interrupted stream into a pass.
    if visible is None and not (record_limit and not display and reason == "length" and first is not None and
                                timings and timings.get("predicted_n") == steps):
        raise RuntimeError("No visible answer. Try a larger --steps budget.")
    if reason is None:
        raise RuntimeError("Chat stream ended without a finish reason.")
    if display:
        rate = (f', {timings["predicted_per_second"]:.2f} tokens/s'
                if timings and timings.get("predicted_per_second") and timings.get("predicted_n", 0)>1 else "")
        print(f"First output {first:.2f}s, first visible text {visible:.2f}s, finished {wall:.2f}s{rate}",
              file=sys.stderr)
        if timings and timings.get("cache_n", 0):
            print(f"Reused {timings['cache_n']} prompt tokens.", file=sys.stderr)
        if reason == "length":
            print("Stopped at the output limit. Increase --steps for longer answers.", file=sys.stderr)
    return dict(text="".join(answer), ttft_s=first, visible_s=visible, wall_s=wall,
                finish=reason, timings=timings, output_chunks=chunks, chunk_gap_max_ms=longest)


def measure(client, prompt, steps, expected=None):
    if expected is None:
        expected = (len(client.json("/tokenize", dict(content=prompt, add_special=True))["tokens"])
                    if isinstance(prompt, str) else len(prompt))
    data = dict(prompt=prompt, temperature=0, seed=1, n_predict=steps,
                ignore_eos=True, cache_prompt=False, return_tokens=True)
    ids, text, arrivals = [], [], []
    visible = final = None
    start = time.perf_counter()
    for when, chunk in events(client, "/completion", data):
        tokens = chunk.get("tokens", [])
        ids.extend(tokens)
        arrivals.extend([when - start] * len(tokens))
        piece = chunk.get("content", "")
        if visible is None and piece.strip():
            visible = when - start
        text.append(piece)
        if chunk.get("stop"):
            final = chunk
    elapsed = time.perf_counter() - start
    if final is None:
        raise RuntimeError("Completion stream ended without a final event.")
    times = final["timings"]
    if (times.get("cache_n", 0) or final.get("truncated") or len(ids) != steps
            or times["predicted_n"] != steps or times["prompt_n"] != expected):
        raise RuntimeError(f"Invalid fixed-length measurement: {times}, {len(ids)} output IDs")
    gaps = sorted((b-a)*1000 for a, b in zip(arrivals, arrivals[1:]))
    if steps == 1:
        # All work was prefill. No decode step or inter-token interval exists.
        times["predicted_per_second"] = None
    return dict(timings=times, tokens=ids, ttft_s=arrivals[0], visible_s=visible, wall_s=elapsed,
                itl_median_ms=statistics.median(gaps) if gaps else None,
                itl_p95_ms=gaps[math.ceil(.95*len(gaps))-1] if gaps else None,
                itl_max_ms=gaps[-1] if gaps else None,
                text="".join(text))


def benchmark(client, prompt, steps, repeat):
    ids = client.json("/tokenize", dict(content=prompt, add_special=True))["tokens"]
    measure(client, ids, min(steps, 4))
    trials = [measure(client, prompt, steps, expected=len(ids)) for _ in range(repeat)]
    return dict(prompt_ids=ids, setup_s=client.setup, trials=trials,
                median_ttft_s=statistics.median(t["ttft_s"] for t in trials),
                median_visible_s=(statistics.median(t["visible_s"] for t in trials)
                                  if all(t["visible_s"] is not None for t in trials) else None),
                median_wall_s=statistics.median(t["wall_s"] for t in trials),
                median_itl_ms=statistics.median(t["itl_median_ms"] for t in trials) if steps > 1 else None,
                median_p95_itl_ms=statistics.median(t["itl_p95_ms"] for t in trials) if steps > 1 else None,
                median_max_itl_ms=statistics.median(t["itl_max_ms"] for t in trials) if steps > 1 else None,
                median_tps=statistics.median(t["timings"]["predicted_per_second"] for t in trials) if steps > 1 else None,
                median_wall_tps=statistics.median(steps / t["wall_s"] for t in trials))


def can_group(models, weights="auto", draft=None):
    """Run startup concurrently only for known, prepared CPU targets without a draft."""
    return (len(models) > 1 and not draft and weights in ("auto", *weight_cache.PREPARED)
            and all(path.name in MODELS.values() and weight_cache.directory(path).is_dir()
                    for path in models.values()))


def open_group(stack, contexts, parallel):
    """Enter independent processes together and release every successful launch on failure."""
    if not parallel or len(contexts) < 2:
        return {key: stack.enter_context(ctx) for key, ctx in contexts.items()}
    from concurrent.futures import ThreadPoolExecutor
    # Register all cleanup scopes before launching. Threads never mutate
    # the same context stack. Join before propagating any worker exception.
    scopes = {key: stack.enter_context(contextlib.ExitStack()) for key in contexts}
    with ThreadPoolExecutor(max_workers=len(contexts)) as workers:
        futures = {key: workers.submit(scopes[key].enter_context, ctx) for key, ctx in contexts.items()}
        return {key: future.result() for key, future in futures.items()}


def interactive(sessions, active, args, document, schema):
    # Keep both model state and conversation history independent. Returning
    # to a model reuses its live slot without copying weights or a KV cache.
    histories = {name: [] for name in sessions}
    multiple = len(sessions) > 1
    if multiple:
        print("Use /model NAME to switch between " + ", ".join(sessions) + ".", file=sys.stderr)
    print("Enter /clear to reset the current conversation or /quit to exit.", file=sys.stderr)
    while True:
        line = input(f"{active}> " if multiple else "> ").strip()
        if line == "/quit":
            return
        if multiple and (line == "/model" or line.startswith("/model ")):
            selected = line[6:].strip()
            if selected in sessions:
                active = selected
            else:
                print("Loaded models include " + ", ".join(sessions) + ".", file=sys.stderr)
            continue
        model, client = sessions[active]
        if line == "/clear":
            histories[active].clear()
            if args.cache_document:
                prepare_document(client, model, document, args.answer_only, schema=schema)
        elif line:
            messages = user_turn(histories[active], line, document)
            reply = chat(client, messages, args.steps, answer_only=args.answer_only, schema=schema)
            histories[active] = [*messages, dict(role="assistant", content=reply["text"])]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", help=f"{', '.join(MODEL_FILES)} or a local .gguf path")
    p.add_argument("prompt", nargs="?", help="Omit for interactive chat")
    p.add_argument("--backend", choices=["cpu", "stock", "cuda"], default="cpu")
    p.add_argument("--weights", choices=weight_cache.MODES, default="auto",
                   help="Use prepared SSD weights automatically, or force a loading strategy")
    draft = p.add_mutually_exclusive_group()
    draft.add_argument("--draft", choices=[*HEAD_DRAFTS, *LOOKUP_DRAFTS], help="Optional target-verified proposals")
    draft.add_argument("--draft-model", type=Path, metavar="PATH",
                       help="Smaller local Qwen2 or Qwen3 GGUF for one CPU prompt. Defaults to one proposal, up to 15.")
    p.add_argument("--draft-tokens", type=int, help=f"Proposals per pass, up to {SUFFIX_LIMIT} for lookup, 15 for Qwen MTP or 7 for Inkling DSpark")
    p.add_argument("--draft-span", type=int,
                   help="Offer up to this many lookup or numerical predictions with --draft hybrid")
    p.add_argument("--draft-lookup-min", type=int,
                   help="Minimum available continuation for ordinary hybrid text matches")
    p.add_argument("--draft-extend", action="store_true",
                   help="Extend hybrid neural proposals when the recent token history agrees")
    p.add_argument("--draft-scan", action="store_true",
                   help="Use the greedy AVX2 scan only on the target during neural drafting")
    p.add_argument("--draft-min", type=int, help="Minimum exact match before the optional shorter consensus search")
    p.add_argument("--draft-p-min", type=float, help="Minimum proposal confidence for MTP or DSpark")
    p.add_argument("--share-cores", metavar="GROUP", type=int, choices=range(1,10),
                   help="Take turns on overlapping CPU cores with other Windows sessions in group 1-9")
    p.add_argument("--low-latency", action="store_true",
                   help="Use tuned CPU kernels, prepared local tables and target-verified drafting when available")
    p.add_argument("--plain-ops", action="store_true",
                   help="Skip automatic AVX-512 attention and KV paging in plain Linux qwen3-0.6b chat "
                        "(three or four workers, 2048, 4096 or 8192 positions). "
                        "Explicit environment switches still apply.")
    p.add_argument("--tuned-ops", action="store_true",
                   help="Use model-specific CPU settings. For GPT-OSS 20B, auto selects stream-gguf "
                        "and reads the current layer's selected experts together. "
                        "In plain qwen2.5-1.5b and qwen3-4b chat, auto selects mapped weights "
                        "and requests four-row Q4_K decoding on AVX-512 VNNI. "
                        "Short Qwen questions on Linux x86-64 can use KV pages on demand "
                        "(up to 128 UTF-8 bytes, 512 output tokens and a 4096 or 8192 context). "
                        "For long Qwen3 conversations on AVX-512 VNNI, "
                        "try --threads 3 --batch-threads 3 --weights mapped. Both Qwen3 presets request "
                        "prompt and paired attention. For 4B, auto selects mapped weights and pairing "
                        "needs three workers with key 2,049 visible. The usual limit is 4,096 positions "
                        "including padding. LLMCPU_KV512_LONG=1 permits up to 8,192 with key 4,097 "
                        "also visible. On Qwen3 0.6B, LLMCPU_KV512_MID=1 permits pairing at 1,025 to "
                        "2,048 positions on three workers with key 1,025 visible.")
    p.add_argument("--fast-prefill", action="store_true",
                   help="Regroup Q8/Q5 prompt dots for speed. Floating-point rounding may change outputs.")
    screen = p.add_mutually_exclusive_group()
    screen.add_argument("--screen-vocab", action="store_const", const=4, default=False,
                        help="Use the prepared four-bit screen for direct greedy CPU output")
    rescoring = p.add_mutually_exclusive_group()
    p.add_argument("--screen-quad", action="store_true",
                   help="Share three-bit vocabulary reads between four target verification columns")
    rescoring.add_argument("--screen-balance", action="store_true",
                           help="Divide exact vocabulary work by candidate count after a calibrated screen")
    rescoring.add_argument("--screen-prefetch", dest="screen_balance", action="store_const", const="prefetch",
                           help="Balance Qwen4 vocabulary work and read ahead in the surviving Q8_0 rows")
    screen.add_argument("--screen-vocab-3", dest="screen_vocab", action="store_const", const=3,
                        help="Use the smaller three-bit vocabulary screen")
    screen.add_argument("--screen-vocab-subspace", dest="screen_vocab", action="store_const", const="subspace",
                        help="Use a three-bit estimate with eight calibrated directions and exact rescoring")
    screen.add_argument("--screen-vocab-lattice", dest="screen_vocab", action="store_const", const="lattice",
                        help="Search with shared parity bits, a rank-one correction and exact rescoring")
    screen.add_argument("--screen-vocab-lattice-sign", dest="screen_vocab", action="store_const", const="lattice-sign",
                        help="Refine lattice estimates with a residual sign check")
    screen.add_argument("--screen-vocab-axis", dest="screen_vocab", action="store_const", const="axis",
                        help="Use two-bit estimates with a shared rank-one correction")
    screen.add_argument("--screen-vocab-axis-sign", dest="screen_vocab", action="store_const", const="axis-sign",
                        help="Refine rank-one estimates with a residual sign plane")
    screen.add_argument("--screen-vocab-affine", dest="screen_vocab", action="store_const", const="affine",
                        help="Use two-bit estimates with an offset encoded in each scale")
    screen.add_argument("--screen-vocab-affine-sign", dest="screen_vocab", action="store_const", const="affine-sign",
                        help="Use two-bit estimates and check a residual sign bit on uncertain rows")
    screen.add_argument("--screen-vocab-fit", dest="screen_vocab", action="store_const", const="fit",
                        help="Use fitted three-bit vocabulary estimates with exact rescoring")
    screen.add_argument("--screen-vocab-sign", dest="screen_vocab", action="store_const", const="sign",
                        help="Recheck fitted candidates with residual signs before scoring")
    screen.add_argument("--screen-vocab-sign-mixed", dest="screen_vocab", action="store_const", const="sign-mixed",
                        help="Recheck mixed-precision candidates with residual signs before scoring")
    screen.add_argument("--screen-vocab-mixed", dest="screen_vocab", action="store_const", const="mixed",
                        help="Use a calibrated two- and three-bit vocabulary estimate with exact rescoring")
    p.add_argument("--exact-pack", action="store_true",
                   help="Use the measured reversible weight layouts for each CPU model")
    p.add_argument("--lossless-floats", action="store_true",
                   help="Check and pack redundant FP32 words on wide Qwen4 and Inkling projections")
    p.add_argument("--palette-experts", nargs="?", choices=["q8", "q5", "both", "joint", "joint-q5", "joint-q8"],
                   const="q8", help="Use prepared Inkling 2 tables. Joint shares one index for scale and codes.")
    p.add_argument("--dense-layout", choices=["bf16", "q8", "q8d", "both", "bf16-q8d"],
                   help="Use Qwen4 high-byte tables, plain (q8) or diagonal (q8d) tiles, or both")
    pausing = p.add_mutually_exclusive_group()
    pausing.add_argument("--draft-adaptive", action="store_true",
                         help="Pause neural drafting during costly stretches of low acceptance")
    pausing.add_argument("--draft-margin", dest="draft_adaptive", action="store_const", const="margin",
                         help="Pause costly drafts and resume on confident target steps with --draft-recent")
    pausing.add_argument("--draft-odds", dest="draft_adaptive", action="store_const", const="odds",
                         help="Use verified matches and measured cost to pause Inkling --draft-block")
    p.add_argument("--draft-block", action="store_true",
                   help="Score every prefix after Inkling DSpark has generated a block")
    p.add_argument("--draft-trim", action="store_true",
                   help="Reconsider each Qwen MTP prefix after paying for the guesses already made")
    p.add_argument("--draft-budget", action="store_true",
                   help="Choose a neural proposal length from acceptance and measured time within the request")
    p.add_argument("--draft-joint", type=float, help="Stop extending a neural draft below this cumulative confidence")
    discovery = p.add_mutually_exclusive_group()
    discovery.add_argument("--draft-recent", action="store_true",
                           help="Choose Qwen or Inkling draft candidates from this request and recent target logits")
    discovery.add_argument("--draft-rank", type=int, choices=prepare_projection.RANKS,
                   help="Use a prepared low-rank search in the Qwen prediction head only")
    p.add_argument("--draft-candidates", type=int, help="Number of projected candidates to rescore (Q4 uses 8-row groups)")
    p.add_argument("--draft-keep", type=int, help="Always rescore this many low-ID tokens, in multiples of eight")
    p.add_argument("--server", help="Path to an alternative llama-server executable")
    p.add_argument("--threads", type=int)
    p.add_argument("--mask", help="CPU affinity in hex. Use 0 to let the OS choose.")
    p.add_argument("--batch-threads", type=int, help="Workers for processing multi-token prompts")
    p.add_argument("--batch-mask", help="Separate hexadecimal prompt affinity mask")
    p.add_argument("--ubatch-size", type=int, help="Maximum tokens in a prompt microbatch (1-2048)")
    p.add_argument("--batch-min", type=int, help="Minimum microbatch length to use the prompt pool")
    p.add_argument("--expert-rows", type=int, help="Rows per dynamic expert task, or 0 for static scheduling")
    p.add_argument("--matrix-rows", type=int, help="Rows per dense matrix task, or 0 for static scheduling")
    p.add_argument("--expert-strip", type=int, help="Expert rows to reuse in cache per worker, or 0 for the full task")
    effort = p.add_mutually_exclusive_group()
    effort.add_argument("--think", action="store_true", help="Allow model reasoning, streaming only the answer")
    effort.add_argument("--answer-only", action="store_true", help="Start Inkling directly in a text block")
    p.add_argument("--context-file", type=Path, help="Prepend a local UTF-8 document to the conversation")
    p.add_argument("--schema", type=Path, help="Constrain chat output to a local JSON Schema")
    p.add_argument("--schema-forecast", action="store_true",
                   help="Try earlier and longer guesses for JSON lists on Qwen3 0.6B or Qwen2.5 1.5B. "
                        "Requires --schema. Selects mapped CPU weights and up to 63 target-verified proposals. "
                        "Use --draft-tokens 15, 31 or 63 (default). Smaller limits can shorten streaming pauses.")
    p.add_argument("--grammar-scan", action="store_true",
                   help="Check high scores against the grammar first and fall back if none wins")
    p.add_argument("--grammar-rows", action="store_true",
                   help="Compute legal output rows for constrained greedy CPU decoding, including schema drafts")
    p.add_argument("--cache-document", action="store_true",
                   help="Save a reusable, unencrypted local checkpoint of the reference document")
    p.add_argument("--keep-models", nargs="+", choices=list(MODEL_FILES), default=[],
                   help="Keep additional CPU models open for interactive /model switching")
    p.add_argument("--steps", type=int, default=512)
    p.add_argument("--ctx", type=int, default=4096)
    p.add_argument("--bench", type=int, metavar="TRIALS", help="Benchmark raw completion with the given prompt")
    args = p.parse_args()
    if args.plain_ops and (args.tuned_ops or args.low_latency):
        p.error("Use --plain-ops without --tuned-ops or --low-latency.")
    model = resolve_model(args.model)
    auto_attention = automatic_qwen_chat(p, args, model)
    tuned_decode = q4_chat_decode(p, args, model)
    if args.tuned_ops and args.model == "qwen2.5-1.5b" and not tuned_decode:
        p.error("Qwen2.5 1.5B --tuned-ops needs plain bundled CPU chat, the packaged Q4_K_M "
                "model and --weights mapped or auto.")
    if args.schema_forecast:
        if (not args.schema or model.name not in FORECAST_MODELS or args.backend != "cpu" or
                args.server or args.keep_models or args.think or args.low_latency or args.bench is not None):
            p.error("Use --schema-forecast with --schema on Qwen3 0.6B or Qwen2.5 1.5B in bundled CPU chat, "
                    "without --keep-models, --think, --low-latency or --bench.")
        if (args.draft_model or args.draft not in (None, "schema") or
                args.weights not in ("auto", "mapped") or args.exact_pack):
            p.error("--schema-forecast selects --draft schema --weights mapped.")
        if args.grammar_rows or args.grammar_scan or args.screen_vocab or args.screen_balance or args.screen_quad:
            p.error("--schema-forecast requires full vocabulary scoring. Omit grammar shortcuts and screens.")
        try:
            args.draft_tokens = forecast_limit(args.draft_tokens, args.ctx, args.ubatch_size)
        except ValueError as exc:
            p.error(str(exc))
        args.draft, args.weights = "schema", "mapped"
        if args.ubatch_size is None:
            args.ubatch_size = 512
    if args.draft_model and (not args.prompt or args.schema or args.think or args.answer_only or args.keep_models or
                             args.cache_document or args.low_latency or args.exact_pack or args.draft_min is not None):
        p.error("Use --draft-model with one plain CPU prompt or --bench, without a preset or other draft settings.")
    if args.draft_min is None:
        args.draft_min = SUFFIX_MIN
    if args.low_latency:
        apply_latency_preset(args,model)
    if args.exact_pack and (args.backend != "cpu" or args.server or args.lossless_floats or
                            args.palette_experts or args.dense_layout):
        p.error("Use --exact-pack with the bundled CPU engine and no other weight layout flags.")
    if args.answer_only and model.name != MODELS["inkling2"]:
        p.error("--answer-only is an Inkling 2 chat format.")
    if args.bench and (args.answer_only or args.think or args.context_file or args.schema):
        p.error("--bench takes a raw prompt. Omit chat-only options.")
    if args.schema and args.screen_vocab:
        p.error("Use --schema without vocabulary screening. Grammar row selection uses a separate exact mask.")
    if args.draft=="schema" and not args.schema:
        p.error("Use --draft schema with a local --schema.")
    if (args.grammar_rows or args.grammar_scan) and not args.schema:
        p.error("--grammar-rows and --grammar-scan require a local --schema.")
    schema = read_schema(args.schema) if args.schema else None
    document = args.context_file.read_text(encoding="utf-8-sig") if args.context_file else ""
    if args.cache_document and (not document or args.server or args.bench or
                                not document_draft_supported(model, args.backend, args.draft)):
        p.error("--cache-document needs a nonempty --context-file and bundled chat. "
                "The only supported draft is --draft extrapolate on Qwen4 CPU or CUDA.")
    if args.keep_models and (args.backend != "cpu" or args.prompt is not None or args.server or
                             args.draft in HEAD_DRAFTS or args.answer_only):
        p.error("--keep-models is for interactive CPU chat with the bundled server and no model-specific draft.")
    others = {name: resolve_model(name) for name in args.keep_models}
    if model in others.values() or len(others) != len(args.keep_models):
        p.error("Choose different models for each session.")
    requested_threads, requested_mask = args.threads, args.mask
    if args.backend == "cuda":
        args.threads = 8 if args.threads is None else args.threads
    else:
        args.threads, args.mask = cpu_options(model, args.threads, args.mask)
    if not 1 <= args.threads <= 256 or not 1 <= args.steps < args.ctx:
        p.error("Use 1-256 threads and 0 < steps < ctx.")
    if args.bench is not None and (args.bench < 1 or not args.prompt):
        p.error("Benchmarks require a prompt and at least one trial.")
    args.draft_budget = args.draft_budget or args.draft_block or args.draft_trim
    kind = "simple" if args.draft_model else args.draft
    if args.draft_tokens is None:
        args.draft_tokens = 7 if args.draft_budget else default_proposals(model, kind)
    if not 1 <= args.draft_tokens <= proposal_limit(model, kind):
        p.error(f"Use 1-{proposal_limit(model, kind)} draft tokens with this configuration.")
    if not 1 <= args.draft_min <= 32:
        p.error("Use 1-32 matching tokens for suffix proposals.")
    if args.batch_threads is not None and not 1 <= args.batch_threads <= 256:
        p.error("Use 1-256 prompt workers.")
    if any(m and int(m, 16) < 0 for m in (args.mask, args.batch_mask)):
        p.error("Use a nonnegative affinity mask.")
    # Request the same guarded kernels as --tuned-ops. Leave worker
    # selection, microbatch boundaries and weight layout unchanged.
    if auto_attention and args.threads in (3, 4) and args.batch_threads in (None, args.threads):
        args.tuned_ops = True
    kv_pages = short_chat_pages(args, auto_attention, tuned_decode)
    models = {args.model: model, **others}
    parallel = can_group(models, args.weights, args.draft)
    report_command = os.environ.get("LLMCPU_REPORT_COMMAND") == "1" and args.prompt
    with contextlib.ExitStack() as stack:
        def open_model(path, threads, mask):
            upper, palette, dense = (exact_layout(path) if args.exact_pack else
                                     (args.lossless_floats, args.palette_experts, args.dense_layout))
            screen = args.screen_vocab
            if args.low_latency:
                stored, fitted = latency_assets(path)
                if not (args.exact_pack or upper or palette or dense):
                    upper, palette, dense = stored
                if not (screen or args.think or args.schema or args.grammar_rows or args.grammar_scan):
                    screen = fitted
            return running(
                path, args.backend, threads, args.ctx, args.server, mask=mask,
                extra=("-lv", "4") if report_command else (),
                draft=args.draft, draft_model=args.draft_model, draft_tokens=args.draft_tokens,
                draft_min=args.draft_min, bench=bool(args.bench),
                weights=args.weights, think=args.think, batch_threads=args.batch_threads,
                ubatch_size=args.ubatch_size, draft_p_min=args.draft_p_min, draft_joint=args.draft_joint,
                draft_rank=args.draft_rank, draft_candidates=args.draft_candidates, draft_keep=args.draft_keep,
                draft_recent=args.draft_recent, draft_budget=args.draft_budget, draft_block=args.draft_block, draft_trim=args.draft_trim, draft_scan=args.draft_scan, draft_extend=args.draft_extend, draft_span=args.draft_span,
                one_shot=bool(args.prompt) and not args.cache_document, screen_vocab=screen, screen_balance=args.screen_balance, screen_quad=args.screen_quad,
                grammar_rows=args.grammar_rows, grammar_scan=args.grammar_scan, schema_forecast=args.schema_forecast,
                draft_adaptive=args.draft_adaptive, draft_lookup_min=args.draft_lookup_min,
                fast_prefill=args.fast_prefill, tuned_ops=args.tuned_ops, tuned_decode=tuned_decode,
                kv_pages=kv_pages, share_cores=args.share_cores,
                lossless_floats=upper, palette_experts=palette, dense_layout=dense,
                batch_mask=args.batch_mask, batch_min=args.batch_min, expert_rows=args.expert_rows,
                matrix_rows=args.matrix_rows, expert_strip=args.expert_strip,
                park_idle=bool(others), grouped=parallel,
                prefix_dir=prefix_cache.STORE if args.cache_document else None)

        contexts = {args.model: open_model(model, args.threads, args.mask)}
        for name, path in others.items():
            contexts[name] = open_model(path, *cpu_options(path, requested_threads, requested_mask))
        clients = open_group(stack, contexts, parallel)
        if args.cache_document:
            for name, instance in clients.items():
                prepare_document(instance, models[name], document, args.answer_only, schema=schema)
        client = clients[args.model]
        if args.low_latency:
            for name,instance in clients.items():
                print(f"{name} low latency, {args.draft or 'direct'}"
                      + (f" up to {args.draft_tokens}" if args.draft else "")
                      + f", screen {instance.screen_vocab or 'off'}, "
                      f"expert table {instance.palette_experts or 'off'}, "
                      f"dense table {instance.dense_layout or 'off'}", file=sys.stderr)
        if args.bench:
            result = benchmark(client, args.prompt, args.steps, args.bench)
            if args.draft_model:
                result["draft_model"] = args.draft_model.name
            print(json.dumps(dict(model=model.name, backend=args.backend, threads=args.threads,
                                  mask=args.mask, batch=client.batch, draft=kind, draft_tokens=args.draft_tokens,
                                  draft_min=args.draft_min if args.draft in (*LOOKUP_DRAFTS, "hybrid") else None,
                                  draft_p_min=args.draft_p_min, draft_joint=args.draft_joint, draft_budget=args.draft_budget, draft_block=args.draft_block, draft_trim=args.draft_trim, draft_scan=args.draft_scan, draft_extend=args.draft_extend, draft_span=args.draft_span,
                                  projection=client.projection, ubatch_size=client.ubatch_size, draft_lookup_min=args.draft_lookup_min,
                                  screen_vocab=client.screen_vocab, screen_balance=args.screen_balance, screen_quad=args.screen_quad, draft_adaptive=args.draft_adaptive,
                                  fast_prefill=client.fast_prefill, operators=client.operators, low_latency=args.low_latency, share_cores=args.share_cores,
                                  lossless_floats=client.lossless_floats, palette_experts=client.palette_experts,
                                  dense_layout=client.dense_layout,
                                  ctx=args.ctx, server=client.binary.parent.name, weights=client.weights, **result)))
        elif args.prompt:
            elapsed = time.perf_counter() - client.started
            reply = chat(client, user_turn([], args.prompt, document), args.steps,
                         cache=args.cache_document, answer_only=args.answer_only, schema=schema)
            if args.draft_model:
                stats = reply["timings"] or {}
                print(f"{args.draft_model.name} proposed {stats.get('draft_n', 0)} tokens, "
                      f"target accepted {stats.get('draft_n_accepted', 0)}.", file=sys.stderr)
            print(f"From launch to visible text {elapsed+reply['visible_s']:.2f}s, "
                  f"to completed answer {time.perf_counter()-client.started:.2f}s "
                  f"({client.setup:.2f}s loading, {client.weights})", file=sys.stderr)
        else:
            sessions = {name: (models[name], instance) for name, instance in clients.items()}
            for name, (_, session) in sessions.items():
                print(f"{name} ready in {session.setup:.2f}s ({args.backend}, {session.weights}).", file=sys.stderr)
            interactive(sessions, args.model, args, document, schema)

    if args.schema_forecast:
        print(f"{args.model} {schema_forecast_status(client.evidence)}", file=sys.stderr)
    elif args.grammar_rows or args.grammar_scan or args.draft == "schema":
        for name, instance in clients.items():
            for reason in grammar_fallbacks(instance.evidence, args.grammar_rows, args.grammar_scan, args.draft):
                print(f"{name} {reason}", file=sys.stderr)

    if args.tuned_ops:
        for name, instance in clients.items():
            if instance.operators and "LLMCPU_Q4_GEMV4" in instance.operators:
                print(f"{name} {q4_decode_status(instance.operators, instance.evidence)}", file=sys.stderr)
            if instance.operators and instance.operators.get("LLMCPU_RAW_DEMAND") == "1":
                print(f"{name} {expert_read_status(instance.evidence)}", file=sys.stderr)
            if instance.operators and instance.operators.get("LLMCPU_FA512") == "1":
                print(f"{name} {prompt_attention_status(instance.evidence)}", file=sys.stderr)
            if instance.operators and instance.operators.get("LLMCPU_KV512") == "1":
                four = models[name].name == MODEL_FILES["qwen3-4b"]
                status = paired_attention_status(instance.evidence, four_queries=four)
                print(f"{name} {status}", file=sys.stderr)
    if report_command:
        record = dict(setup_s=client.setup, weights=client.weights, batch=client.batch,
                      evidence=client.evidence)
        if not args.bench:
            record["chat"] = reply
        print("LLMCPU_RESULT " + json.dumps(record), file=sys.stderr)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, http.client.HTTPException) as exc:
        sys.exit(str(exc))
    except (EOFError, KeyboardInterrupt):
        sys.exit(0)
