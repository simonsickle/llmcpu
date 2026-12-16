"""Check all 456 CPU logit vectors, then time prompt and decode throughput.

llama-bench feeds synthetic IDs. Each invocation warms up both workloads before
timing. Median rates within a round are paired across builds in the same round.
An optional independent AVX2 build checks the unmodified llama.cpp backend.
Optional CUDA timing requires b13171 with CUDA graphs and full layer offload.
"""
import argparse
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
import tempfile

from check_desktop import CHUNKS, read_stream
from local import ROOT, resolve_model
import weight_cache


EXE = ".exe" if os.name == "nt" else ""
# Discard loader diagnostics, including model paths. AVX-512VL is a 256-bit
# encoding here. Its trace alone does not establish a full-width kernel ran.
KERNEL = re.compile(r"llmcpu [a-zA-Z0-9_ -]+ (stock|AVX2-FMA|AVX-VNNI|AVX-512 VNNI)\b")
MAPPED_AVX2 = re.compile(r"llmcpu (?:Q[45]_K (?:routed )?tiled|Q6_K routed tiled|folded Q6_K tiled prompt) AVX2\b")
AVX2_EVENTS = {"llmcpu Q8_K quantize AVX2", "llmcpu Q4_K raw dot AVX2", "llmcpu Q4_K raw GEMV AVX2", "llmcpu Q4_K raw rows AVX2",
               "llmcpu Q5_K raw dot AVX2", "llmcpu Q5_K raw GEMV AVX2",
               "llmcpu Q4_0 raw GEMV AVX2", "llmcpu Q5_0 raw GEMV AVX2"}
TILES = re.compile(r"llmcpu (?:Q[45]_K tiled|folded Q6_K tiled prompt) (?:AVX2|AVX-VNNI|AVX-512 VNNI)"
                   r" \d+x\d+ (?:fma|separate) tail \d+")
Q4_ISA = {"avx2": "AVX2", "vnni256": "AVX-VNNI", "avx512": "AVX-512 VNNI"}
VL = "llmcpu VNNI encoding AVX-512VL"
UPSTREAM = "llmcpu checker upstream b13171"
TIMING_ONLY = ("native", "cuda")
Q8_AVX2 = {
    "avx2": (True, True),
    "avx2_no_q8": (False, False),
    "avx2_q8_prompt": (False, True),
    "avx2_q8_gemv": (True, False),
}
Q8_ONE = {"avx2": "AVX2-FMA", "vnni256": "AVX-VNNI", "avx512": "AVX-512 VNNI"}
# Validate b13171's context defaults on both sides of a CPU/CUDA comparison.
CONTEXT = dict(n_batch=2048, n_ubatch=512, type_k="f16", type_v="f16", flash_attn=-1,
               poll=50, embeddings=False, n_cpu_moe=0, main_gpu=0, split_mode="layer",
               tensor_buft_overrides="none", fit_target=0, fit_min_ctx=0, no_kv_offload=False,
               no_op_offload=0, no_host=False, load_mode="auto", lazy_mode="auto", repack=True)


def parse_mask(text):
    # b13171 parses at most 128 hex digits. Its Windows thread pool
    # applies only the first processor group's 64 bits.
    mask = int(text, 16)
    bits = 64 if os.name == "nt" else 512
    if mask < 0 or mask.bit_length() > bits:
        raise argparse.ArgumentTypeError(f"This platform supports CPU IDs 0 through {bits-1}")
    return mask


# Product controls for the original GGUF blocks of 32 values. Q5_0
# already has wide generation, so only change its prompt path at 512.
BLOCK32 = {"Q4_0": "_no_q40", "Q5_0": "_no_q50"}
Q40_NO_PROMPT = "_no_q40_prompt"
Q40_NO_LARGE = "avx512_no_q40_large"
Q50_NO_PROMPT = "_no_q50_prompt"
Q50_VL = "llmcpu Q5_0 3x8 mapped prompt AVX-512VL"
Q40_VL = "llmcpu Q4_0 3x8 mapped prompt AVX-512VL"


def environment(mode):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LLMCPU_", "GGML_CPU_TILED_MM"))}
    env["LLMCPU_TRACE"] = "1"
    if mode.endswith("_no_fold6"):
        env["LLMCPU_FOLD6"] = "0"
        mode = mode.removesuffix("_no_fold6")
    if mode.endswith(Q50_NO_PROMPT):
        env["LLMCPU_Q50_PROMPT_256"] = "0"
        mode = mode.removesuffix(Q50_NO_PROMPT)
    if mode == Q40_NO_LARGE:
        env["LLMCPU_Q40_LARGE"] = "0"
        mode = "avx512"
    if mode.endswith(Q40_NO_PROMPT):
        env["LLMCPU_Q40_PROMPT_256"] = "0"
        mode = mode.removesuffix(Q40_NO_PROMPT)
    if mode.endswith("_no_q40"):
        env["LLMCPU_RAW_Q40"] = "0"
        mode = mode.removesuffix("_no_q40")
    if mode.endswith("_no_q50"):
        env.update(LLMCPU_RAW_Q50="0", LLMCPU_Q50_PROMPT="0")
        mode = mode.removesuffix("_no_q50")
    if mode.endswith("_no_q5"):
        env.update(LLMCPU_RAW_Q5="0", LLMCPU_FOLD5="0")
        mode = mode.removesuffix("_no_q5")
    if mode in Q8_AVX2 and mode != "avx2":
        one, tiles = Q8_AVX2[mode]
        env.update(LLMCPU_Q8_ONE_AVX2=str(int(one)), LLMCPU_Q8_PROMPT_AVX2=str(int(tiles)))
        mode = "avx2"
    if mode not in (*TIMING_ONLY, "upstream"):
        env["LLMCPU_STOCK"] = "1" if mode == "stock" else "0"
    if mode == "avx2":
        env["LLMCPU_VNNI"] = "0"
    if mode in ("vnni256", "avx512", "previous_avx512"):
        env["LLMCPU_AVX512"] = "256" if mode == "vnni256" else "1"
    return env


def q8_one_isa(mode):
    return mode.removesuffix("_prior").removesuffix("_static")


def run_environment(mode, grain):
    if grain is None or q8_one_isa(mode) not in Q8_ONE:
        return environment(mode)
    isa = q8_one_isa(mode)
    env = environment(isa)
    # Keep prefill fixed. Only the two narrow products have a separate
    # predecessor. The static AVX-512 arm already runs the prior kernel.
    env["LLMCPU_Q8_ONE_GRAIN"] = str(grain if isa == mode else 0)
    active = "0" if mode.endswith("_prior") else "1"
    if isa == "avx2":
        env.update(LLMCPU_Q8_ONE_AVX2=active, LLMCPU_Q8_PROMPT_AVX2="1")
    elif isa == "vnni256":
        env["LLMCPU_Q8_ONE_VNNI"] = active
    return env


def q8_one_products(mode, grain, lines, seen, prompt, checking):
    isa = q8_one_isa(mode)
    expected = set()
    if mode in ("stock", "avx2_prior"):
        if "llmcpu Q8_0 stock" not in seen:
            raise ValueError(f"Missing Q8_0 stock dot in {mode}")
    elif mode == "vnni256_prior":
        expected.add("llmcpu Q8_0 GEMV sequential AVX-VNNI")
    else:
        expected.add("llmcpu Q8_0 GEMV " + Q8_ONE[isa])
    if mode in Q8_ONE:
        expected.add(f"llmcpu Q8_0 GEMV queue grain {grain}")
    if isa == "avx2" and (checking or prompt >= 4) and "llmcpu Q8_0 prompt AVX2-FMA" not in seen:
        raise ValueError(f"Missing fixed Q8_0 AVX2 prompt product in {mode}")
    # Check exact singleton markers. Ordinary rows can be prompt tails,
    # and a queue event alone does not identify its multiplication kernel.
    actual = {line for line in lines if line.startswith("llmcpu Q8_0 GEMV ")}
    if actual != expected:
        raise ValueError(f"Expected Q8_0 products and queue for {mode}: {sorted(expected)}")
    seen.update(actual)


def q40_split_products(arm, lines, checking, prompt):
    # The checker exercises both group sizes. In a timed prompt the
    # 16–31 columns left after full 32-token tiles use one group.
    required = []
    if arm == "avx512":
        if checking or prompt % 32 >= 16:
            required.append("llmcpu Q4_0 split prompt x1 AVX-512 VNNI")
        if checking or prompt >= 32:
            required.append("llmcpu Q4_0 split prompt x2 AVX-512 VNNI")
    actual = sorted(line for line in lines if line.startswith(("llmcpu Q4_0 split", "llmcpu Q4_0 large")))
    if actual != required:
        raise ValueError(f"Wrong Q4_0 split prompt dispatch in {arm}, expected {required}")
    if arm == Q40_NO_LARGE and "llmcpu Q4_0 raw rows AVX-512 VNNI" not in lines:
        raise ValueError(f"Missing ordinary Q4_0 rows in {arm}")


def block_products(block, mode, lines, disabled, prompt, checking, prompt_off, q40_vl):
    wide = mode == "avx512"
    names = ("raw GEMV", "raw rows", "raw prompt", "compact rows", "16-token prompt", "3x8 mapped prompt",
             "split prompt")
    prefixes = tuple(f"llmcpu {block} {name} " for name in names)
    # Match full diagnostics. An ISA banner or a prefix of a different product is insufficient.
    products = {s for s in lines if s.startswith(prefixes)}
    if disabled:
        marker = "llmcpu Q4_0 raw stock" if block == "Q4_0" else {
            "avx2": "llmcpu Q5_0 stock",
            "vnni256": "llmcpu 32_value_rows AVX-VNNI",
            "avx512": "llmcpu Q5_0 rows AVX-512 VNNI",
        }[mode]
        if products or marker not in lines:
            raise ValueError(f"Missing or inconsistent {block} control")
        return
    if block == "Q4_0" and "llmcpu Q4_0 raw stock" in lines:
        raise ValueError("Stock Q4_0 control in an enabled run")
    if not wide:
        required = {f"llmcpu {block} raw GEMV {Q4_ISA[mode]}"}
        optional = set()
        if (block == "Q4_0" or mode == "avx2" or q40_vl) and not prompt_off and (checking or prompt >= 8):
            regular = f"llmcpu {block} raw prompt " + ("AVX2-FMA" if mode == "avx2" else "AVX-VNNI")
            if mode == "vnni256" and q40_vl and (checking or prompt >= 16):
                # The checker also runs eight columns. Long timed prompts may
                # use only the VL tile, or fall back to regular strips for tails.
                required.add(Q40_VL if block == "Q4_0" else Q50_VL)
                (required if checking else optional).add(regular)
            else:
                required.add(regular)
        if not required <= products <= required | optional:
            raise ValueError(f"Wrong mapped {block} products in {mode}, required {sorted(required)}")
        return
    if block == "Q4_0":
        required = {"llmcpu Q4_0 raw GEMV AVX-512 VNNI"}
        if checking or prompt >= 16:
            required.add("llmcpu Q4_0 raw prompt AVX-512 VNNI")
        if checking or 2 <= prompt < 16:
            required.add("llmcpu Q4_0 raw rows AVX-512 VNNI")
    else:
        required = {"llmcpu Q5_0 16-token prompt AVX-512 VNNI"}
        if checking:
            required.add("llmcpu Q5_0 compact rows AVX-512 VNNI")
    if not required <= products or any(not s.endswith(" AVX-512 VNNI") for s in products):
        raise ValueError(f"Missing or unexpected {block} products in {mode}")


def evidence(mode, stderr, *, no_repack=False, require_q4=False, compare_fold6=False, compare_q5=False,
             compare_q8_avx2=False, compare_block=None, checking=False, prompt=256, q8_one_grain=None, q40_vl=False,
             q50_prompt=False, q40_large=False):
    arm = mode
    if mode == Q40_NO_LARGE:
        mode = "avx512"
    if q8_one_grain is not None:
        mode = q8_one_isa(mode)
    q8 = Q8_AVX2.get(mode) if compare_q8_avx2 else None
    if q8 is not None:
        mode = "avx2"
    disabled = mode.endswith("_no_fold6")
    mode = mode.removesuffix("_no_fold6")
    prompt_suffix = Q50_NO_PROMPT if q50_prompt else Q40_NO_PROMPT
    prompt_off = mode.endswith(prompt_suffix)
    mode = mode.removesuffix(prompt_suffix)
    stock_block = compare_block and mode.endswith(BLOCK32[compare_block])
    if stock_block:
        mode = mode.removesuffix(BLOCK32[compare_block])
    stock_q5 = mode.endswith("_no_q5")
    mode = mode.removesuffix("_no_q5")
    lines = stderr.decode(errors="replace").splitlines()
    if arm == Q40_NO_LARGE or (q40_large and arm == "avx512"):
        q40_split_products(arm, lines, checking, prompt)
    matches = [m for line in lines if (m := KERNEL.match(line))]
    tiled = {m[0] for line in lines if (m := MAPPED_AVX2.match(line))}
    tags = {m[1] for m in matches}
    if mode == "upstream":
        if lines.count(UPSTREAM) != 1 or any(
                line.startswith("llmcpu ") and line not in (UPSTREAM, "llmcpu checker repack disabled")
                for line in lines):
            raise ValueError("Expected an independent b13171 checker without llmcpu hooks")
        return [UPSTREAM]
    if mode == "native":
        if any(line.startswith("llmcpu ") for line in lines):
            raise ValueError("Expected an upstream build for the timing-only control")
    elif mode == "avx2":
        # Q6_K and other operators may legitimately stay on stock routines.
        active = no_repack or compare_q5 or q8 is not None or "llmcpu Q4_K AVX2-FMA" in lines
        if (not active or VL in lines or
                tags & {"AVX-VNNI", "AVX-512 VNNI"} or
                any(line in lines for line in ("llmcpu Q4_K stock", "llmcpu Q4_K_batch stock"))):
            raise ValueError("Expected AVX2 dispatch without VNNI")
    elif stock_block:
        # A purely Q4_0 model can have no other wide product.
        if mode == "vnni256" and "AVX-512 VNNI" in tags:
            raise ValueError(f"Unexpected wide dispatch in the 256-bit {compare_block} control")
    elif (not tags or (mode == "stock" and (tags != {"stock"} or tiled)) or
          (mode == "vnni256" and "AVX-VNNI" not in tags) or
          ("AVX-512 VNNI" in tags) != (mode in ("avx512", "previous_avx512"))):
        raise ValueError(f"Missing or unexpected kernel dispatch for {mode}")
    avx2 = AVX2_EVENTS.intersection(lines)
    if mode == "stock" and avx2:
        raise ValueError("Unexpected AVX2 dispatch in stock mode")
    seen = {m[0] for m in matches} | tiled | avx2 | ({VL} if VL in lines else set())
    if Q50_VL in lines:
        if mode != "vnni256" or (q50_prompt and prompt_off):
            raise ValueError(f"Unexpected Q5_0 AVX-512VL prompt in {mode}")
        seen.add(Q50_VL)
    if Q40_VL in lines:
        if mode != "vnni256":
            raise ValueError(f"Unexpected Q4_0 AVX-512VL prompt in {mode}")
        seen.add(Q40_VL)
    if compare_fold6 and mode in Q4_ISA:
        isa = Q4_ISA[mode]
        products = {s for s in seen if s.startswith(("llmcpu folded Q6_K tiled prompt ",
                                                     "llmcpu Q6_K routed tiled ", "llmcpu Q6_K tiled "))}
        if disabled and products:
            raise ValueError(f"Unexpected Q6_K tiles in {mode} control")
        if not disabled and not any(s.endswith(" " + isa) for s in products):
            raise ValueError(f"Missing {isa} Q6_K prompt tiles")
    # A CPU feature banner or the Q8_K conversion can run even if the
    # multiplication fell back. Check actual products on both workloads.
    if q8_one_grain is not None and mode in (*Q8_ONE, "stock"):
        q8_one_products(arm, q8_one_grain, lines, seen, prompt, checking)
    elif q8 is not None:
        observed = ("llmcpu Q8_0 GEMV AVX2-FMA" in seen, "llmcpu Q8_0 prompt AVX2-FMA" in seen)
        if observed != q8 or (not q8[0] and "llmcpu Q8_0 stock" not in seen):
            raise ValueError(f"Expected Q8_0 AVX2 generation and prompt dispatch {q8}, got {observed}")
    elif compare_block and mode in Q4_ISA:
        block_products(compare_block, mode, lines, stock_block, prompt, checking, prompt_off, q40_vl)
    elif stock_q5:
        products = {s for s in seen if s.startswith("llmcpu Q5_K ")}
        if products != {"llmcpu Q5_K raw stock"}:
            raise ValueError(f"Expected stock Q5_K products in {mode} control")
    elif (mode in Q4_ISA and not compare_fold6 and not compare_q8_avx2 and
          (compare_q5 or (no_repack and (mode == "avx2" or require_q4)))):
        isa = Q4_ISA[mode]
        kind = "Q5_K" if compare_q5 else "Q4_K"
        if not any(f"llmcpu {kind} raw {op} {isa}" in seen for op in ("dot", "GEMV")):
            raise ValueError(f"Missing mapped {kind} {isa} dispatch for single-token generation")
        if prompt >= 8 and not any(f"llmcpu {kind} {op} {isa}" in seen for op in ("tiled", "routed tiled")):
            raise ValueError(f"Missing mapped {kind} {isa} dispatch for tiled prompts")
    return sorted(seen | {line for line in lines if TILES.fullmatch(line)})


def check_logits(binary, mode, model, threads, no_repack=False, require_q4=False, compare_fold6=False,
                 compare_q5=False, compare_block=None, compare_q8_avx2=False, q8_one_grain=None, q40_vl=False,
                 q50_prompt=False, q40_large=False):
    cmd = [binary, model, str(threads), str(threads)]
    env = run_environment(mode, q8_one_grain)
    if no_repack:
        env["LLMCPU_CHECK_ROW_MAJOR"] = "1"
    with tempfile.TemporaryFile() as log, subprocess.Popen(
            cmd, env=env, stdout=subprocess.PIPE, stderr=log) as proc:
        try:
            values, _ = read_stream(proc.stdout)
            if proc.wait(timeout=60):
                raise RuntimeError(f"{mode} checker exited with status {proc.returncode}")
        except BaseException:
            proc.kill()
            raise
        log.seek(0)
        stderr = log.read()
        if no_repack != (b"llmcpu checker repack disabled" in stderr.splitlines()):
            layout = "row-major" if no_repack else "repacked"
            raise ValueError(f"{mode} checker did not confirm the {layout} layout")
        return values, evidence(mode, stderr, no_repack=no_repack, require_q4=require_q4,
                                compare_block=compare_block, checking=True, q8_one_grain=q8_one_grain, q40_vl=q40_vl,
                                q50_prompt=q50_prompt, q40_large=q40_large,
                                compare_fold6=compare_fold6, compare_q5=compare_q5, compare_q8_avx2=compare_q8_avx2)


def cuda_evidence(stderr, audit):
    log = stderr.decode(errors="replace").replace("\r\n", "\n")
    devices = re.findall(r"^llama_prepare_model_devices: using device (.*)$", log, re.M)
    gpu = re.fullmatch(r"CUDA0 \(([\w .()+-]+)\) \([^)]+\) - \d+ MiB free", devices[0]) if len(devices) == 1 else None
    counts = re.findall(r"^load_tensors: offloaded (\d+)/(\d+) layers to GPU$", log, re.M)
    assigned = re.findall(r"^load_tensors: layer +(\d+) assigned to device (\w+), is_swa = [01]$", log, re.M)
    layers = len(assigned)
    if (not gpu or not 2 <= layers <= 999 or counts != [(str(layers), str(layers))] or
            "cannot be used with preferred buffer type CUDA0," in log or "MoE cache size =" in log or
            assigned != [(str(i), "CUDA0") for i in range(layers)]):
        raise ValueError("Expected every repeating and output layer on CUDA0")
    for kind, minimum in (("model", 1), ("compute", 2)):
        sizes = re.findall(rf"^\w+: +CUDA0 {kind} buffer size = +(\d+\.\d+) MiB$", log, re.M)
        if sum(float(s) > 0 for s in sizes) < minimum:
            raise ValueError(f"Missing CUDA0 {kind} buffers")
    proof = dict(device="CUDA0", gpu=gpu[1], offloaded_layers=layers)
    if audit:
        # The graph debug callback can log every token. Never time it.
        sections = log.split("llama-bench: benchmark 2/2: starting\n")
        if len(sections) != 2:
            raise ValueError("Missing or ambiguous CUDA preflight workloads")
        marker = r"^(?:ggml_backend_cuda_graph_compute: CUDA graph warmup complete|CUDA Graph id [1-9]\d* reused)$"
        proof["graph_preflight"] = {}
        for i, kind in enumerate(("prompt", "generation"), 1):
            prefix = f"llama-bench: benchmark {i}/2: "
            before, _, runs = sections[i-1].partition(prefix + f"{kind} run 1/2\n")
            match = re.search(marker, runs, re.M)
            if prefix + f"warmup {kind} run\n" not in before or not match:
                raise ValueError(f"Missing CUDA graph execution during {kind} preflight")
            proof["graph_preflight"][kind] = match[0]
    return proof


def measure(binary, mode, args, verified_cuda=None, *, traces=None, q40_vl=False):
    cuda = mode == "cuda"
    compare_cuda = bool(getattr(args, "cuda_dir", None))
    repack = not getattr(args, "no_repack", False)
    audit = cuda and verified_cuda is None
    # The preflight exits before timing. In each fresh process the first
    # repetition after llama-bench's warmup can still capture a CUDA graph.
    repeats = 2 if audit else args.repeats + int(compare_cuda)
    grain = getattr(args, "q8_one_grain", None)
    block = getattr(args, "compare_block", None)
    q50_prompt = getattr(args, "compare_q50_prompt", False)
    env = run_environment(mode, grain)
    cmd = [binary, "-m", args.model, "-t", str(args.threads), "-ngl", "999" if cuda else "0", "-o", "jsonl",
           "-r", str(repeats), "-p", str(args.prompt), "-n", str(args.generate)]
    if not repack:
        cmd += ["--repack", "0"]
    if compare_cuda:
        env = {k: v for k, v in env.items() if not k.startswith("GGML_")}
        cmd.append("--verbose")
    if cuda:
        cmd += ["--device", "CUDA0"]
        if audit:
            cmd.append("--progress")
            env["GGML_CUDA_GRAPH_DEBUG"] = "1"
    if args.mask:
        cmd += ["-C", hex(args.mask), "--cpu-strict", "1"]
    run = subprocess.run(cmd, env=env, capture_output=True, check=True)
    if args.mask and b"failed to set affinity mask" in run.stderr:
        raise ValueError("llama-bench could not apply the selected CPU mask")
    if cuda:
        proof = cuda_evidence(run.stderr, audit)
        if not audit and any(verified_cuda[k] != v for k, v in proof.items()):
            raise ValueError("CUDA device or layer count changed after preflight")
    else:
        observed = evidence(mode, run.stderr, no_repack=not repack, prompt=args.prompt, q8_one_grain=grain,
                            require_q4=getattr(args, "include_avx2", False),
                            compare_fold6=getattr(args, "compare_fold6", False),
                            compare_block=block, q40_vl=q40_vl, q50_prompt=q50_prompt,
                            q40_large=getattr(args, "compare_q40_large", False),
                            compare_q5=getattr(args, "compare_q5", False),
                            compare_q8_avx2=getattr(args, "compare_q8_avx2", False))
        if traces is not None:
            traces[mode] = observed
    rows = [json.loads(line) for line in run.stdout.splitlines()]
    if len(rows) != 2:
        raise ValueError("Expected exactly one prompt and one generation result")
    result = {}
    for name, row, p, n in (("prompt", rows[0], args.prompt, 0), ("decode", rows[1], 0, args.generate)):
        expected = dict(n_prompt=p, n_gen=n, n_depth=0, n_gpu_layers=999 if cuda else 0, n_threads=args.threads,
                        cpu_mask=hex(args.mask), cpu_strict=bool(args.mask), backends="CUDA" if cuda else "CPU",
                        model_filename=str(args.model))
        if compare_cuda:
            expected.update(CONTEXT, devices="CUDA0" if cuda else "auto")
        if row.get("repack") is not repack:
            raise ValueError(f"Unexpected repack setting for {mode} {name}")
        if cuda and proof["gpu"] not in str(row.get("gpu_info", "")).split(", "):
            raise ValueError("CUDA0 missing from the reported GPU list")
        if any(row.get(k) != v for k, v in expected.items()):
            raise ValueError(f"Wrong model, CPU settings or workload for {mode} {name}")
        samples = row.get("samples_ns")
        if (not isinstance(samples, list) or len(samples) != repeats or
                not all(type(t) is int and t > 0 for t in samples)):
            raise ValueError(f"Invalid {mode} {name} timing samples")
        result[name] = samples
    return proof if audit else result


def summarize(rounds, workload, tokens):
    rates = {mode: [median(tokens * 1e9 / ns for ns in sample[mode][workload]) for sample in rounds]
             for mode in rounds[0]}
    summary = dict(median_tokens_s={k: round(median(v), 3) for k, v in rates.items()})
    for mode in ("avx512", "avx2", "vnni256"):
        if mode in rates:
            summary[f"median_paired_{mode}_over"] = {
                k: round(median(a / b for a, b in zip(rates[mode], v)), 4)
                for k, v in rates.items() if k != mode}
        if mode + "_prior" in rates:
            pairs = zip(rates[mode + "_static"], rates[mode + "_prior"])
            summary[f"median_paired_{mode}_static_over_prior"] = round(median(a / b for a, b in pairs), 4)
    return summary


def benchmark(args):
    modes = {"stock": args.bin_dir}
    narrow = args.compare_q40_prompt or args.compare_q50_prompt
    if args.compare_q40_large:
        modes["avx512"] = modes[Q40_NO_LARGE] = args.bin_dir
    elif args.compare_q8_one:
        for isa in Q8_ONE if args.compare_q8_one == "all" else [args.compare_q8_one]:
            if isa != "avx512":
                modes[isa + "_prior"] = args.bin_dir
            modes[isa + "_static"] = modes[isa] = args.bin_dir
    else:
        if args.only_avx2 or args.include_avx2 or narrow:
            modes["avx2"] = args.bin_dir
        if not args.only_avx2:
            modes["vnni256"] = args.bin_dir
            if not narrow:
                modes["avx512"] = args.bin_dir
    if args.compare_fold6:
        # Keep every other optimization unchanged for each ISA pair.
        modes.update({name + "_no_fold6": args.bin_dir for name in modes if name in Q4_ISA})
    if args.compare_block and not args.compare_q40_large:
        suffix = BLOCK32[args.compare_block]
        if narrow:
            suffix = Q50_NO_PROMPT if args.compare_q50_prompt else Q40_NO_PROMPT
        modes.update({name + suffix: args.bin_dir for name in modes if name in Q4_ISA})
    if args.compare_q5:
        modes.update({name + "_no_q5": args.bin_dir for name in modes if name in Q4_ISA})
    if args.compare_q8_avx2:
        modes.update({name: args.bin_dir for name in Q8_AVX2})
    if args.base_dir:
        modes["base"] = args.base_dir
    if args.previous_avx512_dir:
        modes["previous_avx512"] = args.previous_avx512_dir
    if args.native_dir:
        modes["native"] = args.native_dir
    if args.cuda_dir:
        modes["cuda"] = args.cuda_dir
    probe = args.bin_dir / ("check-kquants" + EXE)
    # A concurrent rebuild must not silently mix two versions in one report.
    tools = {"probe": probe}
    if args.reference_dir:
        tools["upstream_checker"] = args.reference_dir / ("check-desktop-logits" + EXE)
    for label, folder in (("current", args.bin_dir), ("base", args.base_dir),
                          ("previous_avx512", args.previous_avx512_dir),
                          ("native", args.native_dir), ("cuda", args.cuda_dir)):
        if folder:
            if not args.check_only:
                tools[label + "_bench"] = folder / ("llama-bench" + EXE)
            if label not in TIMING_ONLY:
                tools[label + "_checker"] = folder / ("check-desktop-logits" + EXE)
    identities = {p: weight_cache.identity(p) for p in tools.values()}
    env = environment("avx2" if args.only_avx2 or args.compare_q8_one == "avx2" else "avx512")
    flags = json.loads(subprocess.check_output([probe, "--features"], env=env))
    if "avx2" in modes and flags.get("AVX2") != 1:
        raise ValueError("This CPU must support AVX2")
    if "vnni256" in modes and not (flags.get("AVX_VNNI") or flags.get("VNNI_VL")):
        if narrow:
            raise ValueError("256-bit VNNI is unavailable. Use --only-avx2 for the narrow prompt comparison.")
        if args.compare_q8_one:
            raise ValueError("256-bit VNNI is unavailable. Use --compare-q8-one avx2.")
    if "avx512" in modes and flags.get("VNNI_512") != 1:
        if args.compare_q40_large:
            raise ValueError("--compare-q40-large requires AVX-512 VNNI")
        raise ValueError("AVX-512 VNNI is unavailable. Use --only-avx2, adding --compare-q5 for Q5_K.")
    features = {name: int(flags[name]) for name in ("AVX2", "AVX_VNNI", "VNNI_VL", "VNNI_512")}
    # Probe with full dispatch. On dual-encoding CPUs VNNI_VL reports
    # zero for ordinary VEX products, but 3x8 can still use EVEX registers.
    q40_vl = bool(features["VNNI_512"])
    if args.compare_q50_prompt and "vnni256" in modes and not q40_vl:
        raise ValueError("Q5_0 defaults require AVX-512VL VNNI for this arm. Use --only-avx2.")
    binaries = {name: weight_cache.sha256(p) for name, p in tools.items()}
    sources = weight_cache.sources(args.model)
    shards = [dict(bytes=p.stat().st_size, sha256=weight_cache.sha256(p))
              for p in weight_cache.shards(args.model)]

    traces = {}
    checks = {mode: folder for mode, folder in modes.items() if mode not in TIMING_ONLY}
    if args.reference_dir:
        checks["upstream"] = args.reference_dir
    for mode, folder in checks.items():
        values, traces[mode] = check_logits(folder / ("check-desktop-logits" + EXE), mode,
                                             args.model, args.threads, args.no_repack, args.include_avx2,
                                             args.compare_fold6, args.compare_q5,
                                             compare_block=args.compare_block, compare_q8_avx2=args.compare_q8_avx2,
                                             q8_one_grain=args.q8_one_grain, q40_vl=q40_vl,
                                             q50_prompt=args.compare_q50_prompt, q40_large=args.compare_q40_large)
        if mode == "stock":
            reference = values
        elif values != reference:
            raise ValueError(f"{mode} inputs, top IDs or logits differ from stock")
        print(f"{mode} checked {values['logits']:,} logits", file=sys.stderr, flush=True)

    cuda = measure(tools["cuda_bench"], "cuda", args) if args.cuda_dir else None
    settings = dict(gpu_layers=0, repack=not args.no_repack)
    if args.compare_q8_one:
        settings["q8_one_grain"] = args.q8_one_grain
    if cuda:
        settings = dict(cpu_gpu_layers=0, context=CONTEXT, cuda=dict(**cuda, requested_gpu_layers=999),
                        discarded_first_ns=[])
    order = list(modes)
    rounds = []
    timed_rounds = 0 if args.check_only else (args.rounds or len(order))
    for i in range(timed_rounds):
        print(f"Round {i+1}  {' '.join(order)}", file=sys.stderr, flush=True)
        dispatch = {} if args.compare_q8_one or args.compare_block == "Q4_0" or narrow else None
        rounds.append({k: measure(modes[k] / ("llama-bench" + EXE), k, args, cuda,
                                  traces=dispatch, q40_vl=q40_vl) for k in order})
        if dispatch is not None:
            settings.setdefault("timing_evidence", []).append(dispatch)
        if cuda:
            # Drop the same validated repetition on every CPU and GPU arm.
            discarded = {}
            for mode, sample in rounds[-1].items():
                discarded[mode] = {name: times.pop(0) for name, times in sample.items()}
            settings["discarded_first_ns"].append(discarded)
        order = order[1:] + order[:1]
    if weight_cache.sources(args.model) != sources:
        raise ValueError("The model changed during benchmarking")
    if any(weight_cache.identity(p) != before for p, before in identities.items()):
        raise ValueError("The executables changed during benchmarking")
    report = dict(shards=shards, binaries_sha256=binaries, features=features, threads=args.threads,
                  **settings, parity=dict(chunks=CHUNKS, matching=list(traces), evidence=traces, **reference))
    if hasattr(os, "sched_getaffinity"):
        report["checker_affinity"] = sorted(os.sched_getaffinity(0))
    if not args.check_only:
        report.update(benchmark_mask=hex(args.mask), warmup=True, prompt_tokens=args.prompt,
                      decode_tokens=args.generate, repeats=args.repeats,
                      timing_only=[name for name in TIMING_ONLY if name in modes],
                      prompt=summarize(rounds, "prompt", args.prompt),
                      decode=summarize(rounds, "decode", args.generate), rounds_ns=rounds)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=resolve_model)
    p.add_argument("--bin-dir", type=Path, default=ROOT / "build" / ("desktop" if EXE else "linux") / "bin")
    p.add_argument("--base-dir", type=Path, help="Earlier llmcpu binaries without AVX-512 kernels")
    p.add_argument("--previous-avx512-dir", type=Path, help="Another llmcpu build with full-width AVX-512 dispatch")
    p.add_argument("--reference-dir", type=Path, help="Unmodified b13171 checker for parity only (LLMCPU_REFERENCE_ONLY)")
    p.add_argument("--check-only", action="store_true", help="Verify scores without building or running llama-bench")
    p.add_argument("--native-dir", type=Path, help="Upstream native llama-bench, timing only")
    p.add_argument("--cuda-dir", type=Path, help="b13171 CUDA llama-bench directory, timing only on CUDA0")
    p.add_argument("--no-repack", action="store_true", help="Check and time the original row-major GGUF layout")
    comparison = p.add_mutually_exclusive_group()
    comparison.add_argument("--compare-fold6", action="store_true",
                            help="Repeat each selected ISA with only its Q6_K prompt tiles disabled")
    for block, suffix in BLOCK32.items():
        comparison.add_argument("--compare-" + suffix.removeprefix("_no_"), action="store_const",
                                const=block, dest="compare_block",
                                help=f"Check mapped {block} products and repeat with only those kernels disabled")
    comparison.add_argument("--compare-q40-large", action="store_true",
                            help="Toggle AVX-512 split K on mapped Q4_0 projections from 8960 to 1536")
    comparison.add_argument("--compare-q40-prompt", action="store_true",
                            help="Toggle only mapped Q4_0 prompts on AVX2 and 256-bit VNNI, or use --only-avx2")
    comparison.add_argument("--compare-q50-prompt", action="store_true",
                            help="Toggle only mapped Q5_0 prompts on AVX2 and AVX-512VL VNNI, or use --only-avx2")
    comparison.add_argument("--compare-q5", action="store_true",
                            help="Check Q5_K prompt and decode kernels and repeat with only those kernels disabled")
    comparison.add_argument("--compare-q8-avx2", action="store_true",
                            help="Test each combination of the AVX2 Q8_0 prompt and generation kernels")
    comparison.add_argument("--compare-q8-one", choices=(*Q8_ONE, "all"),
                            help="Compare mapped Q8_0 GEMV with prior kernels, static rows and queued rows")
    p.add_argument("--q8-one-grain", type=int,
                   help="Max rows per queued job (default 128). Needs at least 2 x threads x grain output rows")
    isa = p.add_mutually_exclusive_group()
    isa.add_argument("--include-avx2", action="store_true", help="Also test AVX2 with VNNI disabled")
    isa.add_argument("--only-avx2", action="store_true", help="Compare AVX2 with stock, skipping VNNI modes")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--mask", type=parse_mask, default=0,
                   help="Pin llama-bench workers to this hexadecimal CPU mask")
    p.add_argument("--prompt", type=int, default=128)
    p.add_argument("--generate", type=int, default=32)
    p.add_argument("--rounds", type=int, help="Number of rotations, defaults to one round per build or mode")
    p.add_argument("--repeats", type=int, default=1, help="Retained repetitions per workload and invocation")
    p.add_argument("--out", type=Path, help="Write a new JSON file instead of printing to stdout")
    args = p.parse_args()
    if args.check_only and (args.native_dir or args.cuda_dir):
        p.error("--native-dir and --cuda-dir supply timing-only controls")
    if args.only_avx2 and args.previous_avx512_dir:
        p.error("--previous-avx512-dir requires AVX-512")
    if args.no_repack and args.cuda_dir:
        p.error("CUDA comparisons require the default repacking")
    if args.compare_fold6 and not args.check_only and args.prompt < 8:
        p.error("Q6_K tiles need at least eight prompt tokens")
    if args.compare_q40_large:
        if args.only_avx2 or args.include_avx2:
            p.error("--compare-q40-large needs full-width AVX-512")
        if not args.check_only and args.prompt < 16:
            p.error("Split Q4_0 products need at least 16 prompt tokens")
        args.compare_block = "Q4_0"
    if args.compare_q40_prompt or args.compare_q50_prompt:
        if args.previous_avx512_dir:
            p.error("Narrow prompt comparisons exclude full-width AVX-512")
        if not args.check_only and args.prompt < 8:
            p.error("Narrow products need at least eight prompt tokens")
        args.compare_block = "Q5_0" if args.compare_q50_prompt else "Q4_0"
    if args.compare_block and not args.no_repack:
        p.error("Q4_0 and Q5_0 product comparisons require --no-repack")
    if args.compare_block == "Q5_0" and not args.compare_q50_prompt and not args.only_avx2 and not args.check_only and args.prompt < 16:
        p.error("Use at least 16 prompt tokens to compare Q5_0 tiles")
    if args.compare_q5 and not args.check_only and args.prompt < 8:
        p.error("Q5_K tiles need at least eight prompt tokens")
    if args.compare_q8_one:
        if not args.no_repack or args.threads < 2:
            p.error("--compare-q8-one needs --no-repack and at least two threads on a non-NUMA pool")
        if args.only_avx2 or args.include_avx2:
            p.error("Select the ISA with --compare-q8-one instead of --only-avx2 or --include-avx2")
        if args.q8_one_grain is None:
            args.q8_one_grain = 128
        if not 32 <= args.q8_one_grain <= 4096 or args.q8_one_grain % 8:
            p.error("--q8-one-grain must be a multiple of eight from 32 through 4096")
    elif args.q8_one_grain is not None:
        p.error("--q8-one-grain requires --compare-q8-one")
    if args.compare_q8_avx2 and not args.check_only and args.prompt < 4:
        p.error("Q8_0 AVX2 prompt products need at least four prompt tokens")
    if (not 1 <= args.threads <= 256 or min(args.prompt, args.generate, args.repeats) < 1 or
            (args.rounds is not None and args.rounds < 1)):
        p.error("Use 1 to 256 threads and positive token and trial counts")
    if args.mask and args.mask.bit_count() != args.threads:
        p.error("Select one logical CPU per thread in --mask")
    if args.out and args.out.exists():
        p.error("Choose a new output path")
    data = benchmark(args)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
            f.write("\n")
        keys = ("parity",) if args.check_only else ("prompt", "decode")
        print(json.dumps({k: data[k] for k in keys}, indent=2))
    else:
        print(json.dumps(data, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        sys.exit(str(exc))
