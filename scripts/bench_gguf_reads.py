"""Time the pinned GPT-OSS GGUF with actual selected expert read-ahead on Linux.

Close other servers using this file before --drop-gguf. Only this owned,
hash-checked GGUF receives DONTNEED. The file lock is advisory.
"""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import stat
from statistics import median
import sys
from unittest.mock import patch

from bench_reads import CTX, PROMPTS, measure_pair, probe, resident_pages
from check_desktop import CHUNKS
import fetch_desktop
import local
import weight_cache


MODEL = "gpt-oss-20b"
MODES = {"mapped": "mapped", "projection": "stream-gguf", "layer": "stream-gguf"}
EVENT = re.compile(r"llmcpu raw GGUF demand routes (\d+) projections (\d+) selected_bytes (\d+) "
                   r"hint_bytes (\d+) fallback (\d+)")
EXPERT = 2880*2880//32*17*3
SINGLE = 24*4*EXPERT
PLANES = ("observe", "issue")
NEXT_FIELDS = "cold waiting unavailable scores candidates selected ready sent expired errors suppressed".split()
WINDOW = 2 << 20
STARTUP = "llmcpu route metadata"
MISSES = "llmcpu next metadata"


def modes(next_plane=None, *, scores=False, route_metadata=False):
    if not next_plane and not route_metadata:
        return MODES
    names = ["layer", "meta"] if route_metadata else ["layer"]
    if next_plane:
        names.extend(PLANES if next_plane == "both" else (next_plane,))
    arms = dict.fromkeys(names, "stream-gguf")
    return {"mapped": "mapped", **arms} if scores else arms


@contextmanager
def owned_gguf(path, expected, size, drop):
    import fcntl
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as file:
        s = os.fstat(fd)
        if not stat.S_ISREG(s.st_mode) or s.st_size != size:
            raise ValueError("Wrong GGUF size or type")
        if drop:
            if s.st_nlink != 1 or s.st_uid != os.geteuid():
                raise ValueError("Only a private, owned model may be advised away")
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if hashlib.file_digest(file, "sha256").hexdigest() != expected:
            raise ValueError("Expected the pinned model SHA-256")

        def verify():
            now = os.stat(path, follow_symlinks=False)
            for field in ("st_ino", "st_dev", "st_size", "st_mtime_ns", "st_ctime_ns"):
                if getattr(s, field) != getattr(now, field):
                    raise ValueError("GGUF changed")

        def prepare():
            verify()
            if drop:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            pages = resident_pages(fd)
            if drop and pages:
                raise ValueError(f"{pages} GGUF pages stayed resident")
            return pages

        yield prepare
        verify()


def counters(line, prefix, fields):
    words = line.removeprefix(prefix + " ").split()
    if (not line.startswith(prefix + " ") or words[::2] != fields or len(words) != 2*len(fields) or
            any(not re.fullmatch("[0-9]+", value) for value in words[1::2])):
        raise ValueError(f"Malformed {prefix} trace")
    return dict(zip(fields, map(int, words[1::2]), strict=True))


def next_counts(line, mode, hints, singleton):
    x = counters(line, f"llmcpu next plane {mode}", NEXT_FIELDS)
    # Each eligible layer needs at least 8 MiB of ordinary hints. Every
    # candidate is a 2 MiB window and costs four times its size in that budget.
    backoff = mode == "issue" and x["candidates"] >= 8 and 4*x["selected"] < 3*x["candidates"]
    if not (x["scores"] + x["unavailable"] <= x["waiting"] <= x["cold"] <= 23 and
            x["ready"] <= x["selected"] <= x["candidates"] <= (4 if singleton else 8)*x["scores"] and
            x["sent"] == (x["candidates"] if mode == "issue" else 0) and
            (max(x["cold"], x["candidates"]) + x["suppressed"])*4*WINDOW <= hints and
            x["errors"] == x["expired"] == 0 and
            x["suppressed"] <= (24-x["cold"] if backoff else 0)):
        raise ValueError(f"Inconsistent next-plane evidence: {x}")
    return x


def priority(line, dense, cold):
    x = counters(line, STARTUP, "cold tensors logical pages sent calls moved ok".split())
    if x["ok"] != 1 or x["cold"] != int(dense):
        raise ValueError("Invalid metadata plan or dense hint")
    if x["cold"]:
        # 24 FP32 norm, bias and router triples. A router can span 91 pages.
        if not (x["tensors"] == 72 and x["logical"] == 9_126_912 and x["moved"] == 24 and
                2229 <= x["pages"] <= 2328 and x["calls"] <= 72 and
                x["calls"] <= x["sent"] <= min(x["pages"], 91*x["calls"])):
            raise ValueError("Inconsistent metadata coverage")
    elif any(v for k, v in x.items() if k != "ok"):
        raise ValueError("Unexpected warm metadata activity")
    if cold and not x["sent"]:
        raise ValueError("No metadata pages advised on a cold run")
    return x


def proof(lines, mode, steps, *, checks=False, cold=False, route_metadata=False):
    for expected in ("llmcpu Q8_0 rows AVX-512 VNNI", "llmcpu MXFP4 rows AVX-512 VNNI"):
        if expected not in lines:
            raise ValueError(f"Missing CPU kernel: {expected}")
    if ("llmcpu enabled GGUF expert streaming" in lines) != (mode != "mapped"):
        raise ValueError("Unexpected GGUF streaming selection")
    plane = mode in PLANES
    reader = mode in ("layer", "meta") or plane
    dense = "llmcpu prefetched dense GGUF tensors" in lines
    logs = [s for s in lines if s.startswith(("llmcpu raw GGUF demand", "llmcpu next plane", STARTUP, MISSES))]
    startup = None
    if mode == "meta" or (plane and route_metadata):
        startup = priority(logs.pop(0) if logs else "", dense, cold)
    # Earlier runtimes have no first-miss breakdown. Once emitted, require
    # exactly one per graph between its forecast and its demand record.
    causes = plane and (route_metadata or any(s.startswith(MISSES) for s in logs))
    misses = []
    stride = 1 + int(plane) + int(causes)
    expected = len(CHUNKS) if steps is None else steps+1 if checks else 2*steps
    count = expected*stride if reader else 0
    if len(logs) != count:
        raise ValueError(f"Expected {count} read events in {mode}, found {len(logs)}")
    submitted, logical, forecasts = [], [], []
    for i, line in enumerate(logs[stride-1::stride]):
        match = EVENT.fullmatch(line)
        if not match:
            raise ValueError("Unknown raw read event")
        layers, projections, selected, hints, fallback = map(int, match.groups())
        # At most four new experts per input in each layer. The first
        # graph of a server request can be a multi-token prompt.
        width = CHUNKS[i] if steps is None else 1 if checks or i % steps else 8
        if (layers != 24 or projections != 72 or fallback or selected % EXPERT or
                not SINGLE <= selected <= min(width, 8)*SINGLE or hints > selected):
            raise ValueError(f"Wrong layer coverage: {line}")
        if plane:
            x = next_counts(logs[i*stride], mode, hints, width == 1)
            if width > 64 and any(x.values()):
                raise ValueError("Prediction on an unsupported prompt width")
            if causes:
                reason = counters(logs[i*stride+1], MISSES, "current next gate bias".split())
                if sum(reason.values()) != x["unavailable"]:
                    raise ValueError("First missing metadata counts disagree with unavailable scores")
                misses.append(reason)
            forecasts.append(x)
        submitted.append(hints)
        logical.append(selected)
    primary = None if checks else steps
    if cold and reader and not sum(submitted[:primary]):
        raise ValueError("No selected expert reads in the cold request")
    if plane:
        totals = {k: sum(x[k] for x in forecasts[:primary]) for k in NEXT_FIELDS}
        print(mode, "score run" if checks else "first request", totals, flush=True)
        if cold and mode == "issue" and not totals["sent"]:
            raise ValueError("No next-plane advice in the cold request")
    if not checks and logical[:steps] != logical[steps:]:
        raise ValueError("Expert selection size changed between requests")
    if mode != "projection" and "llmcpu GGUF expert read-ahead" in lines:
        raise ValueError("Unexpected per-projection read in a control or layer graph")
    stats = dict(dense_hint=dense,
                 per_tensor_hint="llmcpu GGUF expert read-ahead" in lines,
                 layer_hint_bytes=submitted, layer_selected_bytes=logical)
    if plane:
        stats["next_plane"] = forecasts
    if route_metadata or startup:
        stats["priority"] = startup
    if route_metadata or startup or causes:
        stats["metadata_misses"] = misses
    return stats


def environment(mode, route_metadata=False):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LLMCPU_", "GGML_"))}
    env["LLMCPU_RAW_DEMAND"] = "1" if mode in ("layer", "meta") or mode in PLANES else "0"
    if mode == "meta" or (mode in PLANES and route_metadata):
        env["LLMCPU_RAW_META"] = "1"
    if mode in PLANES:
        env["LLMCPU_RAW_NEXT"] = mode
    return env


def launch(args, mode, prepare):
    weights = modes(args.next_plane, route_metadata=args.route_metadata)[mode]
    env = environment(mode, args.route_metadata)
    row = dict(prelaunch_resident_pages=prepare())
    with patch.dict(os.environ, env, clear=True), local.running(
            args.model, "cpu", args.threads, CTX, mask=args.mask, batch_threads=args.threads,
            batch_mask=args.mask, weights=weights, bench=True) as client:
        if not client.checkpoints_disabled or client.weights != weights:
            raise ValueError("Wrong weight mode or active checkpoints")
        row.update(measure_pair(client, PROMPTS[args.prompt], args.steps))
    if args.next_plane or args.route_metadata:
        row["next_plane"] = []
    row.update(proof(client.evidence, mode, args.steps, cold=args.drop_gguf, route_metadata=args.route_metadata))
    return row


def check_scores(args):
    sha = fetch_desktop.PACKAGES[MODEL][2][args.model.name]
    checker = local.runtime("cpu", None, {}).with_name("check-desktop-logits")
    before = weight_cache.identity(checker)
    steps = args.steps if args.scores == "decode" else None
    results = {}
    with owned_gguf(args.model, sha, fetch_desktop.SINGLE_FILE_BYTES[MODEL], args.drop_gguf) as prepare:
        for mode, weights in modes(args.next_plane, scores=True, route_metadata=args.route_metadata).items():
            env = environment(mode, args.route_metadata)
            weight_cache.options(args.model, "cpu", weights, env)
            env.update(LLMCPU_STOCK="0", LLMCPU_TRACE="1", LLMCPU_CHECK_ROW_MAJOR="1")
            pages = prepare()
            scores, lines = probe(checker, args.model, args.threads, steps, env, mode)
            if "llmcpu checker repack disabled" not in lines:
                raise ValueError("Score check did not use the original GGUF layout")
            if results and results["mapped"]["scores"] != scores:
                raise ValueError(f"Input IDs, vocabulary scores or top tokens changed in {mode}")
            stats = proof(lines, mode, steps, checks=True, cold=args.drop_gguf, route_metadata=args.route_metadata)
            if args.next_plane or args.route_metadata:
                stats.setdefault("next_plane", [])
                if (mode not in ("mapped", "layer") and
                        stats["layer_selected_bytes"] != results["layer"]["layer_selected_bytes"]):
                    raise ValueError("Selected expert bytes changed from the layer control")
            results[mode] = dict(prelaunch_resident_pages=pages, scores=scores, **stats)
            print(mode, scores["logits"], "scores", sum(stats["layer_hint_bytes"]), "hint bytes", flush=True)
    if before != weight_cache.identity(checker):
        raise ValueError("Checker changed")
    report = dict(model_sha256=sha, checker_sha256=weight_cache.sha256(checker), threads=args.threads,
                  cpus=sorted(os.sched_getaffinity(0)), drop_gguf=args.drop_gguf, steps=steps, modes=results)
    if args.next_plane or args.route_metadata:
        report["stage"] = args.next_plane or "meta"
        if args.route_metadata:
            report["route_metadata"] = True
        if steps in (None, 16):
            name = "oss-full.json" if steps is None else "oss-active.json"
            path = Path(__file__).resolve().parents[1] / "results" / "desktop" / "read-ahead" / name
            expected = json.loads(path.read_text(encoding="utf-8"))
            if sha != expected["model_sha256"] or results["mapped"]["scores"] != expected["modes"]["mapped"]["scores"]:
                raise ValueError("Model or scores differ from the published reference")
    return report


def speedups(rounds, pairs, phases=("launch", "repeat")):
    return {f"{phase}_{metric}": {mode: median(r[a][phase][metric]/r[b][phase][metric] for r in rounds)
            for mode, (a, b) in pairs.items()} for phase in phases for metric in ("ttft_s", "wall_s")}


def run(args):
    sha = fetch_desktop.PACKAGES[MODEL][2][args.model.name]
    server = local.runtime("cpu", None, {})
    before = weight_cache.identity(server)
    rounds, order = [], list(modes(args.next_plane, route_metadata=args.route_metadata))
    control = order[0]
    with owned_gguf(args.model, sha, fetch_desktop.SINGLE_FILE_BYTES[MODEL], args.drop_gguf) as prepare:
        for i in range(args.rounds):
            batch = {}
            for mode in order:
                row = batch[mode] = launch(args, mode, prepare)
                baseline = rounds[0][control] if rounds else batch[control]
                if control == "layer" and row["layer_selected_bytes"] != baseline["layer_selected_bytes"]:
                    raise ValueError("Selected expert bytes changed from the layer control")
                if row["input_sha256"] != baseline["input_sha256"] or any(
                        row[phase]["output_sha256"] != baseline["first"]["output_sha256"] for phase in ("first", "repeat")):
                    raise ValueError("Input IDs or output tokens changed")
                print(i+1, mode, round(row["launch"]["ttft_s"], 3), round(row["launch"]["wall_s"], 3),
                      round(row["repeat"]["wall_s"], 3), sum(row["layer_hint_bytes"]), flush=True)
            rounds.append(batch)
            order = order[1:]+order[:1]
    if before != weight_cache.identity(server):
        raise ValueError("Server changed")
    report = dict(threads=args.threads, mask=args.mask, ctx=CTX, steps=args.steps, drop_gguf=args.drop_gguf,
                  model_sha256=sha, server_sha256=weight_cache.sha256(server), rounds=rounds)
    if control == "layer":
        pairs = {m: ("layer", m) for m in rounds[0] if m != "layer"}
        report.update(stage=args.next_plane or "meta", cpus=sorted(os.sched_getaffinity(0)), prompt=args.prompt,
                      median_paired_speedup_over_layer=speedups(rounds, pairs))
        if args.route_metadata:
            report["route_metadata"] = True
            if args.next_plane:
                pairs = {m: ("meta", m) for m in rounds[0] if m in PLANES}
                report["median_paired_speedup_over_meta"] = speedups(rounds, pairs, ("launch", "first", "repeat"))
    else:
        pairs = {m: (m, "layer") for m in ("mapped", "projection")}
        report.update(prompt=PROMPTS[args.prompt], median_paired_layer_speedup=speedups(rounds, pairs))
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--threads", type=int)
    p.add_argument("--mask")
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--prompt", choices=PROMPTS, default="tiny")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--drop-gguf", action="store_true")
    p.add_argument("--scores", choices=("decode", "full"),
                   help="Check full vocabulary scores on singletons or 456 prompt positions instead of timing")
    p.add_argument("--next-plane", choices=(*PLANES, "both"),
                   help="Compare the layer reader with predicted windows. Observe logs only, issue sends advice. "
                        "Use --scores full or --scores decode --steps 16 to verify published score hashes.")
    p.add_argument("--route-metadata", action="store_true",
                   help="Add a metadata-first control and use the same priority in the requested next-plane arms.")
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    if sys.platform != "linux" or args.rounds < 1 or not 1 <= args.steps <= 1024 or args.out.exists():
        p.error("Use Linux, a new output file, positive rounds and 1–1024 output tokens")
    args.model = local.resolve_model(MODEL)
    args.threads, args.mask = local.cpu_options(args.model, args.threads, args.mask)
    if not 1 <= args.threads <= 256 or (args.mask and int(args.mask, 16).bit_count() != args.threads):
        p.error("Choose 1 to 256 threads and a matching CPU mask")
    if args.scores and (args.mask or args.scores == "decode" and args.steps > 512):
        p.error("For score checks use taskset to set affinity and at most 512 singleton steps")
    obj = check_scores(args) if args.scores else run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")
    if not args.scores:
        print(obj["median_paired_speedup_over_layer" if args.next_plane or args.route_metadata else "median_paired_layer_speedup"])
        if "median_paired_speedup_over_meta" in obj:
            print(obj["median_paired_speedup_over_meta"])


if __name__ == "__main__":
    main()
