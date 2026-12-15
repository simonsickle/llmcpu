"""Group optional native operator timings by prefill and generation."""
import argparse
from collections import Counter, OrderedDict
import json
from pathlib import Path
import time

from bench_desktop import digest, workload
from local import MODEL_FILES, ROOT, cpu_options, measure, resolve_model, running
import weight_cache


class WorkingSet:
    """Fully associative LRU model, one whole matrix or expert projection per entry.

    This deliberately ignores activation traffic, prefetchers, tiling, hardware
    replacement and partial hits. It measures reuse distances in a weight trace.
    """
    def __init__(self, mib):
        self.budget = mib * 2**20
        self.data = OrderedDict()
        self.used = 0

    def visit(self, key, size):
        if key in self.data:
            if self.data[key] != size:
                raise ValueError("Inconsistent size of an operand in the matrix trace")
            self.data.move_to_end(key)
            return size
        while self.data and self.used + size > self.budget:
            self.used -= self.data.popitem(last=False)[1]
        if size <= self.budget:
            self.used += size
            self.data[key] = size
        return 0


def verification_windows(steps, widths=(2, 4, 8, 16, 32), *, aligned=False):
    """Pool matching matrix calls over sliding windows of single-token graphs.

    The call ordinal distinguishes repeated layers with shared weights.
    All metrics count logical operand bytes, never physical DRAM traffic.
    """
    result = {}
    for width in widths:
        if width < 2 or width in result:
            raise ValueError("Use distinct verification widths of at least two")
        starts = range(0, len(steps)-width+1, width if aligned else 1)
        if not starts or (aligned and len(steps)%width):
            continue
        direct = grouped = routed = union = 0
        for start in starts:
            used = {}
            for calls in steps[start:start+width]:
                for key, (size, mask, moe) in calls.items():
                    before = used.get(key, 0)
                    added = size * (mask & ~before).bit_count()
                    total = size * mask.bit_count()
                    direct += total
                    grouped += added
                    if moe:
                        routed += total
                        union += added
                    used[key] = before | mask
        result[width] = dict(windows=len(starts), direct=direct, grouped=grouped,
                             routed_direct=routed, routed_grouped=union)
    return result


def matrix_summary(graphs):
    caches = {mib: WorkingSet(mib) for mib in (36, 256, 1024, 2048, 4096, 8192, 16384, 32768)}
    result = {}
    previous = {}
    steps = []
    for phase in ("prompt", "decode"):
        shapes = Counter()
        seen = {}
        hits = Counter({budget: 0 for budget in caches})
        unique = logical = routed = routed_logical = repeated = comparable = 0
        for graph in graphs[phase]:
            used = {}
            calls, occurrences = {}, Counter()
            for fields in graph:
                tag, dtype, k, rows, experts, active, tokens, size, mask, elapsed = fields
                experts, active, tokens, size = map(int, (experts, active, tokens, size))
                mask = int(mask, 16)
                # A microbatch without requested logits can include empty
                # output-head nodes. They consume no projection weights.
                if tokens == 0:
                    continue
                if (experts < 1 or active < 1 or tokens < 1 or size < 1 or size % experts or
                        mask <= 0 or mask.bit_length() > experts or mask.bit_count() > tokens*active):
                    raise ValueError(f"Invalid operand trace {fields}")
                size //= experts
                if phase == "decode":
                    # A one-token graph may feed several internal vectors to one
                    # projection. Charge the selected weights once in both arms.
                    op = (tag, dtype, k, rows, experts, size)
                    calls[op, occurrences[op]] = (size, mask, experts > 1)
                    occurrences[op] += 1
                shape = f"{dtype} {k} x {rows}" + (f" x {experts} experts" if experts > 1 else "")
                shapes[shape] += int(elapsed)
                logical += size * tokens * active
                if experts > 1:
                    routed_logical += size * tokens * active
                while mask:
                    bit = mask & -mask
                    key = (tag, bit)
                    mask ^= bit
                    unique += size
                    seen[key] = size
                    if experts > 1:
                        routed += size
                        used[key] = size
                    for mib, cache in caches.items():
                        hits[mib] += cache.visit(key, size)
            if phase == "decode":
                steps.append(calls)
                if previous:
                    comparable += sum(used.values())
                    repeated += sum(n for key, n in used.items() if key in previous)
                previous = used
        result[phase] = dict(shape_us=dict(shapes.most_common()), logical_bytes=logical,
                             bytes_once_per_selected_projection_per_call=unique,
                             distinct_bytes=sum(seen.values()), routed_logical_bytes=routed_logical,
                             routed_bytes_once_per_selected_projection_per_call=routed,
                             simulated_weight_hit_bytes_by_mib=dict(hits))
        if comparable:
            result[phase].update(adjacent_routed_bytes=comparable, repeated_adjacent_routed_bytes=repeated)
        if phase == "decode":
            result[phase]["verification_windows"] = verification_windows(steps)
            # Aligned replay also measures the wide worker pool. Keep the
            # more expensive sliding-window estimate at its original widths.
            blocks = verification_windows(steps, (2, 4, 8, 16, 32, 64, 128, 256, 512), aligned=True)
            if blocks:
                result[phase]["verification_blocks"] = blocks
    return result


ZERO_FIELDS = ("products", "zero", "zero4", "zero8", "zero32", "signed4x32")


def zero_summary(lines):
    totals, rows = {}, []
    graphs = 0
    for line in lines:
        if line.startswith("llmcpu zeros "):
            _, _, kind, role, *values = line.split()
            counts = dict(zip(ZERO_FIELDS, map(int, values), strict=True))
            n, z, a, b, c, narrow = counts.values()
            if (role not in ("dense", "shared", "per-expert") or n <= 0 or
                    not n >= z >= a >= b >= c >= 0 or not c <= narrow <= n or
                    n%32 or a%4 or b%8 or c%32 or narrow%32):
                raise ValueError("Invalid activation stripe counts")
            rows.append((kind+" "+role, counts))
        elif line.startswith("llmcpu profile "):
            if line.split()[2] == "1":
                if not rows:
                    raise ValueError("Missing quantized products in decode graph")
                for key, counts in rows:
                    totals.setdefault(key, Counter()).update(counts)
                graphs += 1
            rows = []
    if rows or not graphs:
        raise ValueError("Missing or truncated decode stripe profile")
    return graphs, totals


def summarize(lines):
    totals = {"prompt": Counter(), "decode": Counter()}
    graphs = Counter()
    weights = []
    operands = []
    matrices = {"prompt": [], "decode": []}
    for line in lines:
        if line.startswith("llmcpu operand "):
            operands.append(line.split()[2:])
            continue
        if not line.startswith("llmcpu profile "):
            continue
        _, _, batch, *fields = line.split()
        if batch == "0":
            operands = []
            continue
        phase = "decode" if batch == "1" else "prompt"
        graphs[phase] += 1
        if operands:
            matrices[phase].append(operands)
            operands = []
        for field in fields:
            op, micros = field.rsplit("=", 1)
            if op == "weights":
                if phase == "decode":
                    weights.append(int(micros))
                continue
            totals[phase][op] += int(micros)
    if not all(totals.values()):
        raise RuntimeError("Missing prompt or decode profile. Build with -DLLMCPU_PROFILE=ON.")
    result = {phase: dict(graphs=graphs[phase], total_us=sum(t.values()), by_operator_us=dict(t.most_common()))
              for phase, t in totals.items()}
    if weights:
        result["decode"]["logical_matmul_weight_bytes_per_token"] = sum(weights) / len(weights)
    if any(matrices.values()):
        if operands or any(len(items) != graphs[phase] for phase, items in matrices.items()):
            raise ValueError("Incomplete matrix trace")
        for phase, stats in matrix_summary(matrices).items():
            result[phase]["matrices"] = stats
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", nargs="+", choices=list(MODEL_FILES))
    p.add_argument("--inputs", type=int, default=256)
    p.add_argument("--outputs", type=int, default=24)
    p.add_argument("--engine", choices=["cpu", "stock"], default="cpu")
    p.add_argument("--threads", type=int)
    p.add_argument("--mask")
    p.add_argument("--weights", choices=weight_cache.MODES, default="auto")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--matrices", action="store_true", help="Estimate weight reuse and break down matrix shapes")
    mode.add_argument("--zeros", action="store_true", help="Count empty 4, 8 and 32-value stripes in quantized decode")
    p.add_argument("--out", type=Path, default=ROOT / "local-runs" / time.strftime("profile-%Y%m%d-%H%M%S"))
    args = p.parse_args()
    if args.inputs < 2 or args.outputs < 2 or args.inputs + args.outputs > 4096:
        p.error("Choose at least two inputs and outputs, up to 4096 tokens combined.")
    if args.threads is not None and not 1 <= args.threads <= 256:
        p.error("Choose 1 to 256 CPU threads.")
    warmup = min(args.outputs, 3)
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.models:
        path = args.out / f"{name}-{args.engine}.json"
        if path.exists():
            raise FileExistsError(path)
        model = resolve_model(name)
        threads, mask = cpu_options(model, args.threads, args.mask)
        with running(model, args.engine, threads, 4096, mask=mask, profile=True, weights=args.weights,
                     trace_matrices=args.matrices, trace_zeros=args.zeros, bench=True) as c:
            prompt, ids = workload(c, str(args.inputs))
            # Fault in the weights reached by this prompt before profiling.
            measure(c, prompt, warmup, expected=len(ids))
            c.reset_profile()
            measured = measure(c, prompt, args.outputs, expected=len(ids))
        result = summarize(c.evidence)
        if result["decode"]["graphs"] != args.outputs-1:
            raise RuntimeError("Unexpected number of single-token graphs. Check the prompt length and graph log.")
        if args.matrices and "matrices" not in result["decode"]:
            raise RuntimeError("Missing matrix trace in profile build")
        if args.zeros:
            graphs, counters = zero_summary(c.evidence)
            if graphs != args.outputs-1:
                raise ValueError("Missing decode graph in activation trace")
            result["decode"]["stripes"] = counters
            for key, counts in counters.items():
                print(f"{name} {key} " + " ".join(f"{k} {counts[k]/counts['products']:.3%}"
                                                    for k in ZERO_FIELDS[1:]), flush=True)
        with path.open("x", encoding="utf-8") as f:
            json.dump(dict(model=model.name, engine=args.engine, threads=threads, mask=mask, batch=c.batch,
                           checkpoints_disabled=c.checkpoints_disabled, weights=c.weights,
                           input_tokens=args.inputs, output_tokens=args.outputs, warmup_tokens=warmup,
                           input_sha256=digest(ids), output_sha256=digest(measured["tokens"]),
                           phases=result), f, indent=2)
            f.write("\n")
        for phase, counters in result.items():
            total = counters["total_us"]
            print(f"{name} {phase}, {counters['graphs']} graphs, {total/1000:.1f} ms", flush=True)
            if "logical_matmul_weight_bytes_per_token" in counters:
                size = counters["logical_matmul_weight_bytes_per_token"]
                print(f"  {size/1e9:.2f} GB of logical matrix weights per token", flush=True)
            for op, cost in counters["by_operator_us"].items():
                if cost >= total*.01:
                    print(f"  {op:30} {100*cost/total:5.1f}%", flush=True)


if __name__ == "__main__":
    main()
