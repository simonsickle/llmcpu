"""Validate cache latency, bandwidth and expert blocking runs, then generate Markdown."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import re
from statistics import median

from bench_desktop import summary
from local import MODELS


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def latency(path):
    data = load(path)
    if int(data["mask"], 16).bit_count() != data["threads"] or data["line_bytes"] != 64:
        raise ValueError(f"Invalid probe setup in {path}")
    sizes = {}
    for sample in data["sizes"]:
        kib = sample["kib_per_worker"]
        if (sample["loads"] % (kib * 16) or sample["loads"] <= 0 or len(sample["ns"]) != 5
                or median(sample["ns"]) != sample["median_ns"] or min(sample["ns"]) <= 0 or kib in sizes):
            raise ValueError(f"Bad latency data in {path}")
        sizes[kib] = sample["median_ns"]
    return sizes


def timed_rounds(sample):
    """Check two passes over all permutations. Elapsed times are in kernel order."""
    if len(sample["rounds"]) != 12 or not re.fullmatch("[0-9a-f]{16}", sample["output"]):
        raise ValueError("Invalid round count or output fingerprint")
    times = []
    for i, trial in enumerate(sample["rounds"]):
        order = [(i+j)%3 for j in range(3)]
        if i%6 >= 3:
            order.reverse()
        ns = trial["ns"]
        if (trial["order"] != order or any(type(k) != int for k in trial["order"]) or
                len(ns) != 3 or any(type(t) != int or t <= 0 for t in ns)):
            raise ValueError("Incomplete or unbalanced kernel measurements")
        times.append(ns)
    speed = [median(t[0] / t[j] for t in times) for j in (1,2)]
    wins = [sum(t[0] > t[j] for t in times) for j in (1,2)]
    return [median(t) for t in zip(*times)], speed, wins


def record_sample(sample):
    width, tiles, size, sweeps = (sample[k] for k in ("width","tiles","bytes","sweeps"))
    if (any(type(v) != int or v <= 0 for v in (width, tiles, size, sweeps)) or
            width % 256 or size != width//256 * tiles * 1152 or
            sweeps != ((16<<20)+size-1)//size):
        raise ValueError("Invalid Q4_K working set or repetitions")
    ns, speed, wins = timed_rounds(sample)
    return [size*sweeps / t for t in ns], speed, wins


def record_kernels(folder):
    lines = ["## Paired Q4_K dot products", "",
             "The original assembly, 24-bit records and paired nibbles read the same number of weight "
             "bytes. All three use the same synthetic weights and activation. Every warm-up and timed "
             "batch must reproduce the reference FP32 outputs and guards. Packing time is excluded.", "",
             "Each sweep visits every eight-row tile in its layout. The first working set uses four tiles. "
             "The others round 576 KiB, 8 MiB and 72 MiB down to whole tiles. Each sample warms its layout "
             "and times at least 16 MiB of work. Each of the six execution orders appears twice.", "",
             "Rates use the median time per layout and count only weight bytes. A speedup above one favors "
             "the alternate assembly. It is the median of twelve ratios against the original in the same "
             "round. Wins count strictly faster samples. The large set exceeds the 36 MiB shared cache. "
             "These are single-worker measurements, with no other inference running.", ""]
    reference = None
    for label, mask in (("P","0x4"),("E","0x10000")):
        data = load(folder / f"records-{mask}.json")
        if data["mask"] != mask or data["kernels"] != ["original","records","split"]:
            raise ValueError("Incorrect record benchmark worker or layouts")
        lines += [f"### One {label}-core on mask `{mask}`", "",
                  "| Width | Weight KiB | Original GB/s | Records GB/s | Paired GB/s | Records speedup | Wins | Paired speedup | Wins |",
                  "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        observed = {}
        for sample in data["cases"]:
            rates, speed, wins = record_sample(sample)
            key = (sample["width"],sample["tiles"])
            if key in observed:
                raise ValueError("Duplicate record measurement")
            observed[key] = sample["output"]
            lines.append(f"| {key[0]:,} | {sample['bytes']/1024:,.1f} | {rates[0]:.2f} | {rates[1]:.2f} | "
                         f"{rates[2]:.2f} | {speed[0]:.3f}× | {wins[0]}/12 | {speed[1]:.3f}× | {wins[1]}/12 |")
        expected = {(blocks*256,kib*1024//(blocks*1152) if kib else 4)
                    for blocks in (2,8,9,20,68) for kib in (0,576,8192,73728)}
        if observed.keys() != expected or (reference is not None and observed != reference):
            raise ValueError("Missing record measurement or inconsistent outputs across workers")
        reference = observed
        lines.append("")
    return lines[:-1]


PANEL_WIDTHS = (512, 1152, 2048, 2304, 4096, 8192)
PANEL_TOKENS = (8, 16, 32, 64)


def panel_sample(sample):
    width, rows, tokens, sweeps = (sample[k] for k in ("width", "rows", "tokens", "sweeps"))
    if (any(type(v) != int for v in (width, rows, tokens, sweeps)) or rows != 64 or
            width not in PANEL_WIDTHS or tokens not in PANEL_TOKENS or
            sweeps != max(1, (1 << 20) // ((width // 32) * rows * tokens))):
        raise ValueError("Invalid Q8_0 panel shape or repetitions")
    ns, speed, wins = timed_rounds(sample)
    return [t / (1000 * sweeps) for t in ns], speed, wins


def panel_kernels(folder):
    lines = ["## Packing Q8_0 weights or inputs", "",
             "One pinned worker evaluates 64 weight rows for the indicated number of tokens. Times in "
             "microseconds include preparing the inputs and any weight packing on every sweep. All "
             "three kernels start from the same Q8_0 blocks. Warm-ups and timed batches must match "
             "the reference dot products bit for bit, including the output guards.", "",
             "Ordered and diagonal pack eight weight rows at a time. Diagonal also carries its sums "
             "across 96-block strips at width 8,192. Inputs groups eight activations and reads the "
             "original weights. Each of the six execution orders runs twice. Times are medians per "
             "sweep. Ratios are the median of twelve paired speedups over ordered. Wins count "
             "strictly faster rounds. These warm working sets isolate the cost of each layout.", ""]
    reference = None
    for label, mask in (("P", "0x4"), ("E", "0x10000")):
        data = load(folder / f"panels-{mask}.json")
        if data["mask"] != mask or data["kernels"] != ["ordered", "diagonal", "inputs"]:
            raise ValueError("Incorrect panel benchmark worker or layouts")
        lines += [f"### Q8_0 packing on one {label}-core with mask `{mask}`", "",
                  "| Width | Tokens | Ordered µs | Diagonal µs | Inputs µs | Diagonal speedup | Wins | Inputs speedup | Wins |",
                  "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        observed = {}
        for sample in data["cases"]:
            us, speed, wins = panel_sample(sample)
            key = (sample["width"], sample["tokens"])
            if key in observed:
                raise ValueError("Duplicate panel measurement")
            observed[key] = sample["output"]
            lines.append(f"| {key[0]:,} | {key[1]} | {us[0]:.2f} | {us[1]:.2f} | {us[2]:.2f} | "
                         f"{speed[0]:.3f}× | {wins[0]}/12 | {speed[1]:.3f}× | {wins[1]}/12 |")
        expected = {(w, n) for w in PANEL_WIDTHS for n in PANEL_TOKENS}
        if observed.keys() != expected or (reference is not None and observed != reference):
            raise ValueError("Missing panel measurement or inconsistent outputs across workers")
        reference = observed
        lines.append("")
    return lines[:-1]


def kernel_speed(path):
    data = load(path)
    workers = data["threads"]
    if int(data["mask"], 16).bit_count() != workers or data["width"] != 2048:
        raise ValueError(f"Bad kernel configuration in {path}")
    results = {}
    for sample in data["cases"]:
        size = sample["target_kib"]
        kernel = sample["kernel"]
        stride = {"Q4_K": 1152, "Q8_0": 2176}[kernel]
        nbytes = sample["bytes_per_worker"]
        key = (size, kernel)
        if (sample["rows"] != size*1024//stride//8*8 or nbytes != sample["rows"]*stride or
                sample["repeats"] < 1 or len(sample["seconds"]) != 5 or min(sample["seconds"]) <= 0 or
                key in results):
            raise ValueError(f"Bad kernel working set in {path}")
        rate = nbytes*workers*sample["repeats"]/median(sample["seconds"])/1e9
        if abs(rate - sample["median_GB_s"]) > 0.002:
            raise ValueError(f"Bad kernel throughput in {path}")
        results[key] = (nbytes/1024, rate)
    return results


def kernels(folder):
    rows = [kernel_speed(folder / f"kernels-{mask}.json") for mask in ("0x4", "0x10000", "0x5555")]
    if not rows[0] or any(row.keys() != rows[0].keys() for row in rows):
        raise ValueError("Incomplete kernel comparisons")
    lines = ["## Assembly throughput at different working-set sizes", "",
             "Each pinned worker reads a private set of synthetic weights with the same 2,048-element "
             "activation vector on every sweep. Sizes round down to complete eight-row tiles. The table "
             "shows actual per-worker weight KiB and aggregate decimal GB/s of weights processed by the "
             "single-token kernels. It excludes activation and output bytes from the numerator. Hot weights "
             "can be processed faster than the DRAM read rate. Every sample includes at least 16 MiB of "
             "weight processing per worker. Rates use the median of five wall times.", "",
             "| Q4_K KiB | One P | One E | Eight P | Q8_0 KiB | One P | One E | Eight P |",
             "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for size in sorted({size for size, _ in rows[0]}):
        values = []
        for kernel in ("Q4_K", "Q8_0"):
            key = (size, kernel)
            values.append(f"{rows[0][key][0]:,.0f}")
            values.extend(f"{row[key][1]:.2f}" for row in rows)
        lines.append("| " + " | ".join(values) + " |")
    return lines


def strips(path):
    names = {filename: name for name, filename in MODELS.items()}
    groups = defaultdict(list)
    seen = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        data = json.loads(line)
        name = names[data["model"]]
        strip = data["expert_strip"]
        if "llmcpu Q4_K_expert_pair AVX-VNNI" not in data["evidence"]:
            raise ValueError("Missing expert kernel evidence")
        if strip != data["batch"].get("expert_strip", strip):
            raise ValueError("Expert strip size differs from configuration")
        for cell in data["cells"]:
            key = (name, cell["input_tokens"], cell["output_tokens"])
            if summary(cell["trials"]) != cell["median"]:
                raise ValueError("Medians do not match raw data")
            for t in cell["trials"]:
                times = t["timings"]
                signature = (cell["input_sha256"], t["output_sha256"])
                if (times.get("cache_n") or times["prompt_n"] != key[1] or times["predicted_n"] != key[2]
                        or signature != seen.setdefault(key, signature)):
                    raise ValueError(f"Nonidentical inputs or outputs for {key}")
                groups[key, strip].append(t)
    rows = []
    for (key, strip), trials in groups.items():
        name, n, steps = key
        ref = median(t["wall_s"] for t in groups[key, 0])
        ends = [t["wall_s"] for t in trials]
        end = median(ends)
        first = median(t["ttft_s"] for t in trials)
        rows.append(f"| {name} | {n} → {steps} | {strip or 'whole task'} | {len(trials)} | "
                    f"{first:.3f} | {end:.3f} | {min(ends):.3f}–{max(ends):.3f} | {(1-end/ref)*100:+.1f}% |")
    return rows


def pools(path):
    names = {filename: name for name, filename in MODELS.items()}
    samples = defaultdict(lambda: defaultdict(list))
    expected = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        record = json.loads(line)
        pool = record["pool"]
        batch = record["batch"]
        if (pool not in ("batch", "decode") or record["threads"] != 8 or batch["threads"] != 24 or
                batch["min_tokens"] != (2 if pool == "batch" else 65536) or
                "llmcpu Q4_K_expert_pair AVX-VNNI" not in record["evidence"]):
            raise ValueError("Unexpected worker pool")
        for cell in record["cells"]:
            key = names[record["model"]], cell["input_tokens"], cell["output_tokens"]
            if summary(cell["trials"]) != cell["median"]:
                raise ValueError("Incorrect worker sample median")
            for t in cell["trials"]:
                sig = (cell["input_sha256"], t["output_sha256"])
                if (expected.setdefault(key, sig) != sig or t["timings"].get("cache_n", 0) or
                        t["timings"]["prompt_n"] != key[1] or t["timings"]["predicted_n"] != key[2]):
                    raise ValueError("Inconsistent worker pool comparison")
                samples[key][pool].append(t)
    lines = ["## When to use the efficiency cores", "",
             "The first and last servers keep the prompt on eight P cores. The middle two use all 24 "
             "physical cores. Both generate one token at a time on the P cores. Each server warms on the "
             "longest prompt, and the second pair visits the lengths in reverse order. The table includes "
             "only comparisons with matching input and output tokens. Positive savings favor 24 workers.", "",
             "| Model | In → out | Runs per pool | First 8 s | First 24 s | End 8 s | End 24 s | Time saved |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for (name, size, steps), runs in sorted(samples.items()):
        count = len(runs["decode"])
        if not count or count != len(runs["batch"]):
            raise ValueError("Unbalanced worker comparison")
        values = [median(t[key] for t in runs[pool]) for key in ("ttft_s", "wall_s")
                  for pool in ("decode", "batch")]
        cells = " | ".join(f"{value:.3f}" for value in values)
        lines.append(f"| {name} | {size} → {steps} | {count} | {cells} | {1-values[3]/values[2]:+.1%} |")
    return lines


def transport(data):
    trials = data["rounds"]
    slab = data["slab_bytes"]
    if (data["mask"] != "0x5555" or slab != 576*1024 or trials != 64 or data["experts"] != 256 or
            data["active"] != 8 or data["projections"] != 3):
        raise ValueError("Inconsistent routed matrix dimensions")
    bank = slab * data["experts"] * data["projections"]
    step = slab * data["active"] * data["projections"]
    lines = ["## Keeping experts in RAM or sending weights over PCIe", "",
             f"These tests use the {data['gpu']} and eight CPU performance cores. "
             "The contiguous copy transfers a 432 MiB pinned host buffer in one direction. "
             "The two routed tests use the same synthetic bank, 64 seeded selections of eight experts "
             "out of 256 and three 576 KiB Q4_K matrices per expert. One selection covers 13.5 MiB. "
             "Each measurement is the median of seven runs after warm-up.", "",
             "| Work | Data per run MiB | Time per run ms | Time per selection µs | GB/s |",
             "|---|---:|---:|---:|---:|"]
    for key, title in [("upload", "RAM to VRAM"), ("download", "VRAM to RAM"),
                       ("routed_upload", "Upload selected weights"), ("routed_cpu", "CPU matrix products")]:
        v = data[key]
        routed = key.startswith("routed")
        if (v["bytes"] != (step*trials if routed else bank) or len(v["seconds"]) != 7 or
                any(not math.isfinite(t) or t <= 0 for t in v["seconds"])):
            raise ValueError("Invalid transfer timing or byte count")
        t = median(v["seconds"])
        rate = v["bytes"]/t/1e9
        if not math.isclose(rate, v["median_GB_s"], abs_tol=0.0002):
            raise ValueError("Incorrect transfer median")
        us = f"{1e6*t/trials:.1f}" if routed else "—"
        lines.append(f"| {title} | {v['bytes']/2**20:.0f} | {1000*t:.3f} | {us} | {rate:.2f} |")
    ratio = median(data["routed_upload"]["seconds"])/median(data["routed_cpu"]["seconds"])
    lines += ["", f"The upload took {ratio:.2f}× the CPU matrix time. "
              "Upload includes 24 asynchronous copies and one synchronization per selection. "
              "The CPU multiplies all 24 matrices by synthetic quantized vectors, synchronizing after each projection. "
              "Neither path times routing, activation functions or the rest of the model. "
              "The upload omits GPU arithmetic. Resident GPU weights require no such upload. "
              "The [full request comparison](experts.md) measures a separate VRAM-constrained scenario.", ""]
    return lines


def operator_times(folder):
    """Cross-check the printed comparisons before summarizing the native tests."""
    lines = ["## Individual CPU operations", "",
             "These [native checks](cache/operators/) run in processes restricted to one thread per "
             "performance core (`0x5555`) or eight efficiency cores (`0xff0000`). The timed loops "
             "below are serial. The multi-worker runs check correctness separately. "
             "The measured speedups apply to one operation. See [end-to-end latency](latency.md) for complete requests.", "",
             "| Affinity | Operation | Before µs | After µs | Speedup |",
             "|---|---|---:|---:|---:|"]
    summaries = []
    for mask in ("0x5555","0xff0000"):
        def raw(mode, expected):
            value = (folder/f"{mask}-{mode}.txt").read_text(encoding="utf-8-sig")
            if not all(needle in value for needle in expected):
                raise ValueError(f"Incomplete {mode} check on {mask}")
            return value

        def timings(before, after, ratio, step):
            a,b,r = map(float,(before,after,ratio))
            # Timings and ratios are rounded separately in the native test.
            if (min(a,b,r)<=0 or abs(a-b*r) > (1+r)*step/2 + .005*b):
                raise ValueError(f"Inconsistent operator times on {mask}")
            return r

        top = raw("top-k",["checked 1880 rows, 998 certified","match ggml ordering with 1, 3 and 8 workers"])
        picks = re.findall(r"Pick (\d+) of (\d+), ([\d.]+) -> ([\d.]+) us \(([\d.]+)x\)",top)
        if [(int(k),int(n)) for k,n,*_ in picks] != [(8,128),(8,256),(10,248320)]:
            raise ValueError(f"Unexpected top-k sizes on {mask}")
        for k,n,a,b,r in picks:
            timings(a,b,r,.001)
            lines.append(f"| {mask} | Top {k} of {int(n):,} | {a} | {b} | {r}× |")

        filters = raw("lists",["matched 1620 masks and worker partitions"])
        [(a,b,r)] = re.findall(r"filter 248320 rows, ([\d.]+) -> ([\d.]+) us, ([\d.]+)x",filters)
        timings(a,b,r,.001)
        lines.append(f"| {mask} | Filter 248,320 rows | {a} | {b} | {r}× |")
        attention = raw("kv",["32 multi-query graph tests passed","832 partial and output tests passed"])
        samples = re.findall(r"Grouped KV (\d+) x (\d+) heads / (\d+) shared, case (\d+): "
                             r"([\d.]+) -> ([\d.]+) us, ([\d.]+)x",attention)
        expected = {(w,2*h,h,c) for w in (128,256) for h in (2,3,6,8) for c in (1,3,6)}
        if len(samples)!=len(expected) or {tuple(map(int,row[:4])) for row in samples}!=expected:
            raise ValueError(f"Missing or duplicated attention timings on {mask}")
        ratios = [timings(a,b,r,.1) for *_,a,b,r in samples]
        gate = raw("gate",["matched all 255861824 scalar values","controller AVX2 mode 3"])
        sigmoid = raw("sigmoid",["matched 285222464 scalar results","120 input and worker combinations"])
        raw("delta",["match ggml across 72 committed and speculative replay cases each"])
        [gate_ms] = re.findall(r"gate index ready 15364 exceptions ([\d.]+) ms",gate)
        [sig_ms] = re.findall(r"sigmoid check ready ([\d.]+) ms",sigmoid)
        summaries.append(f"| {mask} | {median(ratios):.2f}× | {min(ratios):.2f}–{max(ratios):.2f}× | "
                         f"{float(gate_ms):.1f} | {float(sig_ms):.1f} |")
    return lines+["",
        "The top-eight test starts from a full sort, top ten from a partial sort. Both use distinct scores. "
        "In a separate test the fast path certified 998 of 1,880 deliberately varied rows and deferred ambiguous "
        "cases to the ordinary selector. The vocabulary filter measures testing bounds, collecting candidates "
        "and distributing work. It excludes all matrix products and matched 1,620 masks and worker partitions.", "",
        "| Affinity | Shared KV median | Range | Tanh setup ms | Sigmoid setup ms |",
        "|---|---:|---:|---:|---:|",*summaries,"",
        "Shared KV measures 24 combinations of widths 128 and 256, two to eight queries per key head, and "
        "three attention patterns over 544 positions. Each measurement uses the median of nine runs with "
        "eleven calls per run. Both implementations matched in 832 partial or output tests and 32 full graphs. "
        "Tanh and sigmoid setup are one-time checks against the local scalar library. The gate test covered "
        "255,861,824 values and found 15,364 positive input patterns needing special handling. "
        "The sigmoid test covered 285,222,464 values. [Matrix details](matrix-methods.md) explain the fallbacks."]


def render(folder):
    topo = load(folder / "cache-topology.json")
    lines = ["# Cache and memory measurements", "",
             "The [raw samples](cache/) include the latency, bandwidth and blocking measurements. "
             "The Windows cache topology reports the following data and unified caches. "
             "Two logical processors on a performance core share its L1 and L2. Four efficiency cores "
             "share each 4 MiB L2. Hardware cache miss counters were unavailable in this session.", "",
             "| Level | Instances | Each KiB | Line bytes | Ways | Logical processors per cache |",
             "|---|---:|---:|---:|---:|---:|"]
    for record in topo["caches"]:
        masks = record["sharing_masks"]
        sharing = sorted({int(m, 16).bit_count() for m in masks})
        lines.append(f"| L{record['level']} | {len(masks)} | {record['capacity_bytes']//1024:,} | "
                     f"{record['line_bytes']} | {record['ways']} | {', '.join(map(str, sharing))} |")
    lines += ["", "## Time to a dependent load", "",
              "Each worker traverses a random cycle of private 64-byte lines. The address of the next load "
              "comes from the previous load. The table reports median nanoseconds across five samples, using "
              "the slowest worker per sample. The times include address translation, system activity and "
              "competition for shared caches. These measurements do not give a hardware miss rate.", "",
              "| KiB per worker | One P core | One E core | Four E cores sharing L2 | Eight P cores |",
              "|---:|---:|---:|---:|---:|"]
    results = [latency(folder / f"cache-{m}.json") for m in ("0x4", "0x10000", "0xf0000", "0x5555")]
    for size in results[0]:
        values = [f"{data[size]:.2f}" if size in data else "—" for data in results]
        lines.append(f"| {size:,} | " + " | ".join(values) + " |")
    lines += ["", "## Streaming bandwidth", "",
              "An AVX2 read visits every cache line in a 2 GiB buffer rounded down to complete 576 KiB "
              "expert-sized slabs. Nine timed passes follow an untimed warm-up. The shuffled test randomizes "
              "slab order while reading each slab sequentially. Values are decimal GB/s.", "",
              "| Logical mask | Workers | Sequential | Shuffled slabs |", "|---|---:|---:|---:|"]
    for mask in ("0x1", "0x5555", "0xffff5555", "0xffffffff"):
        data = load(folder / f"bandwidth-{mask}.json")
        values = []
        for case in ("linear", "shuffled"):
            sample = data[case]
            speed = data["bytes"]/median(sample["seconds"])/1e9
            if (int(mask, 16).bit_count() != data["threads"] or len(sample["seconds"]) != 9 or
                    abs(speed - sample["median_GB_s"]) > 0.001):
                raise ValueError(f"Invalid bandwidth record for {mask}")
            values.append(f"{speed:.2f}")
        lines.append(f"| {mask} | {data['threads']} | " + " | ".join(values) + " |")
    if (folder / "features.json").is_file():
        flags = load(folder / "features.json")
        if (not all(v in (0, 1) for v in flags.values()) or not flags["AVX2"] or
                not (flags["AVX_VNNI"] or flags.get("VNNI_VL"))):
            raise ValueError("Required x86 features were absent")
        lines += ["", "CPUID reports " + ", ".join(k.replace("_", "-") for k,v in flags.items() if v) +
                  ". This host lacks " +
                  ", ".join(k.replace("_", "-") for k,v in flags.items() if not v) + "."]
    if (folder / "transport.json").is_file():
        lines += ["", *transport(load(folder / "transport.json"))]
    if (folder / "operators").is_dir():
        lines += ["", *operator_times(folder / "operators")]
    if any(folder.glob("kernels-*.json")):
        lines += ["", *kernels(folder)]
    if any(folder.glob("records-*.json")):
        lines += ["", *record_kernels(folder)]
    if any(folder.glob("panels-*.json")):
        lines += ["", *panel_kernels(folder)]
    lines += ["", "## Reusing expert weights", "",
              "A worker handles a task of up to 64 neurons. An inner strip limits the weights revisited "
              "for successive tokens routed to that expert. The first and last runs use the whole task. "
              "Each server warms once on the full prompt. The script checks all input and output token hashes "
              "for equality. The final column gives the percentage of whole-task elapsed time saved. "
              "Small differences can reflect timing noise.", "",
              "| Model | In → out | Rows per strip | Trials | TTFT s | End s | Min–max s | Time saved |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    lines += strips(folder / "strips.jsonl")
    if (folder / "pools.jsonl").is_file():
        lines += ["", *pools(folder / "pools.jsonl")]
    return "\n".join(lines) + "\n"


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
