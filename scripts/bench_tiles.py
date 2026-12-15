"""Measure complete dense and expert ggml products on the i9-13900K with deterministic inputs."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import time

from local import ROOT, runtime

SHAPES = {17408: 5120, 5120: 10240}
Q8_SHAPES = {256:8192, 512:2048, 2048:12288, 4096:2048, 8192:260}


EXPERTS = {"moe4": {2048:512,512:2048,2304:2304}, "moe5": {1152:2304}, "moe8": {1152:2304}}


def shapes_for(kind):
    return EXPERTS.get(kind, Q8_SHAPES if kind == "q8" else SHAPES)


SCHEDULES = {
    **{kind: ["1", "2", "4", "8"] for kind in EXPERTS},
    "q8": ["32x32x2", "64x32x2", "64x48x2", "64x64x2", "128x32x2", "128x64x2"],
    "q6": ["96x256x2", "24x128x0", "48x128x2", "96x128x2", "96x256x0", "192x256x2"],
    "q4": ["64x64x2", "32x64x2", "64x32x2", "64x128x2", "64x256x2", "128x64x2"],
}
REFERENCE = "base"


def parse(kind, schedule):
    if kind in EXPERTS:
        if schedule not in SCHEDULES[kind]:
            raise ValueError("Use 1, 2, 4 or 8 cores per expert")
        return int(schedule)
    unit = 24 if kind == "q6" else 8
    if not re.fullmatch(r"\d+x\d+x\d+", schedule):
        raise ValueError("Use rows x tokens x tail, for example 96x256x2")
    r, t, h = map(int, schedule.split("x"))
    max_tokens = {"q6":256, "q4":2048, "q8":64}.get(kind,0)
    if (r % unit or not unit <= r <= (192 if kind == "q6" else 1024)
            or t % 4 or not (8 if kind == "q8" else 4) <= t <= max_tokens or not 0 <= h <= 16):
        raise ValueError(f"Invalid {kind} tile {schedule}")
    return r, t, h


def probe(binary, kind, k, n, plan, repeats, mask):
    env = {k: v for k, v in os.environ.items() if not k.startswith("LLMCPU_")}
    env.update(LLMCPU_STOCK="0", LLMCPU_SYNC="3", LLMCPU_TRACE="1")
    if kind == "q6":
        # The AVX-512 build enables its tiled kernel by default. Keep the
        # reference arm on ggml's original schedule on every processor.
        env["LLMCPU_FOLD6"] = "0"
    if kind == "q8":
        env.update(LLMCPU_ORDERED="15",LLMCPU_DIAGONAL="3",LLMCPU_BATCH_MIN="192",LLMCPU_MATRIX_ROWS="64")
    if plan != REFERENCE:
        if kind in EXPERTS:
            key = "LLMCPU_DIRECT_Q4" if kind == "moe4" else "LLMCPU_DIRECT_RAW"
            env[key] = str(parse(kind,plan))
        else:
            r, t, h = parse(kind, plan)
        if kind == "q6":
            env.update(LLMCPU_FOLD6="1", LLMCPU_FOLD6_ROWS=str(r), LLMCPU_FOLD6_TOKENS=str(t),
                       LLMCPU_FOLD6_TAIL=str(h))
        elif kind == "q8":
            env.update(LLMCPU_Q8_TILES="1", LLMCPU_Q8_TILE_ROWS=str(r), LLMCPU_Q8_TILE_TOKENS=str(t),
                       LLMCPU_Q8_TILE_TAIL=str(h))
        elif kind == "q4":
            env.update(LLMCPU_Q4_TILES="3", LLMCPU_Q4_TILE_ROWS=str(r), LLMCPU_Q4_TILE_TOKENS=str(t),
                       LLMCPU_Q4_TILE_TAIL=str(h))
    op = "--expert-probe" if kind in EXPERTS else "--matrix-probe"
    kernel = "q"+kind[-1] if kind in EXPERTS else kind
    cmd = [binary, op, kernel, str(k), str(n), str(repeats), hex(mask)]
    run = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=180,
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if run.returncode:
        raise RuntimeError(f"Matrix probe failed ({run.returncode})\n{run.stderr[-1500:]}")
    record = json.loads(run.stdout)
    record.update(plan=plan, mask=hex(mask), evidence=[s for s in run.stderr.splitlines() if s.startswith("llmcpu ")])
    if (record["type"], record["k"], record["n"], len(record["ms"])) != (kernel,k,n,repeats):
        raise ValueError("Unexpected measured shape or trial count")
    record["type"] = kind
    validate(record)
    return record


def validate(row):
    k, kind, plan = row["k"], row["type"], row["plan"]
    mask = int(row["mask"], 0)
    if (k not in shapes_for(kind) or kind not in SCHEDULES or row["m"] != shapes_for(kind)[k] or
            not 0 < row["n"] <= 1024 or not 0 < mask < 2**64 or row["workers"] != mask.bit_count()
            or not re.fullmatch("[0-9a-f]{16}", row["hash"]) or not row["ms"]
            or not all(math.isfinite(t) and t > 0 for t in row["ms"])):
        raise ValueError("Missing or inconsistent matrix result")
    if kind in EXPERTS:
        op = "Q4_K" if kind == "moe4" else "raw"
        matches = [line for line in row["evidence"] if re.match(r"llmcpu direct .* expert group",line)]
        wanted = [] if plan == REFERENCE else [f"llmcpu direct {op} expert group {parse(kind,plan)}"]
        if matches != wanted or row["n"] not in (1,8) or row["workers"] != 8:
            raise ValueError("Unexpected single-token expert dispatch")
        return
    pattern = (r"llmcpu folded Q6_K tiled prompt AVX-VNNI (\d+)x(\d+) (?:fma|separate) tail (\d+)"
               if kind == "q6" else r"llmcpu 2D Q4_K AVX-VNNI (\d+)x(\d+) tail (\d+)")
    if kind == "q8":
        pattern = r"llmcpu 2D Q8_0 AVX-VNNI (\d+)x(\d+) tail (\d+)"
        if row["n"] < 8 or "llmcpu ordered prompt panel" not in row["evidence"]:
            raise ValueError("Missing ordered Q8_0 panel")
        if (k >= 1024) != ("llmcpu diagonal prompt AVX-VNNI" in row["evidence"]):
            raise ValueError("Unexpected Q8_0 diagonal dispatch")
    matches = [tuple(map(int, m.groups())) for line in row["evidence"] if (m := re.fullmatch(pattern,line))]
    if matches != ([] if plan == REFERENCE else [parse(kind, plan)]):
        raise ValueError(f"Unexpected dispatch for {kind} {plan}")


def compare(rows):
    """Compare medians to the same operator with its original schedule."""
    by = {}
    for row in rows:
        validate(row)
        key = (row["type"], row["k"], row["n"], row["mask"])
        item = by.setdefault(key, dict(checksum=row["hash"], times={}))
        if item["checksum"] != row["hash"]:
            raise ValueError(f"Output mismatch for {key} at {row['plan']}")
        item["times"].setdefault(row["plan"], []).extend(row["ms"])
    if not by:
        raise ValueError("Missing matrix measurements")
    report = []
    for key, item in by.items():
        times = item["times"]
        if REFERENCE not in times or len(times)<2:
            raise ValueError(f"Incomplete tile comparison {key}")
        control = statistics.median(times[REFERENCE])
        for plan, samples in times.items():
            if plan == REFERENCE:
                continue
            median = statistics.median(samples)
            report.append((*key,plan,control,median,control/median))
    return report


def sequence(plans, index):
    """Alternate directions so the original kernel also runs last."""
    order = [REFERENCE, *plans]
    return list(reversed(order)) if index % 2 else order


def render(files):
    lines = ["# Dense matrix scheduling on the i9-13900K", "",
             "These are individual ggml matrix products with reproducible synthetic weights and inputs. "
             "Each process warms up once, measures the whole graph including activation conversion and "
             "worker synchronization, and checks the final output against its warm-up byte for byte. "
             "All schedules must have the same 64-bit checksum of every FP32 output as the reference. "
             "Separate [latency tests](latency.md) measure the complete model.", "",
             "A plan gives the maximum output rows and input tokens per tile, followed by the target count "
             "of short jobs per worker at the end of the queue. Q4_K changes the job allocation. "
             "Q6_K also folds scales into signed words before the inner loop. "
             "The reference uses the original schedule for that operator. Speedup divides its median "
             "time by the plan's median. A value above one favors the plan.", ""]
    if not files:
        raise ValueError("Missing matrix measurements")
    for path in files:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        report = compare(rows)
        profiles = {(r["type"], r["mask"], len(r["ms"])) for r in rows}
        rounds = {r["round"] for r in rows}
        plans = {r["plan"] for r in rows}
        shapes = {(r["k"],r["n"]) for r in rows}
        experiments = {(r["round"],r["plan"],r["k"],r["n"]) for r in rows}
        if (len(profiles) != 1 or rounds != set(range(1,len(rounds)+1)) or len(experiments) != len(rows)
                or len(experiments) != len(rounds)*len(plans)*len(shapes)):
            raise ValueError("Missing, duplicate or mismatched matrix trials")
        kind, mask, repeats = profiles.pop()
        title = "Q8_0" if kind == "q8" else kind.upper()+"_K"
        if kind in EXPERTS:
            title = {"moe4":"Q4_K", "moe5":"Q5_0", "moe8":"Q8_0"}[kind] + " single-token experts"
            if not any("single-token experts" in line for line in lines):
                if not any("Raw trials" in line for line in lines):
                    lines = ["# Single-token expert scheduling on the i9-13900K", ""]
                lines += ["Each graph selects eight experts in a rotating order. One input means all experts "
                          "receive the same vector. Eight means each gets a different one. Each CPU worker "
                          "quantizes its own copy of the inputs it needs and handles consecutive output rows. "
                          "The control uses the original shared quantization buffer and routing table.", "",
                          "Before timing, the probe compares all output floats against the original single-vector "
                          "kernels, including disabled routes. The checksum covers the full cycle of expert IDs. "
                          "The graph timings include synchronization. Each speedup divides the median reference "
                          "time by the median time with direct dispatch.", ""]
        if kind == "q8":
            lines += ["Both Q8_0 arms process groups of eight output neurons and preserve the original FP32 "
                      "sums. Widths of at least 1,024 use the same diagonal packing in both. "
                      "The original schedule uses static row strips below 192 tokens and a queue above that threshold.", ""]
        lines += [f"## {title} on {int(mask,0).bit_count()} workers", "",
                  f"[Raw trials](cache/{path.name}) use affinity `{mask}` and {len(rounds)*repeats} "
                  f"measurements per configuration over {len(rounds)} rounds.", "",
                  ("| Width | Rows | Inputs | Cores per expert | Reference ms | Plan ms | Speedup |"
                   if kind in EXPERTS else "| Width | Rows | Tokens | Plan | Reference ms | Plan ms | Speedup |"),
                  "|---:|---:|---:|---|---:|---:|---:|"]
        for _,k,n,_,plan,base,test,speed in sorted(report):
            lines.append(f"| {k:,} | {shapes_for(kind)[k]:,} | {n} | {plan} | {base:.3f} | {test:.3f} | {speed:.3f}× |")
        lines.append("")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", nargs="?", choices=tuple(SCHEDULES))
    p.add_argument("--report", nargs="+", type=Path, help="Render completed JSONL measurements as Markdown")
    p.add_argument("--plans", nargs="+", help="Row, token and tail settings, for example 96x256x2")
    p.add_argument("--tokens", "--vectors", type=int, nargs="+",
                   help="Prompt lengths, or one shared input / eight distinct inputs for an expert operator")
    p.add_argument("--mask", type=lambda s: int(s,0))
    p.add_argument("--repeats", type=int, default=7)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.report:
        report = render(args.report)
        if args.out:
            if args.out.resolve() in {f.resolve() for f in args.report}:
                p.error("Use a separate file for the report.")
            args.out.write_text(report, encoding="utf-8")
        else:
            print(report)
        return
    if args.kind is None:
        p.error("Select q4, q6, q8, moe4, moe5 or moe8 for a new measurement.")
    expert = args.kind in EXPERTS
    if args.mask is None:
        args.mask = 0x5555 if expert else 0xffff5555
    if args.tokens is None:
        args.tokens = [1,8] if expert else [32,128,512]
    if expert and (args.mask.bit_count() != 8 or not set(args.tokens) <= {1,8}):
        p.error("Expert probes require eight workers and one or eight input vectors.")
    if not args.out:
        args.out = ROOT/"local-runs"/time.strftime("tiles-%Y%m%d-%H%M%S.jsonl")
    plans = args.plans or SCHEDULES[args.kind]
    if (min(args.tokens) < {"q6":16,"q8":8}.get(args.kind,1) or max(args.tokens)>1024 or
            not 0<args.mask<2**64 or not 1<=args.repeats<=100 or args.rounds<1 or
            len(set(plans))!=len(plans) or len(set(args.tokens))!=len(args.tokens)):
        p.error("Check the token lengths, mask and trial counts. Use a distinct list of plans and lengths.")
    for plan in plans:
        parse(args.kind, plan)
    env = os.environ.copy()
    server = runtime("cpu", None, env)
    binary = server.with_name("check-kquants"+server.suffix)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    rows = []
    with args.out.open("x", encoding="utf-8") as f:
        for i in range(args.rounds):
            for plan in sequence(plans, i):
                medians = []
                for k in shapes_for(args.kind):
                    for n in args.tokens:
                        row = probe(binary,args.kind,k,n,plan,args.repeats,args.mask)
                        row["round"] = i+1
                        rows.append(row)
                        f.write(json.dumps(row)+"\n")
                        f.flush()
                        medians.append(f"{statistics.median(row['ms']):.2f}")
                print(args.kind,i+1,plan,"ms",*medians,flush=True)
                if plan != REFERENCE:
                    compare(rows)
    for kind,k,n,mask,plan,base,test,speed in compare(rows):
        print(f"{kind} {k:5} x {shapes_for(kind)[k]:5}, {n:4} inputs, {plan:>10}  {base:6.2f} -> {test:6.2f} ms  {speed:.3f}x")


if __name__ == "__main__":
    main()
