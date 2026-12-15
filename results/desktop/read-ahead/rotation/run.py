"""Replay the six orders against one local Linux build. Close other GGUF readers first."""
import argparse
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

from validate import ARMS, MODEL, ORDERS, PHASES, check, check_row, need


def schedule(prompt):
    shift = tuple(ORDERS).index(prompt)
    return [[ARMS[(int(k)+shift) % 3] for k in row]
            for row in ("012", "120", "201", "021", "210", "102")]


def replay(bench, args, cpus, affinity):
    server = args.binary.resolve(strict=True)
    need(server.is_file() and server.name == "llama-server", "Choose a Linux llama-server")
    need(tuple(bench.modes("issue", route_metadata=True)) == ARMS and
         set(bench.PROMPTS) == set(ORDERS) and bench.CTX == 2048, "Different benchmark interface")
    args.model = bench.local.resolve_model(bench.MODEL)
    need(bench.fetch_desktop.PACKAGES[bench.MODEL][2][args.model.name] == MODEL, "Different model pin")
    size = bench.fetch_desktop.SINGLE_FILE_BYTES[bench.MODEL]
    need(size == 12_109_566_624, "Different GGUF size")
    args.threads, args.steps = 3, 8
    args.route_metadata, args.next_plane = True, "issue"
    args.mask = hex(sum(1 << x for x in cpus))
    original = bench.weight_cache.identity(server)
    rounds = []
    report = dict(threads=3, mask=args.mask, ctx=2048, steps=8, drop_gguf=True, model_sha256=MODEL,
                  cpus=cpus, stage="issue", route_metadata=True, prompt=args.prompt, design="look37-all-six",
                  order=schedule(args.prompt), rounds=rounds)

    # Keep the uncached local CPU launcher. Explicit server mode would change its checkpoint behavior.
    def runtime(backend, override, env):
        need(backend == "cpu" and not override, "Unexpected server override")
        return server

    args.out.parent.mkdir(parents=True, exist_ok=True)
    need(not args.out.exists(), "Use a fresh report name")
    journal = args.out.with_suffix(args.out.suffix + ".rows")
    with journal.open("x", encoding="utf-8") as stream, patch.object(bench.local, "runtime", runtime):
        def log(event):
            print(json.dumps(event, separators=(",", ":"), allow_nan=False), file=stream, flush=True)

        log(report)
        with bench.owned_gguf(args.model, MODEL, size, True) as prepare:
            for i, order in enumerate(report["order"], 1):
                group = {}
                for arm in order:
                    try:
                        row = group[arm] = bench.launch(args, arm, prepare)
                        check_row(row, arm, args.prompt)
                        need(bench.weight_cache.identity(server) == original and affinity() == cpus,
                             "Server or CPU placement changed")
                    except BaseException as e:
                        log(dict(round=i, mode=arm, failure=type(e).__name__))
                        raise
                    log(dict(round=i, mode=arm, row=row))
                    print(args.prompt, i, arm, "launch seconds", row["launch"]["wall_s"], flush=True)
                rounds.append(group)
        report["server_sha256"] = bench.weight_cache.sha256(server)
        need(bench.weight_cache.identity(server) == original, "Server changed during hashing")
        for base, arms in (("layer", ("meta", "issue")), ("meta", ("issue",))):
            report["median_paired_speedup_over_"+base] = bench.speedups(
                rounds, {m:(base, m) for m in arms}, PHASES)
        check(report, args.prompt, server=report["server_sha256"], cpus=cpus)
        log(dict(server_sha256=report["server_sha256"], complete=True))
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, allow_nan=False, indent=2)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--prompt", choices=tuple(ORDERS), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--drop-gguf", action="store_true", required=True,
                        help="Request eviction of only the verified, owned GGUF before each launch.")
    args = parser.parse_args()
    if sys.platform != "linux" or os.sysconf("SC_PAGE_SIZE") != 4096:
        parser.error("Requires Linux with 4096-byte pages")
    affinity = lambda: sorted(os.sched_getaffinity(0))
    cpus = affinity()
    if len(cpus) != 3 or max(cpus) >= 1024:
        parser.error("Pin exactly three CPUs using taskset")
    scripts = Path.cwd() / "scripts"
    if not (scripts/"bench_gguf_reads.py").is_file():
        parser.error("Start in the source checkout containing scripts/bench_gguf_reads.py")
    sys.path.insert(0, str(scripts))
    import bench_gguf_reads as bench
    need(Path(bench.__file__).resolve().parent == scripts, "Unexpected launch module")
    replay(bench, args, cpus, affinity)


if __name__ == "__main__":
    main()
