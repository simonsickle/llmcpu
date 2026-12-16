"""Compare default and grouped AVX-512 Qwen3 attention with one, two or four workers."""
import argparse
from contextlib import ExitStack
import fcntl
import gzip
from importlib.util import spec_from_file_location, module_from_spec
import json
import os
from pathlib import Path
from statistics import median
import struct
import sys
import time

HERE = Path(__file__).resolve().parent
BASE = Path("results/desktop/kv-wide")
ROOT = next(p for p in HERE.parents if (p/BASE/"probe/direct/control.py").is_file())
PROBE = ROOT/BASE/"probe"
sys.path.insert(0, str(PROBE/"direct"))
import control as c
from control import r, eq, need

DERIVE = spec_from_file_location("multiderive", HERE/"derive.py")
derive = module_from_spec(DERIVE)
DERIVE.loader.exec_module(derive)
PINS = {
    "build.sh": "210bf3f80209cc8009444ae08c01e887ba0dd2da6faacaeb0cb26a108ccf3783",
    "derive.py": "5694e27982b2918c956abdb0f033b7de0f14f3d4876b15315aa1ab6548a9bcb8",
    "inputs.sha256": "2399858420e4709d64f92bcb7f7012a4869cb4da1df286c5ac5acba0de169d0a",
}
MODEL = "qwen3-0.6b"
PLACEMENT = {"0": (1, 0x1, 0), "0,2": (2, 0x5, 2), "0,2,3,4": (4, 0x1d, 4)}
HISTORY = BASE/"raw/kvbench65-check-qwen3-0.6b.json.gz"


def source():
    # Older three-worker runs establish only the tokenization and source lineage.
    # An altered reduction partition can change even the default FP32 result.
    drivers = {k: r.digest(HERE/k) for k in PINS}
    eq(drivers, PINS, "Build recipe drift")
    inputs = r.hashes(HERE/"inputs.sha256")
    need(Path(c.derive.__file__).resolve() == PROBE/"direct/derive.py" and
         Path(r.__file__).resolve() == PROBE/"run.py", "Wrong ancestor modules")
    for name, digest in inputs.items():
        if name.startswith("results/"):
            need(r.digest(ROOT/name) == digest, "Archived input changed "+name)
    old = c.derive.make()
    need(r.sha(old) == inputs["build/kvdirect65/direct.cpp"], "Derived parent")
    need(inputs["build/upstream/bin/check-desktop-logits"] == r.UPSTREAM, "Wrong checker pin")
    plan = r.read(gzip.decompress((ROOT/HISTORY).read_bytes()))
    need(plan["settings"] == r.settings(MODEL, 0, True), "Wrong source of prompt IDs")
    ids, _ = r.verify(plan)
    drivers["multi.py"] = r.digest(HERE/"multi.py")
    return ids, dict(drivers=drivers, inputs=inputs, libraries=r.hashes(PROBE/"static.sha256"),
                     source_sha256=r.sha(derive.make(old)))


def build(work, lineage):
    binary = r.hashes(work/"binary.sha256")
    eq(binary, {"multi": r.digest(work/"multi"), "multi.cpp": r.digest(work/"multi.cpp")},
       "Worker source or executable changed")
    need(binary["multi.cpp"] == lineage["source_sha256"], "Wrong worker generator output")
    eq(r.hashes(work/"drivers.sha256"), lineage["drivers"], "Wrong controller for this build")
    return {**lineage, "executable": binary["multi"]}


def order(cpus, n):
    offset = PLACEMENT[cpus][2] + {2048: 0, 3584: 4, 517: 6}[n]
    return [r.FIRST[(j+offset) % 8] for j in range(8)]


def settings(cpus, short, check):
    need(cpus in PLACEMENT and type(short) is bool and type(check) is bool, "Unsupported settings")
    threads, mask, _ = PLACEMENT[cpus]
    cfg = c.settings(MODEL, check, 0)
    lengths = list(r.LENGTHS) if short else [2048, 3584]
    cfg.update(cpus=cpus, threads=threads, mask=hex(mask), include_short=short, lengths=lengths,
               first={} if check else {str(n): order(cpus, n) for n in lengths})
    for env in cfg["env"].values():
        env.update(KVMULTI_CPUS=cpus, KVMULTI_SHORT=str(int(short)))
    return cfg


def schedule(cfg):
    for n in cfg["lengths"]:
        for command in "PWD":
            for mode in (0, 1):
                yield n, command, mode, -1, mode
        if not cfg["check"]:
            for pair, first in enumerate(cfg["first"][str(n)]):
                for place in (0, 1):
                    yield n, "T", first ^ place, pair, place
        for mode in (1, 0):
            yield n, "E", mode, -2, 1-mode


def headers(cfg, ids):
    return {arm: dict(phase=arm, heads=16, kv_heads=8, layers=28, threads=cfg["threads"],
                      mask=int(cfg["mask"], 16), tokens=ids) for arm in c.ARMS}


def anchor(n, rows):
    # Populate references exclusively from A's counted warmup and default score bytes.
    top, scores = rows[2]["top"], rows[4]["scores"]
    need(type(top) is list and len(top) == r.STEPS+1 and
         all(type(t) is int and 0 <= t < r.WIDTH for t in top), "Invalid greedy history")
    need(type(scores) is list and len(scores) == r.STEPS+1 and all(map(r.valid_hash, scores)),
         "Incomplete score hashes")
    return {n: (top, scores)}


def reference(cfg, ids, n, top, stream):
    info = r.reference(n, ids, top, stream)
    info.update(env={**r.REF_ENV, "LLMCPU_REPLAY_MASK": cfg["mask"], "LLMCPU_REPLAY_BATCH_MASK": cfg["mask"]},
                args=[str(cfg["threads"])]*2+["1", str(n), str(r.STEPS), "--replay"])
    return info


def upstream(cfg, exe, model, fd, n, ids, ref):
    top, scores = ref[n]
    raw = os.pread(fd, c.TOTAL, 0)
    need(len(raw) == c.TOTAL, "Short default score buffer")
    rows = [memoryview(raw)[i*r.ROW:(i+1)*r.ROW] for i in range(r.STEPS+1)]
    eq([r.sha(v) for v in rows], scores, "Default byte receipt")
    info = reference(cfg, ids, n, top, "0"*64)
    out, events = r.invoke([exe, model, *info["args"]], info["env"], r.replay_input(ids, n, top))
    eq(events, info["events"], "Wrong independent replay")
    prefix = r.packet(ids[:n] + [0x4c435055, r.WIDTH, r.STEPS])
    need(out.startswith(prefix) and len(out) == len(prefix)+r.STEPS*(8+r.ROW), "Checker stream size or prefix")
    for j in range(r.STEPS):
        pos = len(prefix) + j*(8+r.ROW)
        need(struct.unpack_from("<2i", out, pos) == tuple(top[j:j+2]), f"b13171 winner at {n}+{j}")
        need(memoryview(out)[pos+8:pos+8+r.ROW] == rows[j+1], f"b13171 FP32 mismatch at {n}+{j}")
    info["stream_sha256"] = r.sha(out)
    return info


def summarize(cfg, records):
    result = c.summarize(cfg, records)
    if cfg["check"]:
        result["upstream_fp32"] = r.WIDTH*r.STEPS*len(cfg["lengths"])
        return result
    # The older controller used only one global order. Recompute both order
    # splits from the actual rotated sequence for each worker count and length.
    for key, stats in result.items():
        for metric in ("wall_ns", "cpu_ns"):
            s = stats[metric]
            for first, arm in enumerate(("default", "wide")):
                s[arm+"_first"] = median(value for value, a in zip(s["ratios"], cfg["first"][key], strict=True)
                                         if a == first)
    return result


def verify(doc, proof_raw=None):
    fields = "settings build headers events records upstream proof_sha256 summary".split()
    need(set(doc) == set(fields), "Report fields")
    cfg = doc["settings"]
    eq(cfg, settings(cfg["cpus"], cfg["include_short"], cfg["check"]), "Unexpected worker plan")
    ids, lineage = source()
    exe = doc["build"]["executable"]
    need(r.valid_hash(exe), "Invalid executable hash")
    eq(doc["build"], {**lineage, "executable": exe}, "Source or compiler inputs changed")
    eq(doc["headers"], headers(cfg, ids), "Different tokenization, worker count or placement")
    events = doc["events"]
    checked = None
    if cfg["check"]:
        need(proof_raw is None and doc["proof_sha256"] is None, "Unexpected parent proof")
        need(set(events) == set(c.ARMS), "Process logs missing")
        for arm, lines in events.items():
            need(type(lines) is list and all(type(v) is str and v.startswith("llmcpu ") for v in lines)
                 and lines.count(r.GROUP) == int(arm == "wide") and r.MODELS[MODEL][-1] in lines,
                 "Unverified group or product dispatch")
    else:
        need(proof_raw and r.sha(proof_raw) == doc["proof_sha256"], "Wrong parent proof")
        proof = r.read(proof_raw)
        eq(proof["settings"], settings(cfg["cpus"], cfg["include_short"], True), "Different proof settings")
        eq(proof["build"], doc["build"], "Different proof executable")
        checked = verify(proof)
        eq(events, dict(plain=[], wide=[]), "Timed traces")
    refs, prior = {}, 0
    expected = []
    for index, (point, row) in enumerate(zip(schedule(cfg), doc["records"], strict=True)):
        n, op, mode, _, _ = point
        if op == "P" and mode == 0:
            refs.update(anchor(n, doc["records"][index:index+6]))
            if cfg["check"]:
                stream = doc["upstream"][len(expected)]["stream_sha256"]
                expected.append(reference(cfg, ids, n, refs[n][0], stream))
            else:
                eq(refs[n], checked[n], "Scores differ from worker-matched proof")
        prior = c.check_record(cfg, refs, point, row, prior)
    eq(doc["upstream"], expected, "Missing independent replay or wrong mask")
    eq(doc["summary"], summarize(cfg, doc["records"]), "Changed statistics")
    return refs


def capture(args):
    check = args.action == "check"
    need(args.cpus and args.work and not args.out.exists() and not args.out.is_symlink()
         and args.out.parent.is_dir(), "Supply --cpus, --work and unused --out")
    need(check == (args.proof is None), "Only timing needs an existing --proof")
    cfg = settings(args.cpus, args.include_short, check)
    cpus = list(map(int, args.cpus.split(",")))
    need(sorted(os.sched_getaffinity(0)) == cpus, "Use the stated taskset")
    ids, lineage = source()
    work = args.work.resolve(strict=True)
    linked = build(work, lineage)
    proof_raw = args.proof.read_bytes() if args.proof else None
    checked = None
    if not check:
        proof = r.read(proof_raw)
        eq(proof["settings"], settings(args.cpus, args.include_short, True), "Wrong proof layout")
        eq(proof["build"], linked, "Wrong proof executable")
        checked = verify(proof)
    filename, size, gguf, *_ = r.MODELS[MODEL]
    model = (ROOT/"models"/MODEL/filename).resolve(strict=True)
    exe = work/"multi"
    checker = ROOT/"build/upstream/bin/check-desktop-logits"
    paths = [model, exe, checker if check else args.proof]
    before = [r.identity(p) for p in paths]
    records, independent = [], []
    with ExitStack() as stack:
        lock = stack.enter_context(model.open("rb"))
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        need(os.path.samestat(os.fstat(lock.fileno()), model.stat()) and model.stat().st_size == size
             and r.digest(model) == gguf, "Unexpected Qwen3 file")
        if check:
            need(r.digest(checker) == r.UPSTREAM, "Unexpected b13171 checker")
        fd = os.memfd_create("kv-worker-reference")
        stack.callback(os.close, fd)
        children = [c.Child(stack, exe, model, cfg, arm, fd) for arm in c.ARMS]
        descriptions = {arm: child.header for arm, child in zip(c.ARMS, children, strict=True)}
        eq(descriptions, headers(cfg, ids), "Worker identity")
        prior = 0
        for point in schedule(cfg):
            n, op, mode, _, place = point
            active, parked = children[mode], children[1-mode]
            if op == "T":
                previous = parked.ticks()
                left = time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)
                row = active.ask(b"T")
                right = time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)
                row.update(host=[left, right], parked_ticks=parked.ticks()-previous)
            else:
                row = active.ask(op.encode())
            records.append(row)
            if op == "W" and mode == 0:
                need(os.fstat(fd).st_size == c.TOTAL, "Incomplete default score file")
            if op in "PWD":
                if op != "D" or mode == 0:
                    continue
                ref = anchor(n, records[-6:])
                # Both complete warmups must pass before the first timing signal.
                for warm, item in zip(("P", "W", "D"), (0, 2, 4), strict=True):
                    for arm in (0, 1):
                        c.check_record(cfg, ref, (n, warm, arm, -1, arm), records[-6+item+arm], prior)
                if check:
                    independent.append(upstream(cfg, checker, model, fd, n, ids, ref))
                else:
                    eq(ref[n], checked[n], "Score or token drift")
                print("Verified", args.cpus, n, "default and grouped AVX-512", flush=True)
            else:
                prior = c.check_record(cfg, ref, point, row, prior)
                if op == "T" and place == 1:
                    print(n, "pair", point[3]+1, "complete", flush=True)
        events = {arm: child.ask(b"Q") for arm, child in zip(c.ARMS, children, strict=True)}
        need(before == [r.identity(p) for p in paths] and sorted(os.sched_getaffinity(0)) == cpus,
             "Input or affinity drift")
    eq(source(), (ids, lineage), "Changed source pins")
    eq(build(work, lineage), linked, "Changed executable")
    doc = dict(settings=cfg, build=linked, headers=descriptions, events=events, records=records,
               upstream=independent, proof_sha256=r.sha(proof_raw) if proof_raw else None,
               summary=summarize(cfg, records))
    verify(doc, proof_raw)
    with args.out.open("x", encoding="utf-8") as output:
        json.dump(doc, output, separators=(",", ":"), allow_nan=False)
        output.write("\n")
    return doc


def show(doc):
    print("Qwen3 0.6B", doc["settings"]["cpus"], doc["settings"]["lengths"], "strict CPU workers")
    if doc["settings"]["check"]:
        stats = doc["summary"]
        print("PASS", stats["fp32_per_arm"], "FP32 values per arm,", stats["upstream_fp32"], "against b13171")
        return
    for n, stats in doc["summary"].items():
        for metric in ("wall_ns", "cpu_ns"):
            s = stats[metric]
            print(f"{n} {metric} default {s['default_ms']:.3f} to wide {s['wide_ms']:.3f} ms "
                  f"paired {s['paired']:.4f}x {s['wins']}/8 MAD {s['mad']:.4f} "
                  f"default first {s['default_first']:.4f}x wide first {s['wide_first']:.4f}x")
    print("PASS serial process windows with exact scores and coverage")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("check", "time", "audit"))
    p.add_argument("--cpus", choices=PLACEMENT)
    p.add_argument("--include-short", action="store_true", help="Add the forced 517-ID grouping control")
    p.add_argument("--work", type=Path)
    p.add_argument("--out", type=Path, required=True, help="New capture path, or existing report for audit")
    p.add_argument("--proof", type=Path, help="Full check at the same placement, required for timing")
    a = p.parse_args()
    if a.action == "audit":
        doc = r.read(a.out.read_bytes())
        verify(doc, a.proof.read_bytes() if a.proof else None)
        if a.cpus:
            eq(a.cpus, doc["settings"]["cpus"], "Unexpected placement")
        if a.include_short:
            need(doc["settings"]["include_short"], "Expected short control")
    else:
        doc = capture(a)
    show(doc)


if __name__ == "__main__":
    try:
        main()
    except (IndexError, TypeError, KeyError, OSError, ValueError, RuntimeError) as error:
        raise SystemExit("DECLINED worker comparison. "+str(error)) from error
