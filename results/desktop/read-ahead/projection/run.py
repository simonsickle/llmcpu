"""Time projection advice on the original GGUF before or after vocabulary loading.

Use a private patched CPU build and close other readers before --drop-gguf.
The advisory lock covers only this owned and hash-verified file.
"""
import argparse
import json
import os
from pathlib import Path
import re
import sys
from unittest.mock import patch

from audit import serialize, summarize, validate_meta, verify, verify_proof
from protocol import (ARMS, CHUNKS, DENSE, MODELS, OSS, PROMPTS, SOURCE, STEPS, STREAMING,
                      digest, require, schedule, validate_row, validate_sources)


def evidence(lines):
    hints = [s for s in lines if s.startswith("llmcpu output hint")]
    require(len(hints) == 1, f"Expected one projection marker, found {len(hints)}")
    reject = ("llmcpu head advice", "llmcpu next ", "llmcpu route metadata", "llmcpu GGUF expert read-ahead",
              "llmcpu prefetched small GGUF expert pool", "llmcpu verified batch", "llmcpu slots scores")
    require(not any(s.startswith(reject) or "using device CUDA" in s for s in lines),
            "Unexpected reader, speculative decoding or GPU")
    trace = [s for s in lines if (s in (DENSE, STREAMING, "llmcpu checker repack disabled")
             or s.startswith("llmcpu raw GGUF demand") or
             (s.startswith(("llmcpu Q4_K ", "llmcpu Q8_0 ", "llmcpu MXFP4 ")) and
              s.endswith("AVX-512 VNNI")))]
    return dict(hint=hints[0], trace=trace)


def collect(a, b, model, binaries, arm, prepare):
    reader = "layer" if a.weights == "stream-gguf" else "mapped"
    env = {k: v for k, v in b.environment(reader).items() if not k.startswith("LLAMA_ARG_")}
    env.update(LLMCPU_HEAD_PREFETCH=arm)
    if a.scores:
        b.weight_cache.options(model, "cpu", a.weights, env)
        env.update(LLMCPU_STOCK="0", LLMCPU_CHECK_ROW_MAJOR="1", LLMCPU_TRACE="1")
        steps = None if a.scores == "full" else MODELS[a.model]["decode"]["positions"]
        result = dict(prelaunch_resident_pages=prepare())
        scores, lines = b.probe(binaries["checker"], model, 3, steps, env, arm)
        result["scores"] = scores
    else:
        steps = STEPS
        server = binaries["server"]
        result = dict(prelaunch_resident_pages=prepare())
        # Preserve every normal bundled CPU option while selecting this isolated executable.
        with (patch.dict(os.environ, env, clear=True),
              patch.object(b.local, "runtime", return_value=server),
              b.local.running(model, "cpu", 3, b.CTX, mask="0x15", batch_threads=3,
                              batch_mask="0x15", weights=a.weights, bench=True, record_ids=True) as client):
            require(client.binary == server and client.checkpoints_disabled and client.weights == a.weights,
                    "Unexpected server, checkpoints or layout")
            result.update(b.measure_pair(client, b.PROMPTS[a.prompt], steps))
        lines = client.evidence
        ids = []
        for line in lines:
            if line.startswith("llmcpu delivered"):
                m = re.fullmatch(r"llmcpu delivered (\d+)", line)
                require(m and int(m[1]) < MODELS[a.model]["decode"]["width"], "Bad delivered ID")
                ids.append(int(m[1]))
        require(len(ids) == 2 * steps, "Missing or extra delivered IDs")
        from bench_desktop import digest as token_digest
        result["delivery"] = [token_digest(ids[:steps]), token_digest(ids[steps:])]
    if a.model == OSS:
        b.proof(lines, reader, steps, checks=bool(a.scores), cold=a.drop_gguf)
    result.update(evidence(lines))
    return result


def run(a):
    validate_sources(a.repo, patched=True)
    scripts = (a.repo / "scripts").resolve(strict=True)
    sys.path.insert(0, str(scripts))
    import bench_gguf_reads as bench
    require(all(Path(sys.modules[name].__file__).resolve().parent == scripts
                for name in ("bench_gguf_reads", "bench_desktop", "bench_reads", "local", "check_desktop",
                             "fetch_desktop", "weight_cache")), "Wrong helper import")
    require(tuple(bench.CHUNKS) == CHUNKS and set(bench.PROMPTS) == set(PROMPTS) and bench.CTX == 2048,
            "Unexpected fixtures")
    cpus = sorted(os.sched_getaffinity(0))
    require(cpus == [0, 2, 4], "Use taskset -c 0,2,4")
    info = MODELS[a.model]
    model = bench.local.resolve_model(a.model)
    require(bench.fetch_desktop.PACKAGES[a.model][2][model.name] == info["model_sha256"]
            and bench.fetch_desktop.SINGLE_FILE_BYTES[a.model] == info["bytes"], "Unknown model package")
    binaries = {k: (a.bin_dir / f).resolve(strict=True)
                for k, f in (("server", "llama-server"), ("checker", "check-desktop-logits"))}

    def identity():
        return sorted(os.sched_getaffinity(0)), [bench.weight_cache.identity(p) for p in binaries.values()]

    initial = identity()
    hashes = {k + "_sha256": bench.weight_cache.sha256(p) for k, p in binaries.items()}
    order = [list(ARMS)] if a.scores else schedule(a.prompt, a.rounds)
    meta = dict(version="projection-v1", model=a.model, model_sha256=info["model_sha256"], weights=a.weights,
                threads=3, mask="0x15", cpus=cpus, drop_gguf=a.drop_gguf, source_sha256=SOURCE, **hashes,
                kind=a.scores or "timing", steps=info[a.scores]["positions"] if a.scores else STEPS,
                prompt=None if a.scores else a.prompt, order=order,
                proof_sha256=digest(a.proof) if a.proof else None)
    validate_meta(meta)
    expected_region = verify_proof(meta, a.proof)
    rounds = []
    journal = a.out.with_suffix(a.out.suffix + ".rows")
    with journal.open("x", encoding="utf-8") as file:
        def log(row):
            file.write(serialize(row))
            file.flush()
        log(meta)
        with bench.owned_gguf(model, info["model_sha256"], info["bytes"], a.drop_gguf) as prepare:
            reference = None
            for i, trial in enumerate(order, 1):
                group = {}
                for arm in trial:
                    print(f"Round {i} {arm}", flush=True)
                    require(identity() == initial, "Changed executable or affinity")
                    try:
                        row = collect(a, bench, model, binaries, arm, prepare)
                        signature = validate_row(meta, arm, row)
                        if reference is None:
                            reference = signature
                        require(signature == reference, "Output, coverage or range changed")
                        if expected_region:
                            require(signature[0][0] == expected_region, "Score proof range mismatch")
                        require(identity() == initial, "Changed executable or affinity")
                    except BaseException as e:
                        log(dict(round=i, arm=arm, failure=type(e).__name__))
                        raise
                    group[arm] = row
                    log(dict(round=i, arm=arm, row=row))
                    print(row["hint"], row["scores"]["logits"] if a.scores else row["launch"]["wall_s"],
                          flush=True)
                rounds.append(group)
        log(dict(complete=True))
    report = dict(header=meta, rounds=rounds, summary=None if a.scores else summarize(rounds),
                  journal_sha256=digest(journal))
    verify(report, a.proof)
    with a.out.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")
    print("Verified", a.model, a.weights, meta["kind"], len(order), "round(s)")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=MODELS)
    p.add_argument("--repo", type=Path, default=Path("."), help="Isolated patched checkout")
    p.add_argument("--bin-dir", required=True, type=Path, help="Checker and server from the patched checkout")
    p.add_argument("--weights", required=True, choices=("mapped", "stream-gguf"))
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--drop-gguf", action="store_true")
    task = p.add_mutually_exclusive_group(required=True)
    task.add_argument("--scores", choices=("decode", "full"))
    task.add_argument("--proof", type=Path, help="Time a build that passed the matching decode test")
    p.add_argument("--prompt", choices=PROMPTS, help="Timing only, default tiny")
    p.add_argument("--rounds", type=int, choices=(6, 12), help="Timing only, default 6")
    args = p.parse_args()
    if args.scores and (args.prompt or args.rounds):
        p.error("--scores uses a single fixed fixture. Use --proof to set a prompt or round count")
    args.prompt = args.prompt or "tiny"
    args.rounds = args.rounds or 6
    journal = args.out.with_suffix(args.out.suffix + ".rows")
    if sys.platform != "linux" or args.out.exists() or journal.exists() or not args.out.parent.is_dir():
        p.error("Use Linux and fresh report and journal paths with an existing parent")
    run(args)


if __name__ == "__main__":
    main()
