"""Proof of independent in-memory prefix banks with no queue lookahead."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
from unittest.mock import patch

from banks import Banks, queue
from questions import SOURCE, documents

HERE = Path(__file__).resolve().parent
MODELS = {
    "qwen3-0.6b": (151936, "9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031"),
    "granite-moe": (49155, "074f09e13484e54e73c93830d34e9fa9917a6319fb8bae762a22594b9b4da0dc"),
}
RECORDS = ("llmcpu slots ", "llmcpu delivered ", "llmcpu prefix blocks ")
EDGES = [(0,257),(1,257),(2,257),(0,513),(1,512),(2,256),(0,512),(1,513),
         (3,257),(2,257),(3,259),(0,255),(1,257)]


def need(ok, why):
    if not ok:
        raise ValueError(why)


def digest(value):
    return hashlib.sha256(value).hexdigest()


def examples(scenario):
    if scenario == "directory":
        return [(key, text, None) for key, text in documents()]
    cases = EDGES if scenario == "edges" else [(0,257), (1,258), (2,259), (0,260)]
    docs = documents()
    return [(f"{rank}-{i}", f"Edition {i}\n" + docs[i % 3][1], n) for rank, (i, n) in enumerate(cases)]


def prompts(client, scenario, steps):
    for key, text, length in examples(scenario):
        ids = client.json("/tokenize", dict(content=text, add_special=True, parse_special=True))["tokens"]
        if length:
            need(len(ids) >= length, "short fixture")
            ids = ids[:length]
        need(2 <= len(ids) <= 2048 - steps - 2, "outside context")
        yield key, ids


def complete(local, client, key, ids, slot, use, expected, steps, width):
    payload = dict(id_slot=slot, prompt=ids, n_predict=steps, cache_prompt=use, seed=1,
                   temperature=0, return_tokens=True, ignore_eos=True)
    tokens, text = [], []
    started = perf_counter()
    final = first = None
    for now, part in local.events(client, "/completion", payload):
        need(final is None and part["index"] == 0 and part["id_slot"] in (-1,slot), "wrong stream")
        chunk = part["tokens"]
        need(len(chunk) <= 1 and all(type(t) is int and 0 <= t < width for t in chunk), "invalid token")
        if chunk:
            first = first or now
            tokens.extend(chunk)
        text.append(part["content"])
        if part["stop"]:
            final = part
    stop = perf_counter()
    need(final and final["id_slot"] == slot and not final["truncated"] and final["stop_type"] == "limit"
         and len(tokens) == steps and started < first <= stop, "request ended early")
    t, settings = final["timings"], final["generation_settings"]
    cached = t.get("cache_n", 0)
    need(type(cached) is int and cached == expected and t["prompt_n"] == len(ids)-cached and
         t["predicted_n"] == steps and not t.get("draft_n", 0) and settings["n_predict"] == steps
         and settings["temperature"] == 0 and settings["ignore_eos"] and not settings["backend_sampling"],
         (key, slot, expected, t))
    return dict(key=key, ids=ids, slot=slot, tokens=tokens, cache_n=cached, prompt_n=t["prompt_n"],
                text_sha256=digest("".join(text).encode()), ttft_s=first-started, wall_s=stop-started)


def common(a, b):
    return next((i for i, (x,y) in enumerate(zip(a,b)) if x != y), min(len(a),len(b)))


def inspect(run, meta, arm, scores):
    banks = 3 if arm == "banks" else 1
    width, steps = meta["width"], meta["steps"]
    allocator = Banks(banks)
    previous = [None] * banks
    transcript = []
    result = []
    need(len(run["rows"]) == len(examples(meta["scenario"])), "number of requests")
    for row, (key, _, length) in zip(run["rows"], examples(meta["scenario"]), strict=True):
        ids = row["ids"]
        n = len(ids)
        slot, _ = allocator.select(ids)
        need(row["slot"] == slot and row["key"] == key and (not length or length == n), "bank order")
        prior = previous[slot] if arm != "fresh" else None
        credit = 0
        if prior:
            old = prior["ids"]
            match = common(old, ids)
            credit = 256 * (min(match, len(old)-1, n-1) // 256)
            raw = common(old + prior["tokens"][:-1], ids)
            transcript.append(f"llmcpu prefix blocks {raw} {len(old)} {n} {credit}")
        need(row["cache_n"] == credit and row["prompt_n"] == n - credit, "prefix credit")
        need(len(row["tokens"]) == steps and all(type(i) is int and 0 <= i < width
                                                for i in ids + row["tokens"]), "tokens")
        hashes = row.get("scores", [])
        need(len(hashes) == (steps if scores else 0), "score count")
        for j, tok in enumerate(row["tokens"]):
            if scores:
                h = hashes[j]
                need(len(h) == 64 and len(bytes.fromhex(h)) == 32, "logit hash")
                count = 1 if j else n - credit
                offset = n-1+j if j else credit
                transcript += [
                    f"llmcpu slots view {int(banks>1)} {count} {slot} {offset} {int(j==0)} 1 {0 if j else count}",
                    f"llmcpu slots scores {slot} {n-1+j} {int(j==0)} {width} {h}",
                ]
            transcript.append(f"llmcpu delivered {tok}")
        previous[slot] = row
        allocator.commit(slot, ids)
        result.append((key, ids, row["tokens"], row["text_sha256"], hashes))
    need(run["trace"] == transcript, ("view, score or delivery mismatch", arm, run["trace"][:4], transcript[:4]))
    expected = {"fresh":0, "adjacent":768, "banks":5120}
    if meta["scenario"] == "directory":
        need(sum(row["cache_n"] for row in run["rows"]) == expected[arm], "directory block count")
    if arm == "banks":
        need(0 < run["bank_bytes"] <= 224 * 2**20 and any(row["cache_n"] for row in run["rows"]),
             "KV payload or missing bank hit")
    return result


def memory(client):
    lines = Path(f"/proc/{client.pid}/status").read_text().splitlines()
    return {k: int(next(s for s in lines if s.startswith(k + ":")).split()[1]) for k in ("VmRSS", "VmHWM")}


def launch(args, local, model, meta, arm):
    count = 3 if arm == "banks" else 1
    env = {k:v for k,v in os.environ.items() if not k.startswith(("LLMCPU_", "GGML_", "LLAMA_"))}
    env["LLMCPU_PREFIX_BLOCKS"] = "1"
    if args.scores:
        env["LLMCPU_TEST_SLOT_LOGITS"] = "1"
    if args.avx2:
        env.update(LLMCPU_AVX512="0", LLMCPU_VNNI="0")
    extra = ("--slots", "--no-kv-unified", "--cont-batching", "--threads-http", "2",
             "--no-log-prefix", "--no-log-timestamps")
    if count > 1:
        env["LLMCPU_PREFIX_BANKS"] = str(count)
        # The b13171 short option follows local.running's one-server default.
        # The slot inventory and native guard must independently confirm it.
        extra += ("-np", str(count))
    with (patch.dict(os.environ, env, clear=True), patch.object(local, "runtime", return_value=args.binary),
          local.running(model, "cpu", 3, 2048*count, mask="0x15", batch_mask="0x15", batch_threads=3,
                        bench=True, weights="mapped", record_ids=True, ubatch_size=256, extra=extra) as client):
        rows = client.json("/slots")
        need(len(rows) == count and {s["id"] for s in rows} == set(range(count)), "slots")
        bank_bytes = rows[0].get("llmcpu_prefix_bank_bytes", 0)
        need(client.binary == args.binary and client.weights == "mapped" and client.checkpoints_disabled
             and client.ubatch_size == 256 and all(
                 not s["is_processing"] and not s["speculative"] and s["n_ctx"] == 2048
                 and s.get("llmcpu_prefix_block") == 256 and s.get("llmcpu_prefix_banks",1) == count
                 and s.get("llmcpu_prefix_bank_bytes",0) == bank_bytes
                 and s.get("llmcpu_slot_policy") == ("serial" if count == 3 else None) for s in rows),
             ("policy", [(r["n_ctx"], r.get("llmcpu_prefix_block"), r.get("llmcpu_slot_policy")) for r in rows]))
        start_mem = memory(client)
        def ask(key, ids, slot, use, hits):
            return complete(local, client, key, ids, slot, use and arm != "fresh",
                            0 if arm == "fresh" else hits, args.steps, meta["width"])
        started = perf_counter()
        output = list(queue(prompts(client, args.scenario, args.steps), ask, count))
        wall = perf_counter() - started
        finish_mem = memory(client)
    evidence = client.evidence
    trace = [s for s in evidence if s.startswith(RECORDS)]
    events = sorted(set(s for s in evidence if s.startswith("llmcpu ") and not s.startswith(RECORDS)))
    need("llmcpu greedy AVX2" in events, "greedy marker")
    if args.avx2:
        need(not any("AVX-512" in s or "VNNI" in s for s in events), "wide ISA")
    if args.scores:
        hashes = [s.split()[-1] for s in trace if s.startswith("llmcpu slots scores ")]
        for i, row in enumerate(output):
            row["scores"] = hashes[i*args.steps:(i+1)*args.steps]
    return dict(rows=output, trace=trace, events=events, setup_s=client.setup, wall_s=wall,
                bank_bytes=bank_bytes, initial_kib=start_mem, final_kib=finish_mem)


def verify(doc, oracle=None):
    meta = doc["meta"]
    check = None
    if not doc["scores"]:
        need(oracle is not None and oracle["scores"] and oracle["meta"] == meta, "missing score proof")
        check = verify(oracle)
    rounds = doc["rounds"]
    need(len(rounds) in ((1,) if doc["scores"] else (4,8)), "round count")
    for i, group in enumerate(rounds):
        arms = ["adjacent","banks"] if i % 4 in (0,3) else ["banks","adjacent"]
        need(list(group) == (["fresh", *arms] if doc["scores"] else arms), "arm order")
        for arm, run in group.items():
            key = inspect(run, meta, arm, doc["scores"])
            if check is None:
                check = key
            if doc["scores"]:
                need(check == key, "scores, texts or IDs changed")
            else:
                need([r[:4] for r in check] == [r[:4] for r in key], "timed IDs or text changed")
    return check


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("alias", choices=MODELS)
    p.add_argument("--repo", type=Path, default=Path("."))
    p.add_argument("--binary", type=Path, required=True)
    p.add_argument("--scenario", choices=("smoke","edges","directory"), default="directory")
    p.add_argument("--steps", type=int, choices=(3,8), default=8)
    p.add_argument("--avx2", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    modes = p.add_mutually_exclusive_group(required=True)
    modes.add_argument("--scores", action="store_true")
    modes.add_argument("--proof", type=Path)
    p.add_argument("--rounds", type=int, choices=(4,8), default=4)
    args = p.parse_args()
    args.binary = args.binary.resolve(strict=True)
    args.repo = args.repo.resolve(strict=True)
    need(args.out.parent.is_dir() and not args.out.exists(), "fresh output path")
    sys.path.insert(0, str(args.repo / "scripts"))
    import local
    import weight_cache as wc
    model = local.resolve_model(args.alias)
    files = [args.binary, model, Path(local.__file__), HERE/"banks.py", HERE/"questions.py", Path(__file__), SOURCE]
    before = [wc.identity(f) for f in files]
    width, sha = MODELS[args.alias]
    need(sorted(os.sched_getaffinity(0)) == [0,2,4] and wc.sha256(model) == sha, "GGUF or CPUs")
    meta = dict(model=args.alias, model_sha256=sha, width=width, server_sha256=wc.sha256(args.binary),
                sources={f.name:wc.sha256(f) for f in files[2:]}, cpus=[0,2,4], ctx=2048, ubatch=256,
                batch=2048, scenario=args.scenario, steps=args.steps, avx2=args.avx2, raw=True,
                seed=1, temperature=0, ignore_eos=True, weights="mapped")
    oracle = None
    doc = dict(meta=meta, scores=args.scores, proof_sha256=None, rounds=[])
    if args.proof:
        raw = args.proof.read_bytes()
        doc["proof_sha256"] = digest(raw)
        oracle = json.loads(raw)
        need(oracle["meta"] == meta and oracle["scores"], "incompatible proof")
        verify(oracle)
    for i in range(1 if args.scores else args.rounds):
        arms = ["adjacent","banks"] if i % 4 in (0,3) else ["banks","adjacent"]
        group = {}
        for arm in (["fresh",*arms] if args.scores else arms):
            run = launch(args, local, model, meta, arm)
            inspect(run, meta, arm, args.scores)
            need(before == [wc.identity(f) for f in files] and sorted(os.sched_getaffinity(0)) == [0,2,4],
                 "files or affinity changed")
            print(i+1, arm, "slots", [r["slot"] for r in run["rows"]], "hits", sum(r["cache_n"] for r in run["rows"]),
                  "per-bank", run["bank_bytes"], "bytes", "peak", run["final_kib"]["VmHWM"], "KiB",
                  "" if args.scores else f"{run['wall_s']:.3f}s", flush=True)
            group[arm] = run
        doc["rounds"].append(group)
    verify(doc, oracle)
    if args.scores:
        print("PASS", width*args.steps*len(examples(args.scenario)), "FP32 values per arm")
    else:
        gains = [g["adjacent"]["wall_s"]/g["banks"]["wall_s"] for g in doc["rounds"]]
        print("paired median", median(gains), "wins", sum(g>1 for g in gains), len(gains))
    with args.out.open("x") as f:
        json.dump(doc, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
