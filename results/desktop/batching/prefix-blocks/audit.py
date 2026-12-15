"""Validate one-slot prefix reuse records using Python 3.11+, without a model or executable."""
from hashlib import sha256
import json
import math
from pathlib import Path
import re

# Independent identities and shapes for the b13171 study.
SERVER = "75c87275d374f0c650dc6a2be10665245fd8700e18db8381daf85137da2e8981"
SOURCES = {
    "run.py": "534c102b19902d503e991721553384baf760f7059dee9d358cd97fcdee42ea71",
    "scenarios.py": "29f33e969ec37e6ca35f8dab5a6fa0327bd6f78f0cc42af766a6283e49a90d77",
}
QUESTIONS = "1f4bc508e665562b76ffb846bd01e96c4963776513a11502e9800c1acb46eda3"
MODELS = {
    "qwen3-0.6b": (151936, "9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031"),
    "qwen2.5-1.5b": (151936, "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"),
    "qwen3-4b": (151936, "3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597"),
    "granite-moe": (49155, "074f09e13484e54e73c93830d34e9fa9917a6319fb8bae762a22594b9b4da0dc"),
}
NAMES = ("Amina", "Clara", "Vera", "Jacob", "Fatima", "Willem", "Ingrid", "Bruno")
SIZES = (255, 256, 257, 258, 511, 512, 513, 514, 769, 769, 768, 771, 300, 301)
SCORE_ARMS = ["fresh", "blocks", "automatic"]
ORDER = (["fresh", "blocks"], ["blocks", "fresh"], ["blocks", "fresh"], ["fresh", "blocks"])
BLOCK = 256
DIGEST = re.compile("[0-9a-f]{64}")


def need(condition, message):
    if not condition:
        raise ValueError(message)


def distinct(items):
    obj = dict(items)
    need(len(items) == len(obj), "Duplicate JSON key")
    return obj


def invalid(x):
    raise ValueError(f"Invalid JSON number {x}")


def decode(raw):
    return json.loads(raw.decode("utf-8"), object_pairs_hook=distinct, parse_constant=invalid)


def sources(directory):
    for name, expected in SOURCES.items():
        need(sha256((directory / name).read_bytes()).hexdigest() == expected, f"Changed launcher {name}")


def digest(x):
    return sha256(json.dumps(x, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def keys(d, fields, what):
    need(type(d) is dict and set(d) == set(fields.split()), f"{what} fields")


def integer(n, low, high):
    return type(n) is int and low <= n <= high


def sha(x, what):
    need(type(x) is str and DIGEST.fullmatch(x), f"{what} SHA-256")


def elapsed(t, what):
    need(type(t) in (int, float) and 0 < t < math.inf, f"Invalid {what}")


def metadata(m, server):
    keys(m, "model model_sha256 server_sha256 weights workers ubatch context scenario steps documents_sha256 avx2",
         "Metadata")
    sha(server, "Expected executable")
    model = m["model"]
    need(type(model) is str and model in MODELS, "Unknown model")
    width, gguf = MODELS[model]
    need(m["model_sha256"] == gguf and m["server_sha256"] == server, "Model or server identity")
    need(m["weights"] in ("mapped", "repack") and type(m["avx2"]) is bool, "Layout or ISA")
    need(m["workers"] == [0, 2, 4] and all(type(i) is int for i in m["workers"]), "Worker mask")
    need(integer(m["context"], 2048, 2048) and integer(m["ubatch"], BLOCK, BLOCK), "Context or microbatch")
    need(type(m["steps"]) is int and m["steps"] in (3, 8, 16), "Step count")
    need(m["scenario"] in ("edges", "directory") and m["documents_sha256"] == QUESTIONS, "Document fixture")
    return width


def products(events, meta):
    need(type(events) is list and all(type(s) is str and s.isascii() and s.isprintable()
         and s.startswith("llmcpu ") and s == s.strip() and not s.startswith(
             ("llmcpu slots ", "llmcpu delivered ", "llmcpu prefix blocks ")) for s in events),
         "Unexpected kernel record")
    need(events == sorted(set(events)) and "llmcpu greedy AVX2" in events, "Missing or repeated kernel evidence")
    avx2 = meta["avx2"]
    if avx2:
        need(not any("AVX-512" in s or "VNNI" in s for s in events), "Unexpected wide operation")
    if meta["model"] == "qwen3-0.6b":
        isa = "AVX2-FMA" if avx2 else "AVX-512 VNNI"
        ops = ("prompt", "GEMV") if avx2 else ("16-token prompt", "GEMV")
        need(all(f"llmcpu Q8_0 {op} {isa}" in events for op in ops), "Missing Q8_0 prompt or generation")
        return
    if meta["weights"] == "mapped":
        isa = "AVX2" if avx2 else "AVX-512 VNNI"
        need(f"llmcpu Q4_K raw GEMV {isa}" in events, "Missing mapped Q4_K multiplication")
        need(not any(s.startswith("llmcpu Q4_K GEMV ") for s in events), "Unexpected repacked Q4_K")
    else:
        marker = "llmcpu Q4_K AVX2-FMA" if avx2 else "llmcpu Q4_K GEMV AVX-512 VNNI"
        need(marker in events, "Missing repacked Q4_K multiplication")


def lcp(left, right):
    for i, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return i
    return min(len(left), len(right))


def reuse(previous, ids, arm):
    if previous is None or arm == "fresh":
        return 0, None
    # The final sampled token is delivered but never decoded into KV.
    prev = previous["ids"]
    stored = prev + previous["tokens"][:-1]
    common = lcp(stored, ids)
    if arm == "automatic":
        return min(common, len(ids) - 1), None
    # Independently enumerate completed non-terminal prompt chunks. Do
    # not treat generated tokens as evidence of a completed prompt chunk.
    limit = min(len(prev), len(ids))
    stop = 0
    while stop + BLOCK < limit and prev[stop:stop+BLOCK] == ids[stop:stop+BLOCK]:
        stop += BLOCK
    return stop, f"llmcpu prefix blocks {common} {len(prev)} {len(ids)} {stop}"


def row(r, name, width, steps, scores):
    base = "name ids tokens text_sha256 prompt_n cache_n prompt_ms predicted_ms wall_s ttft_s"
    keys(r, base + (" scores" if scores else ""), name)
    need(r["name"] == name, "Unexpected request order")
    for key, lo, hi in (("ids", 2, 2048 - steps - 2), ("tokens", steps, steps)):
        ids = r[key]
        need(type(ids) is list and lo <= len(ids) <= hi and
             all(integer(x, 0, width - 1) for x in ids), f"{name} {key}")
    n = len(r["ids"])
    need(integer(r["prompt_n"], 1, n) and integer(r["cache_n"], 0, n-1)
         and r["prompt_n"] + r["cache_n"] == n, f"{name} cache accounting")
    sha(r["text_sha256"], name)
    if scores:
        hashes = r["scores"]
        need(type(hashes) is list and len(hashes) == steps, f"{name} score rows")
        for h in hashes:
            sha(h, f"{name} score")
    for key in ("ttft_s", "wall_s", "prompt_ms", "predicted_ms"):
        elapsed(r[key], f"{name} {key}")
    need(r["ttft_s"] < r["wall_s"] and r["prompt_ms"] <= 1000 * r["ttft_s"] + 2 and
         r["prompt_ms"] + r["predicted_ms"] <= 1000 * r["wall_s"] + 2, f"{name} clocks")


def signature(r, scores):
    return (r["ids"], r["tokens"], r["text_sha256"], r["scores"] if scores else None)


def launch(data, arm, m, width, scores):
    keys(data, "rows setup_s wall_s trace events", arm)
    products(data["events"], m)
    elapsed(data["setup_s"], "setup time")
    elapsed(data["wall_s"], "launch time")
    rows = data["rows"]
    edges = m["scenario"] == "edges"
    names = [f"edge-{i}" for i in range(len(SIZES))] if edges else NAMES
    need(type(rows) is list and len(rows) == len(names), f"{arm} request count")
    markers = []
    previous = None
    for r, name in zip(rows, names, strict=True):
        row(r, name, width, m["steps"], scores)
        expected, trace = reuse(previous, r["ids"], arm)
        need(r["cache_n"] == expected, f"{arm} {name} should reuse {expected} tokens")
        if trace is not None:
            markers.append(trace)
        previous = r
    need(data["trace"] == markers, f"{arm} prefix evidence")
    need(sum(r["wall_s"] for r in rows) <= data["wall_s"] + 1e-6, f"{arm} launch shorter than requests")
    if edges:
        longest = rows[SIZES.index(max(SIZES))]["ids"]
        need(all(r["ids"] == longest[:n] and len(r["ids"]) == n for r, n in zip(rows, SIZES)),
             "Expected nested boundary prompts")
        if arm != "automatic":
            need(signature(rows[8], scores) == signature(rows[9], scores), "Repeated 769-token answer changed")
    else:
        ids = [r["ids"] for r in rows]
        need(len(set(map(tuple, ids))) == len(ids), "Duplicate directory requests")
        need(all(lcp(ids[0], x) >= BLOCK for x in ids), "Directory lacks a complete shared block")
    return rows


def verify(doc, *, proof=None, proof_sha=None, server=SERVER):
    keys(doc, "meta scores proof_sha256 rounds", "Experiment")
    m = doc["meta"]
    width = metadata(m, server)
    scores = doc["scores"]
    groups = doc["rounds"]
    need(type(scores) is bool and type(groups) is list, "Experiment type")
    if scores:
        need(doc["proof_sha256"] is None and len(groups) == 1 and proof is None, "Score experiment shape")
        baseline = None
    else:
        sha(doc["proof_sha256"], "Reference")
        need(len(groups) in (4, 8) and proof is not None and proof_sha == doc["proof_sha256"],
             "Provide the original, matching score proof")
        need(type(proof) is dict and proof.get("scores") is True, "Expected a score proof")
        baseline = verify(proof, server=server)
        need(m == proof["meta"], "Proof settings differ")
    for i, group in enumerate(groups):
        order = SCORE_ARMS if scores else ORDER[i % 4]
        need(type(group) is dict and list(group) == order, "Unexpected arm order")
        for arm in order:
            rows = launch(group[arm], arm, m, width, scores)
            if baseline is None:
                baseline = rows
            for j, (expected, actual) in enumerate(zip(baseline, rows, strict=True)):
                need(expected["ids"] == actual["ids"], "Prompt changed")
                if arm != "automatic" or j == 0:
                    need(signature(expected, scores) == signature(actual, scores),
                         f"{arm} output mismatch for {actual['name']}")
    return baseline


def read_all(paths, server=SERVER):
    return from_bytes((Path(p).read_bytes() for p in paths), server=server)


def from_bytes(files, server=SERVER):
    # Resolve timing references by SHA-256 of the exact bytes, including
    # key order, whitespace and the final newline. The filename is irrelevant.
    records = {}
    for raw in files:
        h = sha256(raw).hexdigest()
        need(h not in records, "Repeated report")
        doc = decode(raw)
        need(type(doc) is dict and type(doc.get("scores")) is bool, "Missing score mode")
        records[h] = doc
    need(records, "Provide a score report")
    inputs = {}
    for d in records.values():
        ref = d.get("proof_sha256")
        if not d["scores"]:
            sha(ref, "Reference")
        baseline = verify(d, server=server, **({} if d["scores"] else
                          {"proof": records.get(ref), "proof_sha": ref}))
        prompts = [r["ids"] for r in baseline]
        key = d["meta"]["model"], d["meta"]["scenario"]
        need(inputs.setdefault(key, prompts) == prompts, "Tokenizer fixtures differ between experiments")
    return records
