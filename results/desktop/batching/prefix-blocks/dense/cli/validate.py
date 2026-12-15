"""Validate complete JSONL command launches without opening any model or executable."""
import hashlib
import json
from pathlib import Path
import re
from statistics import median

SERVER = None  # The isolated run must supply the built server digest.
MODELS = {
    "qwen2.5-1.5b": ("qwen2.5-1.5b-instruct-q4_k_m.gguf",1117320736,
                     "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"),
    "qwen3-4b": ("Qwen3-4B-Instruct-2507-Q4_K_M.gguf",2497281120,
                 "3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597"),
    "qwen3-0.6b": ("Qwen3-0.6B-Q8_0.gguf", 639446688,
                   "9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031"),
    "granite-moe": ("granite-3.0-1b-a400m-instruct-Q4_K_M.gguf", 821845024,
                    "074f09e13484e54e73c93830d34e9fa9917a6319fb8bae762a22594b9b4da0dc"),
}
STAFF = "results/desktop/document-alignment/staff.csv"
SCENARIOS = "results/desktop/batching/prefix-blocks/scenarios.py"
COMMAND = "scripts/batch_prompts.py"
LOCAL = "scripts/local.py"
SHARED = {
    STAFF: "b67edd9570c129e62f84cdf768481b226336f989af3480b6260e1a86e4b8552c",
    SCENARIOS: "29f33e969ec37e6ca35f8dab5a6fa0327bd6f78f0cc42af766a6283e49a90d77",
    "scripts/cpu_cache.py": "8e6174a2281fa8db74a1c603a30014f1837f193cf65d0f8edfad22e7b66c81e2",
    "scripts/fetch_desktop.py": "92872b9b06cd8556046de4f1c460f2d6c325c421e41387b6bb5664cf1b0d3034",
    "scripts/prefix_cache.py": "d89acbd3b9c8121a1fb27af67a48c93b0fa0f7c0651ab4783050b54d143de423",
    "scripts/prepare_dense.py": "341e9f8d2a5c1bdae0496e96bbbdcd0960bd8121b70d35b51e8cde56b19fd9ee",
    "scripts/prepare_palette.py": "6faed31ced6fcec6cc2953891a37f1f9b3d234ee6935f7dd259b84280b3a51ac",
    "scripts/prepare_projection.py": "da5f9ce843936682e76774821ceafdd3f2f1aa2b20781da1aebc90d26fbe661b",
    "scripts/prepare_screen.py": "8425d294d936715ab0f3d1813a86cfeb089ac7117efad5e978e0e2ec8241e770",
    "scripts/weight_cache.py": "7c52c2ccf9629338d40dfe12a11418dc0d33ade3ef4bf64611b64aac5bef55d6",
}
PROFILES = {
    "dense53": {
        COMMAND: "fadf5c17251390743e1a536cadaf1801dc3f1ccb58f23595fb1379b02dfac8af",
        LOCAL: "a1d92890ca19e597dcb7b51ae4adcb67a85d4d1e8c18566587fcc0dd25bb7a54",
    },
    "reuse51": {
        COMMAND: "4e60ae6060c8387d88383401314d800800dc498f138e526e9c4d3b2cfe400547",
        LOCAL: "ffa6aaf842d2774392fdbf267393be9fa824583ea8a8e2f9375b466716fbd59a",
    },
    "extended": {
        COMMAND: "f0f412175429af2295dfce30fd1b0e41150d8a28b231d72c5a9263c7fab936ba",
        LOCAL: "d8bfeeb07e34e5ccdd88e9c7029f8b8b2586a9d3432ffce691e6808fa6fcce11",
    },
}
DOCS = "1f4bc508e665562b76ffb846bd01e96c4963776513a11502e9800c1acb46eda3"
STDIN = {
    False: (18532, "113d048c68518634015e9f71f8a4b5771b0b1e11fd08453929f5ed9d0155acb6"),
    True: (7017, "905eea63e696e4830322029860702631f8ba7645d69eac4c6cf4d9af52e11d7b"),
}
PEOPLE = ["Amina", "Clara", "Vera", "Jacob", "Fatima", "Willem", "Ingrid", "Bruno"]
# Independent token counts from the raw eight-request score runs at this revision.
RAW_CERTS = {}
RAW_COUNTS = {
    "qwen3-0.6b": [1089, 1088, 1088, 1088, 1089, 1089, 1089, 1088],
    "granite-moe": [1189, 1189, 1189, 1188, 1190, 1188, 1188, 1189],
}
A, B = "--recompute-prefix", "--reuse-prefix"
PAIRS = ((A, B), (B, A), (B, A), (A, B))
STEPS = 8
CPUS = [0, 2, 4]
STOPS = ("eos", "word", "limit")
FIELDS = ["id", "response", "stop", "prompt_tokens", "generated_tokens"]


def need(value, why):
    if not value:
        raise ValueError(why)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def unique(items):
    need(len(items) == len(dict(items)), "Duplicate JSON keys")
    return dict(items)


def bad_number(token):
    raise ValueError("Invalid number " + token)


def decode(s):
    return json.loads(s, object_pairs_hook=unique, parse_constant=bad_number)


def same(left, right, why):
    need(json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(right, sort_keys=True, allow_nan=False), why)


def sources(profile):
    need(type(profile) is str and profile in PROFILES, "Unknown source profile")
    return {**SHARED, **PROFILES[profile]}


def metadata(model, raw, smoke, server=SERVER, profile="dense53"):
    need(type(model) is str and model in MODELS, "Unexpected model")
    need(type(raw) is bool and type(smoke) is bool and not (smoke and raw), "Smoke requires chat")
    need(type(server) is str and re.fullmatch("[a-f0-9]{64}", server), "Invalid executable digest")
    filename, size, sha = MODELS[model]
    nbytes, question_sha = STDIN[smoke]
    if raw and model in ("qwen2.5-1.5b", "qwen3-4b"):
        need(model in RAW_CERTS, "A matching dense raw score certificate is required")
    return dict(model=model, raw=raw, smoke=smoke, weights="mapped", model_file=filename,
                raw_proof_sha256=RAW_CERTS.get(model) if raw else None,
                model_bytes=size, model_sha256=sha, server_sha256=server, profile=profile,
                source_sha256=sources(profile), documents_sha256=DOCS, stdin_bytes=nbytes,
                stdin_sha256=question_sha, workers=CPUS.copy(), threads=3, mask="0x15", context=2048,
                slots=1, block=256, steps=STEPS, clock="disabled" if smoke else "perf_counter_ns")


def command(meta, arm):
    args = ["-BS", "-X", "utf8", COMMAND, meta["model"], "--threads", "3", "--mask", "0x15",
            "--steps", str(STEPS), "--slots", "1", "--ctx", "2048", "--weights", "mapped", arm]
    return args + (["--raw"] if meta["raw"] else [])


def order(smoke):
    return PAIRS[:1] if smoke else PAIRS


def payload(docs, smoke):
    need(digest(json.dumps(docs, ensure_ascii=False, separators=(",", ":")).encode()) == DOCS,
         "Directory text differs")
    jobs = docs
    if smoke:
        jobs = [*docs[:2], ("short", "What is 2 plus 2? Answer with one number."), ("repeat", docs[0][1])]
    data = "".join(json.dumps(dict(id=k, prompt=text), ensure_ascii=False, separators=(",", ":")) + "\n"
                   for k, text in jobs).encode("utf-8")
    need((len(data), digest(data)) == STDIN[smoke], "JSONL input differs")
    return data


def stdout(rows, meta):
    names = ["Amina", "Clara", "short", "repeat"] if meta["smoke"] else PEOPLE
    need(type(rows) is list and len(rows) == len(names), "Incomplete or extra CLI answers")
    for i, (name, row) in enumerate(zip(names, rows, strict=True)):
        need(type(row) is dict and list(row) == FIELDS and row["id"] == name, "Answer fields or order")
        need(type(row["response"]) is str, "Missing text")
        n, count, stop = row["prompt_tokens"], row["generated_tokens"], row["stop"]
        need(type(n) is int and 0 < n <= 2048-STEPS-2, "Invalid prompt length")
        need(type(count) is int and 1 <= count <= STEPS and stop in STOPS and
             (stop != "limit" or count == STEPS), "Inconsistent natural stop or token count")
        if name == "short":
            need(n < 256, "Unexpected long control")
        else:
            need(n > 1024, "Unexpected short directory prompt")
        if meta["raw"]:
            need(n == RAW_COUNTS[meta["model"]][i], "Raw prompt token count")
    if meta["smoke"]:
        same(dict(rows[0], id="repeat"), rows[-1], "Repeated long prompt changed after short prompt")
    # The CLI emits exactly one JSON object per line in this field order.
    return "".join(json.dumps(r, allow_nan=False) + "\n" for r in rows).encode("utf-8")


def parse(raw, meta):
    rows = [decode(line) for line in raw.splitlines()]
    need(stdout(rows, meta) == raw, "Inconsistent stdout encoding, spacing or line endings")
    return rows


def launch(meta, arm, i, raw, elapsed):
    return dict(pair=i, argv=command(meta, arm), stdout_sha256=digest(raw), stdout_bytes=len(raw),
                elapsed_ns=elapsed, status=0, stderr_bytes=0)


def summarize(rows, launches, smoke):
    result = dict(prompt_tokens=sum(r["prompt_tokens"] for r in rows),
                  generated_tokens=sum(r["generated_tokens"] for r in rows),
                  stops={s: sum(r["stop"] == s for r in rows) for s in STOPS})
    if smoke:
        return result
    groups = [{a: launches[i*2+j]["elapsed_ns"] for j, a in enumerate(arm)} for i, arm in enumerate(PAIRS)]
    ratios = [g[A]/g[B] for g in groups]
    blocks = [sum(g[A] for g in groups[i:i+2])/sum(g[B] for g in groups[i:i+2]) for i in (0, 2)]
    result["timing"] = dict(
        recompute_s=median(g[A] for g in groups)/1e9, reuse_s=median(g[B] for g in groups)/1e9,
        paired=median(ratios), ratios=ratios, wins=sum(r > 1 for r in ratios),
        recompute_first=median((ratios[0], ratios[3])), reuse_first=median((ratios[1], ratios[2])),
        four_launch_ratios=blocks, median_saved_s=median(g[A]-g[B] for g in groups)/1e9)
    return result


def verify(doc, server=SERVER, profile="dense53"):
    need(type(doc) is dict and set(doc) == {"meta", "answers", "launches", "summary"}, "Record fields")
    meta = doc["meta"]
    need(type(meta) is dict, "Experiment metadata")
    same(meta, metadata(meta.get("model"), meta.get("raw"), meta.get("smoke"), server, profile),
         "Model, server, scripts, input or settings changed")
    rows, launches = doc["answers"], doc["launches"]
    raw = stdout(rows, meta)
    pairs = order(meta["smoke"])
    need(type(launches) is list and len(launches) == 2 * len(pairs), "Missing or extra commands")
    for i, pair in enumerate(pairs):
        for j, arm in enumerate(pair):
            record = launches[i*2+j]
            need(type(record) is dict, "Invalid launch")
            ns = record.get("elapsed_ns")
            need(ns is None if meta["smoke"] else type(ns) is int and 0 < ns < 2**63, "Invalid timing")
            same(record, launch(meta, arm, i+1, raw, ns), "Command settings, launch order or output mismatch")
    summary = summarize(rows, launches, meta["smoke"])
    same(doc["summary"], summary, "Wrong paired arithmetic or stop counts")
    return summary


def load(path, server=SERVER, profile="dense53"):
    raw = Path(path).read_bytes()
    doc = decode(raw)
    verify(doc, server, profile)
    return digest(raw), doc
