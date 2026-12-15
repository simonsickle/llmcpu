"""Offline checks and paired latency calculations for the prefix-window JSONL experiment."""
import hashlib
import json
from pathlib import Path
import re
from statistics import median

SERVER = "4036aa5673063e219f3009078734743bbe1311316bf909912eb20150900e815b"
MODELS = {
    "qwen3-0.6b": ("Qwen3-0.6B-Q8_0.gguf", 639446688,
                   "9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031"),
    "granite-moe": ("granite-3.0-1b-a400m-instruct-Q4_K_M.gguf", 821845024,
                    "074f09e13484e54e73c93830d34e9fa9917a6319fb8bae762a22594b9b4da0dc"),
}
STAFF = "results/desktop/document-alignment/staff.csv"
QUESTIONS = "questions.py"
COMMAND = "scripts/batch_prompts.py"
LOCAL = "scripts/local.py"
SHARED = {
    STAFF: "b67edd9570c129e62f84cdf768481b226336f989af3480b6260e1a86e4b8552c",
    LOCAL: "ffa6aaf842d2774392fdbf267393be9fa824583ea8a8e2f9375b466716fbd59a",
    "scripts/cpu_cache.py": "8e6174a2281fa8db74a1c603a30014f1837f193cf65d0f8edfad22e7b66c81e2",
    "scripts/fetch_desktop.py": "92872b9b06cd8556046de4f1c460f2d6c325c421e41387b6bb5664cf1b0d3034",
    "scripts/prefix_cache.py": "d89acbd3b9c8121a1fb27af67a48c93b0fa0f7c0651ab4783050b54d143de423",
    "scripts/prepare_dense.py": "341e9f8d2a5c1bdae0496e96bbbdcd0960bd8121b70d35b51e8cde56b19fd9ee",
    "scripts/prepare_palette.py": "6faed31ced6fcec6cc2953891a37f1f9b3d234ee6935f7dd259b84280b3a51ac",
    "scripts/prepare_projection.py": "da5f9ce843936682e76774821ceafdd3f2f1aa2b20781da1aebc90d26fbe661b",
    "scripts/prepare_screen.py": "8425d294d936715ab0f3d1813a86cfeb089ac7117efad5e978e0e2ec8241e770",
    "scripts/weight_cache.py": "7c52c2ccf9629338d40dfe12a11418dc0d33ade3ef4bf64611b64aac5bef55d6",
}

FIXTURE = "d9a17f25722c10ba75fcd38ab696466b8212209510e77bfbe277709bf9f497c8"
SCHEDULER = "640232b623dffd21e227b379975645f4283c82b4faeea154c78dd93168e30b56"
DOCS = "8d49f8c90bf8103079a1bbe1fd4af56e659542312b4f4411e8df988bad18e349"
STDIN = "4b2e883187c7e1cdbaf0b41b11090729a6ffbfc145d427388532797e9ae3834b"
NAMES = ("Amina", "Clara", "Vera", "Jacob", "Fatima", "Willem", "Ingrid", "Bruno")
EDITIONS = (0, 1, 2, 0, 1, 2, 0, 1)
BASE, WINDOW = "input", "window"
PAIRS = ((BASE, WINDOW), (WINDOW, BASE), (WINDOW, BASE), (BASE, WINDOW))
CPUS = (0, 2, 4)
STEPS = 8
FIELDS = ("id", "response", "stop", "prompt_tokens", "generated_tokens")
STOPS = ("eos", "word", "limit")


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def unique(items):
    result = dict(items)
    need(len(result) == len(items), "Duplicate JSON key")
    return result


def invalid(x):
    raise ValueError(f"Non-finite number {x}")


def parse(data):
    return json.loads(data, object_pairs_hook=unique, parse_constant=invalid)


def same(a, b, label):
    need(json.dumps(a, sort_keys=True, allow_nan=False) == json.dumps(b, sort_keys=True, allow_nan=False), label)


def pins(parser):
    parser.add_argument("--server-sha", default=SERVER, help="Expected CPU server SHA-256")
    parser.add_argument("--command-sha", default=SCHEDULER, help="Expected SHA-256 of the candidate batch_prompts.py")
    parser.add_argument("--questions-sha", default=FIXTURE, help="Expected SHA-256 of questions.py")
    parser.add_argument("--local-sha", default=SHARED[LOCAL], help="Expected SHA-256 of the launcher local.py")


def metadata(m, raw, smoke, args):
    need(type(m) is str and m in MODELS and type(raw) is bool and type(smoke) is bool, "Model or request mode")
    for h in (args.command_sha, args.server_sha, args.questions_sha, args.local_sha):
        need(type(h) is str and re.fullmatch("[0-9a-f]{64}", h), "Expected a lowercase SHA-256")
    source = {**SHARED, LOCAL: args.local_sha, COMMAND: args.command_sha, QUESTIONS: args.questions_sha}
    filename, size, model_sha = MODELS[m]
    return dict(model=m, model_file=filename, model_bytes=size, model_sha256=model_sha, server_sha256=args.server_sha,
                source_sha256=source, stdin_sha256=STDIN, stdin_bytes=18721, documents_sha256=DOCS,
                workers=list(CPUS), threads=3, mask="0x15", weights="mapped", context=2048, slots=1,
                block=256, window=8, steps=STEPS, raw=raw, smoke=smoke, editions=list(EDITIONS),
                clock="none" if smoke else "perf_counter_ns")


def input_data(documents):
    encoded = json.dumps(documents, separators=(",", ":"), ensure_ascii=False).encode()
    need(digest(encoded) == DOCS and tuple(k for k, _ in documents) == NAMES, "Changed directory fixture")
    content = "".join(json.dumps(dict(id=k, prompt=p), ensure_ascii=False, separators=(",", ":")) + "\n"
                      for k, p in documents).encode("utf8")
    need(len(content) == 18721 and digest(content) == STDIN, "Changed stdin bytes")
    return content


def command(m, arm):
    need(arm in (BASE, WINDOW), "Invalid comparison arm")
    cmd = ["-BS", "-X", "utf8", COMMAND, m["model"], "--threads", "3", "--mask", "0x15",
           "--steps", "8", "--ctx", "2048", "--slots", "1", "--weights", "mapped", "--reuse-prefix"]
    if m["raw"]:
        cmd.append("--raw")
    if arm == WINDOW:
        cmd.extend(("--prefix-window", "8"))
    return cmd


def stdout(rows):
    need(type(rows) is list and len(rows) == len(NAMES), "Missing or extra output rows")
    for r, expected in zip(rows, NAMES, strict=True):
        need(type(r) is dict and tuple(r) == FIELDS and r["id"] == expected, "JSONL response fields or order")
        need(type(r["response"]) is str, f"Missing text for {expected}")
        n, count, stop = r["prompt_tokens"], r["generated_tokens"], r["stop"]
        need(type(n) is int and 256 < n <= 2048-STEPS-2, f"Unexpected prompt count for {expected}")
        need(type(count) is int and 1 <= count <= STEPS and stop in STOPS and
             (stop != "limit" or count == STEPS), f"Generation stop or count for {expected}")
    return "".join(json.dumps(r, allow_nan=False) + "\n" for r in rows).encode()


def answers(data):
    rows = [parse(line) for line in data.splitlines()]
    need(data == stdout(rows), "Unexpected JSONL whitespace or byte encoding")
    return rows


def order(m):
    return PAIRS[:1] if m["smoke"] else PAIRS


def launch(m, arm, i, data, elapsed, arrivals):
    return dict(pair=i, arm=arm, argv=command(m, arm), status=0, stderr_bytes=0, stdout_bytes=len(data),
                stdout_sha256=digest(data), elapsed_ns=elapsed, arrivals_ns=arrivals)


def statistics(launches, index=None):
    def ns(entry):
        return entry["elapsed_ns"] if index is None else entry["arrivals_ns"][index]
    x, y = ([ns(r) for r in launches if r["arm"] == key] for key in (BASE, WINDOW))
    ratios = [a/b for a, b in zip(x, y, strict=True)]
    return dict(input_s=median(x)/1e9, window_s=median(y)/1e9, paired=median(ratios),
                wins=sum(r > 1 for r in ratios), ratios=ratios,
                input_first=median((ratios[0], ratios[3])), window_first=median((ratios[1], ratios[2])),
                four_launch_ratios=[sum(x[i:i+2])/sum(y[i:i+2]) for i in (0, 2)],
                saved_s=median(a-b for a, b in zip(x, y, strict=True))/1e9)


def summarize(m, rows, launches):
    out = dict(prompt_tokens=sum(r["prompt_tokens"] for r in rows),
               generated_tokens=sum(r["generated_tokens"] for r in rows),
               stops={s: sum(r["stop"] == s for r in rows) for s in STOPS})
    if not m["smoke"]:
        out["whole"] = statistics(launches)
        out["cumulative"] = [statistics(launches, i) for i in range(len(NAMES))]
    return out


def verify(doc, args):
    need(type(doc) is dict and set(doc) == {"meta", "answers", "launches", "summary"}, "Report shape")
    m = doc["meta"]
    need(type(m) is dict, "No metadata")
    same(m, metadata(m.get("model"), m.get("raw"), m.get("smoke"), args), "Settings or identities differ")
    rows, launches = doc["answers"], doc["launches"]
    data = stdout(rows)
    need(type(launches) is list and len(launches) == 2*len(order(m)), "Wrong number of launches")
    for i, pair in enumerate(order(m)):
        for j, arm in enumerate(pair):
            item = launches[i*2+j]
            need(type(item) is dict, "Invalid launch")
            elapsed, arrivals = item.get("elapsed_ns"), item.get("arrivals_ns")
            if m["smoke"]:
                need(elapsed is None and arrivals is None, "Smoke records do not contain timings")
            else:
                need(type(elapsed) is int and 0 < elapsed < 2**63, "Invalid wall time")
                need(type(arrivals) is list and len(arrivals) == len(NAMES) and
                     all(type(t) is int and 0 < t <= elapsed for t in arrivals) and arrivals == sorted(arrivals),
                     "Missing, out-of-order or impossible response timestamps")
            same(item, launch(m, arm, i+1, data, elapsed, arrivals), "Mismatched command, order or output")
    summary = summarize(m, rows, launches)
    same(doc["summary"], summary, "Mismatched stop counts, clock data or paired arithmetic")
    return summary


def load(path, args):
    raw = Path(path).read_bytes()
    doc = parse(raw)
    verify(doc, args)
    return digest(raw), doc
