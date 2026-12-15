"""Verify GPT-OSS SWA gates without importing the launcher or opening any model."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
FIXTURE = Path("results/desktop/document-alignment/staff.csv")
SOURCES = Path("results/desktop/batching/prefix-blocks/release/sources.json")
SOURCE_PIN = "f5c6e8fad8a9eefe9be6488df08275e4d872f6d4a3855de9e871e3632edf35f7"
STAFF = "b67edd9570c129e62f84cdf768481b226336f989af3480b6260e1a86e4b8552c"
SERVER = "4036aa5673063e219f3009078734743bbe1311316bf909912eb20150900e815b"
SERVER_BYTES = 20_607_920
MODEL = "27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901"
BYTES = 12_109_566_624
WIDTH = 201_088
ARMS = ("original", "full", "reuse")
NAMES = ("Amina", "Bruno", "Clara")
FLAGS = """--offline --no-mmproj --no-webui --host 127.0.0.1 --port PORT --parallel 1
-c 2048 -t 3 -tb 3 --fit off --no-context-shift --reasoning off --no-cache-prompt
--ubatch-size 256 --batch-size 2048 --ctx-checkpoints 0 --cache-ram 0 -ngl 0 --device none
--cpu-mask 0x15 --cpu-mask-batch 0x15 --load-mode mmap --no-repack --no-warmup
--slots --no-kv-unified -lv 4 --no-log-prefix --no-log-timestamps""".split()
CONTROLS = {"LLMCPU_" + k: v for k, v in dict(
    TEST_SLOT_LOGITS="1", TEST_IDS="1", AVX512="1", VNNI="1", GREEDY="1", TRACE="1", DEMAND="1",
    STOCK="0", BATCH_MIN="2", ROUTE_ROWS="0", MATRIX_ROWS="0", ROUTE_SLAB="0", INDEPENDENT="kv").items()}
CONFIG = dict(weights="mapped", ubatch=256, checkpoints_disabled=True,
              batch=dict(threads=3, mask="0x15", strict=False, min_tokens=2, expert_rows=0, expert_strip=0, matrix_rows=0))
SLOT = dict(n_ctx=2048, is_processing=False, speculative=False)
OPS = {"llmcpu greedy AVX2", "llmcpu gpt-oss partial rollback, no probe",
       "llmcpu MXFP4 rows AVX-512 VNNI", "llmcpu Q8_0 rows AVX-512 VNNI"}


def need(value, why):
    if not value:
        raise ValueError(why)


def parse(raw):
    def unique(pairs):
        d = dict(pairs)
        need(len(pairs) == len(d), "Duplicate JSON key")
        return d

    def invalid(v):
        raise ValueError("Invalid JSON value " + v)

    return json.loads(raw.decode("utf-8"), object_pairs_hook=unique, parse_constant=invalid)


def digest(item):
    return sha256(json.dumps(item, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def equal(actual, expected, why):
    need(digest(actual) == digest(expected), why)


def keys(data, fields):
    need(type(data) is dict and set(data) == set(fields.split()), "Expected fields " + fields)


def tools():
    return {name: sha256((HERE / name).read_bytes()).hexdigest() for name in ("run.py", "audit.py")}


def check_sources(repo):
    sources = (repo / SOURCES).read_bytes()
    need(sha256(sources).hexdigest() == SOURCE_PIN, "Changed upstream release manifest")
    doc = parse(sources)
    need(doc["server_sha256"] == SERVER and doc["fixture_sha256"] == STAFF, "Wrong release")
    pins = dict(doc["helper_sha256"])
    pins["scripts/local.py"] = doc["source_edits"]["scripts/local.py"]["after"]
    pins[str(FIXTURE)] = STAFF
    for name, expected in pins.items():
        need(sha256((repo / name).read_bytes()).hexdigest() == expected, "Changed source " + name)


def metadata(m):
    need(m["mode"] in ("quick", "long") and type(m["steps"]) is int and m["steps"] in (4, 8, 16), "Mode or steps")
    expected = dict(mode=m["mode"], steps=m["steps"], boundary={"quick": 256, "long": 768}[m["mode"]],
                    workers=[0, 2, 4], model="gpt-oss-20b-MXFP4.gguf", model_sha256=MODEL, model_bytes=BYTES,
                    server_sha256=SERVER, server_bytes=SERVER_BYTES, source_pin=SOURCE_PIN, staff_sha256=STAFF,
                    tools=tools())
    equal(m, expected, "Capture mode, workers or source identity")


def valid_token(t):
    return type(t) is int and 0 <= t < WIDTH


def inputs(table, staff, boundary):
    raw = staff.read_bytes()
    need(sha256(raw).hexdigest() == STAFF, "Wrong fictional directory")
    header, *people = raw.decode().splitlines()
    people = [r.replace(";", " " + direction + ";", 1)
              for direction in ("East", "West", "North") for r in people]
    text = "Use the following fictional directory. Answer with one field.\n" + header + "\n" + "\n".join(people) + "\n"
    queries = [f"{field} for {name} East?\nAnswer" for name, field in zip(NAMES, ("City", "Desk", "Team"))]
    vocab, groups = {}, []
    for group, expected in zip(table, [text, "\n", *queries], strict=True):
        ids = []
        for entry in group:
            keys(entry, "id piece")
            t, p = entry["id"], entry["piece"]
            need(valid_token(t) and p and (type(p) is str or
                 (type(p) is list and all(type(n) is int and 0 <= n < 256 for n in p))), "Token piece")
            b = p.encode() if type(p) is str else bytes(p)
            need(vocab.setdefault(t, b) == b, "Inconsistent rendered token")
            ids.append(t)
        need(b"".join(vocab[n] for n in ids) == expected.encode(), "Source differs from the public fixture")
        groups.append(ids)
    document, pad, *suffixes = groups
    need(len(pad) == 1 and len(document) > boundary and len({q[0] for q in suffixes}) == 3, "Ambiguous cut")
    prefix = document[:boundary]
    while prefix and not vocab[prefix[-1]].endswith(b"\n"):
        prefix.pop()
    need(len(prefix) > boundary - 40, "Incomplete document row")
    prefix += pad * (boundary - len(prefix))
    return [prefix + suffix for suffix in suffixes]


def check_setup(launch, arm):
    keys(launch, "arm flags controls slots config affinity setup events tokenization_sha256 rows")
    full = arm != "original"
    need(launch["arm"] == arm, "Launch order")
    equal(launch["flags"], FLAGS + (["--swa-full"] if full else []), arm + " flags")
    equal(launch["controls"], CONTROLS, arm + " controls")
    equal(launch["slots"], [SLOT], arm + " slot")
    equal(launch["config"], CONFIG, arm + " pool or cache")
    masks = launch["affinity"]
    need(masks and all(m and all(type(n) is int for n in m) and m == sorted(set(m)) for m in masks)
         and set().union(*masks) == {0, 2, 4}, arm + " live worker masks")
    raw = launch["setup"]
    settings = dict(arch="gpt-oss", n_swa="128", n_ctx="2048", n_ctx_seq="2048", n_seq_max="1",
                    n_batch="2048", n_ubatch="256", kv_unified="false")
    for key, value in settings.items():
        got = [s.split(": ")[-1] for s in raw if s.split(": ")[-1].startswith(key + " = ")]
        need(got and set(got) == {key + " = " + value}, (arm, key, got))
    need(sum("using full-size SWA cache" in s for s in raw) == int(full), arm + " SWA mode")
    sizes = [2048, 2048 if full else 512]
    creation = [s.partition("creating ")[2] for s in raw if "creating " in s and "SWA KV cache" in s]
    equal(creation, [f"{kind} KV cache, size = {size} cells"
                     for kind, size in zip(("non-SWA", "SWA"), sizes)], arm + " cache allocations")
    storage = [s[s.index("size = "):] for s in raw if " layers," in s and "seqs), K (" in s]
    observed = []
    for s in storage:
        match = re.fullmatch(r"size = ([0-9.]+) MiB \( *([0-9]+) cells, 12 layers, 1/1 seqs\), "
                             r"K \(f16\): ([0-9.]+) MiB, V \(f16\): ([0-9.]+) MiB", s)
        need(match, (arm, "Unexpected KV type or dimensions", s))
        mib, cells, k, v = map(float, match.groups())
        need(k == v == cells * 12 * 512 * 2 / 2**20 and mib == k + v, arm + " KV sizes")
        observed.append(cells)
    need(observed == sizes, (arm, "Missing FP16 cache sizes", observed))
    events = launch["events"]
    need(OPS.issubset(events), (arm, "Missing dispatch", sorted(OPS.difference(events))))
    need(any("CPU_Mapped model buffer size" in s for s in events), arm + " missing mapping")
    reject = ("CPU_REPACK", "using device CUDA", "llmcpu prefix blocks ", "llmcpu MXFP4 x8",
              "llmcpu verification ", "llmcpu requested MXFP4 strip", "llmcpu slots policy")
    need(not any(s for s in events if any(k in s for k in reject) or re.search(r"offloaded [1-9]", s)),
         arm + " unexpected backend or policy")


def read_row(row, ids, use, steps):
    keys(row, "payload stream final settings counts text_sha256")
    n = len(ids)
    equal(row["payload"], dict(prompt=ids, cache_prompt=use, temperature=0, ignore_eos=True, seed=1, id_slot=0,
                               return_tokens=True, n_predict=steps), "Request fields")
    temp = row["settings"]["temperature"]
    need(type(temp) in (int, float) and temp == 0, "Greedy temperature")
    equal(row["settings"], dict(temperature=temp, seed=1, n_predict=steps, stream=True,
                                backend_sampling=False, n_probs=0, ignore_eos=True), "Response settings")
    equal(row["final"], dict(truncated=False, stop_type="limit", stopping_word="", tokens_predicted=steps,
                             tokens_evaluated=n, tokens_cached=n + steps - 1), "Finish or cache state")
    c = row["counts"]
    keys(c, "prompt_n cache_n predicted_n")
    cache = c["cache_n"]
    need(type(cache) is int and 0 <= cache < n and (use or cache == 0), "Unexpected cache")
    equal(c, dict(prompt_n=n - cache, cache_n=cache, predicted_n=steps), "Prompt accounting")
    delivered, text = [], ""
    for j, part in enumerate(row["stream"]):
        keys(part, "index id_slot stop tokens content")
        final = j == len(row["stream"]) - 1
        need(type(part["index"]) is int and part["index"] == 0 and type(part["id_slot"]) is int and
             part["id_slot"] in (-1, 0) and part["stop"] is final and (not final or part["id_slot"] == 0),
             "Stream order or slot")
        tokens = part["tokens"]
        need(type(tokens) is list and len(tokens) <= 1 and all(map(valid_token, tokens)), "Streaming tokens")
        delivered += tokens
        text += part["content"]
    need(len(delivered) == steps and sha256(text.encode()).hexdigest() == row["text_sha256"], "Text or token count")
    return dict(cache=cache, tokens=delivered, text=text, scores=[])


def trace(launch, ids, meta):
    arm = launch["arm"]
    check_setup(launch, arm)
    events = [s for s in launch["events"] if s.startswith(("llmcpu slots ", "llmcpu delivered "))]
    steps = meta["steps"]
    need(len(events) == len(ids) * steps * 3, (arm, "Execution trace length", len(events)))
    rows = []
    for i, (row, prompt) in enumerate(zip(launch["rows"], ids, strict=True)):
        use = arm == "reuse" and i > 0
        record = read_row(row, prompt, use, steps)
        n, cache = len(prompt), record["cache"]
        need(not use or cache <= meta["boundary"], "Cache crossed the exact shared prefix")
        for j, token in enumerate(record["tokens"]):
            k = (i * steps + j) * 3
            view, score, delivered = events[k:k+3]
            pos = n - 1 + j
            pp = int(not j)
            start, count = (cache, n - cache) if pp else (pos, 1)
            need(view == f"llmcpu slots view 0 {count} 0 {start} {pp} 1 {count * pp}", (arm, i, j, view))
            m = re.fullmatch(fr"llmcpu slots scores 0 {pos} {pp} {WIDTH} ([0-9a-f]{{64}})", score)
            need(m and delivered == f"llmcpu delivered {token}", (arm, i, j, score, delivered))
            record["scores"].append(m.group(1))
        rows.append(record)
    return rows


def compare(left, right):
    differences = []
    for name, a, b in zip(NAMES, left, right, strict=True):
        changed_ids = [j for j, t in enumerate(a["tokens"]) if t != b["tokens"][j]]
        changed_scores = [j for j, h in enumerate(a["scores"]) if h != b["scores"][j]]
        changed_text = a["text"] != b["text"]
        if changed_ids or changed_scores or changed_text:
            same = [j for j in changed_scores if not changed_ids or j <= changed_ids[0]]
            differences.append(dict(question=name, changed_scores=changed_scores, same_history=same,
                                    changed_ids=changed_ids, changed_text=changed_text))
    return differences


def evaluate(report, staff):
    m = report["meta"]
    metadata(m)
    prompts = inputs(report["tokenization"], staff, m["boundary"])
    arms = {}
    for name, launch in zip(ARMS, report["launches"], strict=True):
        need(launch["tokenization_sha256"] == digest(report["tokenization"]), name + " tokenization")
        arms[name] = trace(launch, prompts, m)
    caches = [r["cache"] for r in arms["reuse"]]
    # Check both the measured common prefix and the last complete nonterminal
    # block. A final generated ID never entered the cache.
    expected = [0]
    for j in range(1, len(prompts)):
        previous = prompts[j - 1] + arms["reuse"][j - 1]["tokens"][:-1]
        current = prompts[j]
        common = next(i for i, (x, y) in enumerate(zip(previous, current)) if x != y)
        cut = min(common, len(prompts[j - 1]) - 1, len(current) - 1) // 256 * 256
        need(cut == common == m["boundary"], "The fixture did not isolate exact alignment")
        expected.append(cut)
    delta = {f"{a}_vs_{b}": compare(arms[a], arms[b]) for a, b in
             (("original", "full"), ("full", "reuse"), ("original", "reuse"))}
    return dict(passed=caches == expected and not any(delta.values()), mode=m["mode"], cache_n=caches,
                expected_cache_n=expected, lengths=[len(p) for p in prompts],
                scores_per_arm=len(prompts) * m["steps"] * WIDTH, differences=delta)


def check_file(path, staff, review=False):
    try:
        raw = path.read_bytes()
        report = parse(raw)
        need("invalid" not in report, report.get("invalid"))
        keys(report, "meta tokenization launches result")
        result = evaluate(report, staff)
        equal(result, report["result"], "Changed comparison result")
    except (ValueError, TypeError, KeyError, IndexError, OSError, StopIteration, AttributeError) as exc:
        print("INVALID", path, str(exc), file=sys.stderr)
        return 2
    print("PASS" if result["passed"] else "REJECT", path, sha256(raw).hexdigest(), json.dumps(result, sort_keys=True))
    return 0 if result["passed"] or review else 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reports", type=Path, nargs="+")
    p.add_argument("--fixture", type=Path, default=FIXTURE)
    p.add_argument("--review", action="store_true", help="Allow complete negative results. Invalid evidence still fails.")
    args = p.parse_args()
    return max(check_file(path, args.fixture, args.review) for path in args.reports)


if __name__ == "__main__":
    sys.exit(main())
