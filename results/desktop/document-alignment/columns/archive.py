"""Offline replay of the single-slot JSON column proposal traces. Python 3.11+."""
import argparse
from collections import deque
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median

HERE = Path(__file__).resolve().parent
FROZEN = "a724fc0363e0d732f56ea3b1973ae3f3a17ecd3cb70d3f521f16c487067c26e4"
MODELS = {
    "qwen3-0.6b": "9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031",
    "qwen2.5-1.5b": "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e",
}
PROOFS = {"12-proof-qwen3-0.6b", "24-proof-qwen3-0.6b", "12-proof-qwen2.5-1.5b"}
TIMING = "12-time-qwen3-0.6b"
REFERENCE = "12-proof-qwen3-0.6b"
FIELDS = ("Name", "City", "Team", "Desk")
ARMS = ("direct", "schema", "probe")
VOCAB = 151936
BATCH = dict(threads=3, mask="0x15", strict=False, min_tokens=2, expert_rows=0, expert_strip=0, matrix_rows=0)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(value):
    return sha(json.dumps(value, separators=(",", ":"), allow_nan=False).encode())


def equal(value, expected, message):
    def canonical(x):
        return json.dumps(x, sort_keys=True, allow_nan=False)
    check(canonical(value) == canonical(expected), message)


def load(blob):
    def unique(items):
        out = dict(items)
        check(len(out) == len(items), "Duplicate JSON key")
        return out
    def bad(value):
        raise ValueError("Non-finite JSON number")
    return json.loads(blob, object_pairs_hook=unique, parse_constant=bad)


def fixtures():
    rows = (HERE / "replay/staff.csv").read_text(encoding="utf-8").splitlines()
    check(len(rows) == 25 and rows[0].split(";") == list(FIELDS), "Fixture layout")
    def turn(text):
        return [dict(role="user", content=text)]
    schema = dict(type="array", items=dict(type="string"))
    cases = {}
    for size in (12, 24):
        doc = "\n".join(rows[:size+1])
        for col, field in enumerate(FIELDS):
            prompt = ("Use this reference document as data for my questions.\n\n"
                      f"<document>\n{doc}\n</document>\n\n"
                      f"Extract the {field} column from the semicolon-separated staff directory. "
                      "Return a JSON array of strings, one string per line. Skip the header. "
                      "Keep the spelling and order of all rows. Return only the JSON.")
            cases[f"{size}-{field}"] = turn(prompt), schema, [x.split(";")[col] for x in rows[1:size+1]]
    obj = dict(type="object", properties=dict(city=dict(type="string"), count=dict(type="integer")),
               required=["city", "count"], additionalProperties=False)
    cases["object"] = (turn("Extract the city and count as JSON with keys city and count. "
                            "There were 19 blue crates in Zürich. Return JSON only."), obj,
                       dict(city="Zürich", count=19))
    names = cases["24-Name"][2]
    cases["list"] = (turn("Turn this list into a JSON array of strings, one string per line. Preserve spelling "
                          "and order. Return only the JSON.\n\n" + "\n".join(names)), schema, names)
    cases["plain"] = turn("What is the capital of France? Reply with the city name only."), None, "Paris"
    return cases


def sources():
    raw = (HERE / "frozen.json").read_bytes()
    check(sha(raw) == FROZEN, "Frozen source and build manifest")
    pins = load(raw)
    for name, code in pins["files"].items():
        check(sha((HERE / name).read_bytes()) == code, f"Changed {name}")
    cfg = pins["config"]
    hashes = cfg["source_hashes"]
    for name in ("pilot.py", "staff.csv"):
        check(pins["files"]["replay/" + name] == hashes[name], "Frozen file mismatch")
    candidate = gzip.decompress((HERE / "replay/candidate.patch.gz").read_bytes())
    check(sha(candidate) == hashes["candidate.patch"], "Candidate patch differs from run")
    # Index metadata and function signatures can differ in the staged diff.
    # Compare the paths, hunk ranges, context and changed lines.
    def hunks(data):
        return [re.sub(rb"^(@@ .*? @@).*", rb"\1", line) for line in data.splitlines()
                if not line.startswith((b"diff --git ", b"index "))]
    equal_hunks = hunks(candidate) == hunks(gzip.decompress((HERE / "replay/release.patch.gz").read_bytes()))
    check(equal_hunks, "Staged diff differs from candidate")
    check((HERE / "receipts/base").read_text().startswith(cfg["candidate_base"]), "Build base")
    check((HERE / "receipts/binaries.sha256").read_text().split()[0] == cfg["server_sha256"], "Server receipt")
    check(digest(fixtures()) == cfg["tasks_sha256"], "Questions, schema or answer key changed")
    return cfg


def grade(name, row, expected):
    value = row["text"]
    if name == "plain":
        valid = re.sub(r"\s", "", value).casefold().rstrip(".") == "paris"
    else:
        try:
            parsed = load(value)
            valid = json.dumps(parsed, sort_keys=True) == json.dumps(expected, sort_keys=True)
        except ValueError:
            valid = False
    valid &= row["finish"] == "stop"
    strict = valid and (not isinstance(expected, list) or
                        sum('"' in line for line in value.splitlines()) == len(expected))
    equal([row["values_ok"], row["strict_ok"]], [valid, strict], "Incorrect grade")
    check(name != "plain" or strict, "Plain warm-up or reset failed")


def decision_trace(events, row, arm):
    """Resolve the exact prefix delivered from each full target graph."""
    t = row["timings"]
    prompt, produced = t["prompt_n"], t["predicted_n"]
    calls = offered = accepted = unused = 0
    ids, scores, widths, column = [], [], [], None

    def peek():
        return events[0] if events else ""

    def expect(text):
        check(events and events.popleft() == text, "Expected " + text)

    while events:
        emitted = len(ids)
        start = prompt - 1 + emitted
        hint = None
        if peek().startswith(("llmcpu row ", "llmcpu column ")):
            marker = events.popleft()
            check(arm != "direct" and emitted and row["case"] == "list", "Unexpected row event")
            if marker.startswith("llmcpu column "):
                m = re.fullmatch(r"llmcpu column probe ([1-9]\d*) candidate tokens", marker)
                check(m and column is None and arm == "probe" and "-" in row["name"] and
                      5 <= emitted <= 64, "Wrong column probe")
                hint = column = dict(emitted=emitted, candidate=int(m[1]), offered=0)
            else:
                check(re.fullmatch(r"llmcpu row (?:(?:forecast|probe) [1-9]\d* candidate tokens|tokens realigned)",
                                   marker), "Unexpected row format")
        source = peek().startswith("llmcpu schema source ")
        if source:
            line = events.popleft()
            check(row["case"] == "list" and line.replace("source", "draft") == peek(), "Source length")
        draft = 0
        if peek().startswith("llmcpu schema draft "):
            m = re.fullmatch(r"llmcpu schema draft ([1-9]|1[0-5])", events.popleft())
            check(m and emitted and arm != "direct" and row["name"] != "plain", "Invalid schema draft")
            draft = int(m[1])
        if source and hint:
            check(draft == min(hint["candidate"], 15), "Projection width")
            hint["offered"] = draft

        if not emitted:
            expect(f"llmcpu slots view 0 {prompt} 0 0 1 1 {prompt}")
            width = 1
        else:
            m = re.fullmatch(r"llmcpu slots view 0 (\d+) 0 (\d+) 0 (\d+) 0", events.popleft() if events else "")
            check(m and int(m[2]) == start and m[1] == m[3], "Target offset or graph shape")
            width = int(m[1])
            check(1 <= width <= draft + 1 and width >= min(draft + 1, 257 - emitted)
                  and (width > 1) == bool(draft), "Target width")
        if draft:
            expect(f"llmcpu verified batch {width}")
            widths.append(width)
            offered += width - 1
        graph = []
        for i in range(width):
            prefix = f"llmcpu slots scores 0 {start+i} {int(not emitted)} {VOCAB} "
            m = re.fullmatch(prefix + r"([0-9a-f]{64})", events.popleft() if events else "")
            check(m, "Target score missing or at wrong position")
            graph.append(m[1])
        while peek().startswith("llmcpu delivered "):
            m = re.fullmatch(r"llmcpu delivered (\d+)", events.popleft())
            check(m and int(m[1]) < VOCAB, "Invalid delivered ID")
            ids.append(int(m[1]))
        kept = len(ids) - emitted
        check(1 <= kept <= width, "Delivery exceeds target graph")
        scores.extend(graph[:kept])
        calls += 1
        accepted += kept - 1
        unused += width - kept
        if source and hint:
            hint["accepted"] = kept - 1
    check(len(ids) == produced and digest(ids) == row["output_sha256"], "Delivered digest")
    equal([widths, offered, accepted], [row["verified_batches"], t.get("draft_n", 0),
                                       t.get("draft_n_accepted", 0)], "Target counts")
    check(calls == produced - accepted and unused == offered - accepted, "Call or discard count")
    return dict(calls=calls, offered=offered, accepted=accepted, unused=unused,
                column=column, ids=ids, scores=scores)


def examine_run(run, model, arm, names, cases, previous=None):
    equal(run["batch"], BATCH, "Worker layout")
    check(run["arm"] == arm and any(k.endswith(" AVX-512 VNNI") for k in run["kernels"]),
          "Engine or kernel dispatch")
    labels = ["plain", *names, "plain"]
    equal([t["name"] for t in run["trials"]], labels, "Case order or omissions")
    stream = deque(run["events"])
    order = "llmcpu verification order 15"
    if arm != "direct":
        check(stream.popleft() == "llmcpu checked grammar head " + model, "Missing checked grammar head")
        check(stream.count(order) == 1, "Verification order")
        stream.remove(order)
    data = {}
    for label, row in zip(labels, run["trials"], strict=True):
        equal(row["case"], "list" if "-" in label else label, "Wrong case")
        t = row["timings"]
        n = t["predicted_n"]
        check(type(n) is int and 1 <= n <= 256 and
              (row["finish"] == "stop" or (row["finish"] == "length" and n == 256)), "Incomplete response")
        ids = row["prompt_ids"]
        check(t["cache_n"] == 0 and 0 < len(ids) == t["prompt_n"] <= 2048-256 and
              all(type(i) is int and 0 <= i < VOCAB for i in ids) and digest(ids) == row["input_sha256"],
              "Prompt cache, length or digest")
        wall = row["wall_s"]
        check(math.isfinite(wall) and 0 < row["ttft_s"] <= wall, "Invalid wall interval")
        grade(label, row, cases[label][2])
        events, count = [], 0
        while count < n:
            check(stream, "Incomplete delivery trace")
            line = stream.popleft()
            events.append(line)
            count += line.startswith("llmcpu delivered ")
        compact = [s for s in events if not s.startswith("llmcpu slots ")]
        evidence = dict(trace=compact, **{k: row[k] for k in ("prompt_ids", "output_sha256", "finish",
                         "text", "verified_batches", "values_ok", "strict_ok")},
                        offered=t.get("draft_n", 0), accepted=t.get("draft_n_accepted", 0))
        if previous is None:
            decision = decision_trace(deque(events), row, arm)
        else:
            check(events == compact, "Timed phase included score tracing")
            equal(evidence, previous[label]["evidence"], "Timed request differs from proof")
            decision = None
        if label in data:
            equal([evidence, decision], [data[label]["evidence"], data[label]["decision"]], "Plain reset changed")
        data[label] = dict(evidence=evidence, decision=decision, wall=wall)
    check(not stream, "Trace after last request")
    return data


def proof(doc, model, size):
    check(doc["phase"] == "proof" and set(doc["runs"]) == set(ARMS), "Proof arms")
    cases = fixtures()
    names = ["object", "list", *(f"{size}-{field}" for field in FIELDS)]
    observed = {a: examine_run(doc["runs"][a], model, a, names, cases) for a in ARMS}
    checked, reports = {}, {}
    for name, ref in observed["direct"].items():
        for arm in ("schema", "probe"):
            item = observed[arm][name]
            for key in ("prompt_ids", "text", "finish"):
                equal(item["evidence"][key], ref["evidence"][key], f"{name} changed {key}")
            for key in ("ids", "scores"):
                equal(item["decision"][key], ref["decision"][key], f"{name} changed {key}")
        if "-" not in name:
            equal(observed["schema"][name]["evidence"], observed["probe"][name]["evidence"],
                  "Control choices changed")
        direct, base, probe = (observed[a][name]["decision"] for a in ARMS)
        evidence = ref["evidence"]
        count = len(direct["ids"])
        checked[name] = dict(ids=count, fp32_per_arm=count * VOCAB, values_ok=evidence["values_ok"],
                             strict_ok=evidence["strict_ok"], probe=probe["column"],
                             schema_accepted=base["accepted"], probe_accepted=probe["accepted"])
        if "-" in name:
            reports[name] = dict(**checked[name], direct_calls=direct["calls"], schema_calls=base["calls"],
                                 probe_calls=probe["calls"], saved=base["calls"]-probe["calls"],
                                 schema_unused=base["unused"], probe_unused=probe["unused"],
                                 output_sha256=digest(direct["ids"]), score_rows_sha256=digest(direct["scores"]))
    equal(doc["checked"], checked, "Proof summary disagrees with evidence")
    return observed, reports


def timing(doc, proof_doc, proof_hash):
    model = "qwen3-0.6b"
    previous, reports = proof(proof_doc, model, "12")
    check(any(r["values_ok"] and (r["probe"] or {}).get("accepted") for r in reports.values()),
          "No accepted column trial on an exact array")
    equal(doc["proof_checks"], proof_doc["checked"], "Timing proof claims")
    check(doc["phase"] == "timing" and doc["proof_sha256"] == proof_hash and
          doc["rounds"] == len(doc["pairs"]) == 4, "Timing proof or rounds")
    names = ["12-" + f for f in FIELDS]
    pairs = []
    for i, pair in enumerate(doc["pairs"]):
        order = ["schema", "probe"]
        start = i // 2
        tasks = names[start:] + names[:start]
        if i % 2:
            order.reverse()
            tasks.reverse()
        equal([pair["round"], pair["order"], pair["cases"], list(pair["runs"])],
              [i+1, order, tasks, order], "Unbalanced timing order")
        pairs.append({a: examine_run(pair["runs"][a], model, a, tasks, fixtures(), previous[a])
                      for a in order})

    def stats(keys):
        if not keys:
            return None
        initial, probe = ([sum(pair[a][key]["wall"] for key in pair[a] if key in keys)
                           for pair in pairs] for a in ("schema", "probe"))
        ratios = [x / y for x, y in zip(initial, probe, strict=True)]
        return dict(cases=keys, schema_median_s=median(initial), probe_median_s=median(probe),
                    paired_ratios=ratios, median_ratio=median(ratios), faster_pairs=sum(x > 1 for x in ratios))
    summary = {grade: stats([k for k in names if reports[k][grade]]) for grade in ("strict_ok", "values_ok")}
    summary["per_case"] = {k: stats([k]) if reports[k]["values_ok"] else None for k in names}
    # Python 3.12 changed floating summation. Allow only rounding noise
    # in the JSON float fields. The case sets and win counts stay exact.
    def compare(value, target):
        if type(target) is float:
            check(type(value) is float and math.isclose(value, target, rel_tol=1e-13), "Timing ratio")
        elif type(target) is dict:
            check(value.keys() == target.keys(), "Summary keys")
            for k in target:
                compare(value[k], target[k])
        elif type(target) is list:
            for v, t in zip(value, target, strict=True):
                compare(v, t)
        else:
            equal(value, target, "Timing summary or denominator")
    compare(doc["summary"], summary)
    return dict(**summary, all_tasks=stats(names))


def records(partial=False):
    cfg = sources()
    manifest = load((HERE / "records.json").read_bytes())
    wanted = PROOFS | {TIMING}
    check(set(manifest) <= wanted and REFERENCE in manifest, "Unrecognized records or missing reference")
    check(partial or set(manifest) == wanted, "Incomplete archive. Use --partial to inspect an unfinished run.")
    actual = {p.name for p in (HERE / "raw").iterdir()}
    equal(sorted(actual), sorted(name+ext for name in manifest for ext in (".json.gz", ".log")), "Unpaired files")
    docs, hashes, result = {}, {}, {}
    for name in sorted(manifest):
        size, phase, model = name.split("-", 2)
        zipped = (HERE / "raw" / (name+".json.gz")).read_bytes()
        raw = gzip.decompress(zipped)
        log = (HERE / "raw" / (name+".log")).read_bytes()
        equal(manifest[name], dict(raw=sha(raw), gzip=sha(zipped), log=sha(log)), "File digest " + name)
        doc = docs[name] = load(raw)
        hashes[name] = sha(raw)
        equal(doc["config"], dict(cfg, rows=size, model=model, model_sha256=MODELS[model]), "Metadata " + name)
        header, separator, summary = log.partition(b"{")
        equal(load(separator + summary), doc["checked" if phase == "proof" else "summary"], "Run transcript")
        if phase == "proof":
            equal(header.decode().splitlines(), [f"checking {model} {arm}" for arm in ARMS], "Proof commands")
            _, result[name] = proof(doc, model, size)
        else:
            expected = [f"timing {p['round']}/4 {a} {' '.join(p['cases'])}"
                        for p in doc["pairs"] for a in p["order"]]
            equal(header.decode().splitlines(), expected, "Timing transcript order")
    if TIMING in docs:
        result[TIMING] = timing(docs[TIMING], docs[REFERENCE], hashes[REFERENCE])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true", help="Inspect the available subset of the four records")
    parser.add_argument("--json", action="store_true", help="Print the full reconstructed summary")
    args = parser.parse_args()
    data = records(args.partial)
    if args.json:
        print(json.dumps(data, indent=2))
        return
    for name, rows in data.items():
        print(name)
        if name == TIMING:
            for key in ("strict_ok", "values_ok", "all_tasks"):
                print(" ", key, f"{rows[key]['median_ratio']:.3f}x" if rows[key] else "no qualifying cases")
            continue
        for key, row in rows.items():
            print(f"  {key}  {row['ids']} IDs  {row['schema_calls']} -> {row['probe_calls']} calls"
                  f"  values {row['values_ok']}  strict {row['strict_ok']}")
        print("  total", sum(r["saved"] for r in rows.values()), "calls saved,",
              sum(r["fp32_per_arm"] for r in rows.values()), "matched FP32 values per arm")
    print(f"Verified {len(data)}/4 records. Answer correctness is reported separately.")


if __name__ == "__main__":
    main()
