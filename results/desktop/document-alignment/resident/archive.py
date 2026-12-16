"""Verify resident schema records and reproduce the human-readable result tables."""
import argparse
import gzip
import importlib.util
import json
import math
from pathlib import Path
import re
from statistics import median
import sys

from provenance import HERE, DRIVER, SERVER, need, provenance, read, sha

FIRST = "resident84-12-proof"
TIMER = "resident84-12-time-fresh"
MINIMUM = {FIRST, TIMER}
LABEL = re.compile(r"resident84-(12|24|inventory|controls)-(proof|time)(?:-[a-z0-9]+)*")
INITIAL = {
    FIRST: "e7dcbb2fb9a2945ec41a6a0d26d557bf3f226289587a9f894ed6a102f2f997dd",
    TIMER: "8097586d2388d7c71fd3718ebce2f57cb9033f1ecf8fef64aca2e6c4b2144489",
}


def protocol():
    # Verify the original checker bytes before importing that checker. The
    # launch module is preserved for reproduction but never imported here.
    material, _ = provenance()
    spec = importlib.util.spec_from_file_location("frozen_resident_protocol", DRIVER/"protocol.py")
    p = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(p)
    need(set(material) == set(p.MATERIAL), "Driver file set")
    return p, {k:sha(data) for k,data in material.items()}


def metadata(p, files, doc, key):
    cfg = doc["config"]
    match = LABEL.fullmatch(key)
    need(match and cfg["profile"] == match[1] and
         doc["phase"] == ("proof" if match[2] == "proof" else "timing"), "Record label or phase")
    profile, draft, square, avx2 = (cfg[k] for k in ("profile","draft","square","avx2"))
    need(type(square) is bool and type(avx2) is bool and draft in ("schema","probe","both") and
         not (square and profile == "controls"), "Invalid proof options")
    parts = set(key.split("-"))
    need(("avx2" in parts) == avx2 and ("square" not in parts or square) and
         ("both" not in parts or draft == "both"), "Dispatch or schedule label")
    if doc["phase"] == "timing":
        need(doc["draft"] in ("probe","schema") and doc["baseline"] in ("fresh","blocks") and
             not ({"fresh","blocks"} & parts - {doc["baseline"]}), "Timing baseline")
    need(doc["verified"] is True, "Failed proof or timing")
    expected = dict(protocol=1, bundle_tree=p.BUNDLE, server_sha256=SERVER, model=p.ALIAS, model_sha256=p.MODEL_HASH,
                    recipe=files, profile=profile, fixture_sha256=p.digest(p.fixtures(profile)), square=square,
                    draft=draft, avx2=avx2, cpus=[0,2,4], context=2048, batch_size=2048, proposal_limit=15,
                    weights="mapped", temperature=0, queues=p.queues(profile, square))
    p.equal(cfg, expected, "Build, input, sampler or schedule differs")
    return cfg


def console(doc, checksum):
    """Recreate every console line, including per-request grades and the final gzip hash."""
    lines = []
    def rows(arm, run):
        data = [(r["name"], r["timings"]["cache_n"], r["timings"]["predicted_n"], r["grade"]["values_ok"])
                for r in run["trials"][1:-1]]
        lines.append(arm + " " + " ".join(map(str, data)))
    if doc["phase"] == "proof":
        for arm, run in doc["runs"].items():
            rows(arm, run)
        for arm, summary in doc["summary"].items():
            metrics = {k:v for k,v in summary.items() if k != "checks"}
            lines.append(arm + " " + json.dumps(metrics, sort_keys=True))
    else:
        for pair in doc["pairs"]:
            for arm, run in pair["runs"].items():
                lines.append(f"pair {pair['round']}/{doc['rounds']}")
                rows(arm, run)
        lines.append(json.dumps(doc["summary"], sort_keys=True))
    return ("\n".join([*lines, "PASS " + checksum]) + "\n").encode()


def same_metrics(actual, expected):
    # Python versions differ in how they accumulate the four clocks.
    # Permit rounding noise in floats only. Raw files are always hashed.
    if type(expected) is float:
        need(type(actual) is float and math.isclose(actual, expected, rel_tol=1e-13), "Timing arithmetic")
    elif type(expected) is dict:
        need(type(actual) is dict and actual.keys() == expected.keys(), "Timing summary fields")
        for key, value in expected.items():
            same_metrics(actual[key], value)
    elif type(expected) is list:
        need(type(actual) is list and len(actual) == len(expected), "Timing array length")
        for x,y in zip(actual, expected, strict=True):
            same_metrics(x,y)
    else:
        need(type(actual) is type(expected) and actual == expected, "Timing outcome")


def check_timing(p, cfg, doc, prerequisite, digest):
    need(doc["proof_sha256"] == digest and cfg == prerequisite["config"], "Proof dependency")
    prior, checked = p.proof_reference(prerequisite, cfg)
    # Check the proof association and order before consuming clocks.
    calculated = p.time_summary(cfg, prior, checked, doc)
    same_metrics(doc["summary"], calculated)
    # Independently total the treatment and control intervals. Include
    # every request in queue time and exclude warm-up, reset and setup.
    baseline, candidate = (x+"-"+doc["draft"] for x in (doc["baseline"],"partial"))
    intervals = []
    for i, pair in enumerate(doc["pairs"]):
        want = [baseline, candidate] if i % 4 in (0,3) else [candidate, baseline]
        need(pair["order"] == want and list(pair["runs"]) == want, "Pair order")
        need(pair["cases"] == cfg["queues"][i % len(cfg["queues"])], "Wrong queue")
        values = []
        for arm in (baseline, candidate):
            run = pair["runs"][arm]
            rows = run["trials"][1:-1]
            need(all(0 < r["ttft_s"] <= r["wall_s"] for r in rows), "Request clocks")
            need(0 < run["setup_s"] < 360, "Invalid setup time")
            values.append([sum(r["wall_s"] for r in rows), rows[0]["wall_s"],
                           sum(r["wall_s"] for r in rows[1:]), run["setup_s"]])
        intervals.append(values)
    same_metrics(calculated["queue"]["sums_s"], [[x[0], y[0]] for x,y in intervals])
    return intervals


def validate(p, files, key, blob, transcript, previous):
    obj = gzip.decompress(blob)
    doc = read(obj)
    cfg = metadata(p, files, doc, key)
    code = sha(blob)
    need(transcript == console(doc, code), "Console differs from data for " + key)
    if key in INITIAL:
        need(code == INITIAL[key], "Initial capture hash changed")
    if doc["phase"] == "proof":
        _, summary = p.proof_reference(doc, cfg)
        detail = dict(proof=None, arms=list(summary))
    else:
        match = [(tag, x) for tag, x in previous.items() if x["entry"]["gzip_sha256"] == doc["proof_sha256"]
                 and x["doc"]["phase"] == "proof"]
        need(len(match) == 1, "Missing or ambiguous prerequisite for " + key)
        tag, proof = match[0]
        intervals = check_timing(p, cfg, doc, proof["doc"], proof["entry"]["gzip_sha256"])
        detail = dict(proof=tag, drafter=doc["draft"], baseline=doc["baseline"], rounds=doc["rounds"])
    entry = dict(name=key, phase=doc["phase"], profile=cfg["profile"], square=cfg["square"],
                 avx2=cfg["avx2"], draft=cfg["draft"], gzip_sha256=code, json_sha256=sha(obj),
                 console_sha256=sha(transcript), **detail)
    return dict(entry=entry, doc=doc, intervals=None if doc["phase"] == "proof" else intervals)


def captured(data):
    p, files = protocol()
    need(MINIMUM <= set(data), "The first proof and matched timing must stay together")
    output = {}
    seen = set()
    for key in sorted(data, key=lambda k: ("-time" in k, k)):
        blob, transcript = data[key]
        record = validate(p, files, key, blob, transcript, output)
        code = record["entry"]["json_sha256"]
        need(code not in seen, "Duplicate capture under another name")
        seen.add(code)
        output[key] = record
    return output


def folder(path):
    result = {}
    for file in sorted(path.iterdir()):
        need(file.is_file() and not file.is_symlink(), "Only regular raw records")
        key = file.name.removesuffix(".log").removesuffix(".json.gz")
        need(LABEL.fullmatch(key), "Unexpected capture file " + file.name)
        result[key] = None
    for key in result:
        result[key] = tuple((path/(key + suffix)).read_bytes() for suffix in (".json.gz", ".log"))
    need(len(list(path.iterdir())) == 2*len(result), "Report and transcript count")
    return result


def link(name):
    return f"[{name}](raw/{name}.json.gz) · [Console](raw/{name}.log)"


def timing_rows(value):
    doc = value["doc"]
    fields = ("queue","ordered_values","instruction","sum_ttft")
    labels = ("All requests", "Correct values", "Fully compliant", "Sum of first-output times")
    for index, (field, label) in enumerate(zip(fields, labels, strict=True)):
        stats = doc["summary"][field]
        if stats is None:
            yield f"| {label} | — | — | — | — |"
            continue
        left, right = zip(*stats["sums_s"], strict=True)
        ratio = stats["ratio"]
        wins, pairs = stats["faster_pairs"], len(left)
        yield (f"| {label} | {median(left):.3f} | {median(right):.3f} | {ratio:.3f}× | {wins}/{pairs} |")


def summary(records):
    lines = ["# Warm structured requests on Qwen3 0.6B Q8_0", "",
             "All runs used three CPU workers, mapped weights and one slot. Warm-up and reset are "
             "checked separately. Each link opens a gzip-compressed JSON record or its console transcript.", "",
             "## Wall time", "",
             "Medians are in seconds. Each ratio is the median of the within-pair ratios of control to partial. "
             "Both arms use the same schema drafter. Queue times sum the four streamed requests, "
             "including the first full prompt. The first-output row sums the four times to first chunk. "
             "Setup is excluded. A dash means the correctness filter yielded no eligible comparison.", ""]
    for key, record in records.items():
        doc = record["doc"]
        if doc["phase"] != "timing":
            continue
        title = "Fresh" if doc["baseline"] == "fresh" else "Whole blocks"
        proof = record["entry"]["proof"]
        lines += ["### " + link(key), "", f"Uses the [{proof} proof](raw/{proof}.json.gz).", "",
                  f"| Requests | {title} | Partial | Paired speedup | Faster pairs |",
                  "|---|---:|---:|---:|---:|", *timing_rows(record), "",
                  "| Pair | First arm | First question, control | First question, partial | "
                  "Remaining questions, control | Remaining questions, partial |",
                  "|---|---|---:|---:|---:|---:|"]
        for pair, (x,y) in zip(doc["pairs"], record["intervals"], strict=True):
            lines.append(f"| {pair['round']} | {pair['order'][0]} | {x[1]:.3f} | {y[1]:.3f} | "
                         f"{x[2]:.3f} | {y[2]:.3f} |")
        lines.append("")
    lines += ["## Decision checks", "",
              "These runs hash every scored position. Counts are totals for each arm, including any wrong "
              "answers. A call means one server batch that produced at least one delivered ID. "
              "The final prompt evaluation counts as a call. Discarded positions are scored beyond "
              "the last accepted prefix. Column trials are included in the overall draft acceptance totals.", "",
              "Every square runs each cached policy in four question orders with a fresh first question per group. "
              "Its uncached reference runs one order. Compare totals only across equal request counts. "
              "The controls include internal plain requests, repeated questions and an intentional length cap.", ""]
    for key, record in records.items():
        doc = record["doc"]
        if doc["phase"] != "proof":
            continue
        lines += ["### " + link(key), "",
                  "| Arm | Requests | Evaluated / full prompt IDs | Target calls | Output IDs | "
                  "Matched FP32 values | Accepted / offered | Discarded | Correct values | Fully compliant |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for arm, r in doc["summary"].items():
            lines.append(f"| {arm} | {r['requests']} | {r['evaluated']:,} / {r['full']:,} | "
                         f"{r['calls']:,} | {r['generated']:,} | {r['committed_fp32']:,} | "
                         f"{r['accepted']} / {r['offered']} | {r['unused']} | {r['values_ok']} | {r['strict_ok']} |")
        lines += ["", "The first partial-reuse group follows. The direct reference and both "
                  "reuse policies must agree on all answers and grades.", "",
                  "| Request | Reused | Prompt IDs left | Target calls | "
                  "Early column IDs accepted / offered | Correct values | Fully compliant |",
                  "|---|---:|---:|---:|---:|---|---|"]
        decision = doc["summary"].get("partial-probe", doc["summary"].get("partial-schema"))
        for row in decision["checks"][:len(doc["config"]["queues"][0])]:
            trial = row["column"]
            early = f"{trial.get('accepted',0)} / {trial['offered']}" if trial else "—"
            lines.append(f"| {row['name']} | {row['cached']} | {row['evaluated']} | {row['calls']} | "
                         f"{early} | {'Yes' if row['values_ok'] else 'No'} | {'Yes' if row['strict_ok'] else 'No'} |")
        lines.append("")
    return "\n".join(lines).encode()


def generated(records):
    ledger = "".join(json.dumps(r["entry"], sort_keys=True) + "\n" for r in records.values())
    return {"captures.jsonl":ledger.encode(), "summary.md":summary(records)}


def digests(folder, derived):
    files = dict(derived)
    for path in HERE.rglob("*"):
        name = path.relative_to(HERE)
        if not path.is_file() or name.parts[0] == "raw" or "__pycache__" in name.parts or str(name) == "SHA256SUMS":
            continue
        if name.as_posix() not in files:
            files[name.as_posix()] = path.read_bytes()
    for key, pair in folder.items():
        for suffix, blob in zip((".json.gz",".log"),pair,strict=True):
            files["raw/"+key+suffix] = blob
    return "".join(f"{sha(blob)}  {key}\n" for key,blob in sorted(files.items())).encode()


def verify():
    data = folder(HERE/"raw")
    records = captured(data)
    outputs = generated(records)
    for name, expected in outputs.items():
        need((HERE/name).read_bytes() == expected, "Stale " + name)
    need((HERE/"SHA256SUMS").read_bytes() == digests(data,outputs), "Archive checksums or file set changed")
    return records


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--require", nargs="+", default=[], help="Require these capture stems in addition to the pilot")
    args = cli.parse_args()
    runs = verify()
    need(set(args.require) <= set(runs), "Some requested records are missing")
    for key, item in runs.items():
        print(key, item["entry"]["gzip_sha256"])
    print(f"Verified {len(runs)} published records, including every console and score dependency.")


if __name__ == "__main__":
    main()
