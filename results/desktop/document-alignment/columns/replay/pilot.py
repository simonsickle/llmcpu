"""Prove equality on the bundled target before timing two schema drafters."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import sys
import tempfile
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DOC = ROOT / "results/desktop/document-alignment"
sys.path[:0] = [str(ROOT / "scripts"), str(DOC)]
import bench_desktop as desktop
import bench_grammar as grammar
import bench_rewrite as rewrite
from bench_avx512 import KERNEL
import local
import slot_scores
import weight_cache

CTX, STEPS, LIMIT = 2048, 256, 15
ARMS = ("direct", "schema", "probe")
MODELS = ("qwen3-0.6b", "qwen2.5-1.5b", "qwen3-4b")
LOG = ("llmcpu delivered ", "llmcpu verified batch ", "llmcpu verification order ",
       "llmcpu column probe ", "llmcpu row probe ", "llmcpu row forecast ",
       "llmcpu row tokens ", "llmcpu checked grammar head ", "llmcpu schema ",
       "llmcpu slots ", "llmcpu grammar ")
COL = "llmcpu column probe "
SOURCE = "llmcpu schema source "
DRAFT = "llmcpu schema draft "
BATCH = "llmcpu verified batch "
DELIVER = "llmcpu delivered "


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def fixtures():
    # The same document/questions and grading policy as the published
    # alignment study. Include all four fields, even known wrong answers.
    cases = {}
    for size in (12, 24):
        for field, doc, query, values in slot_scores.tasks(size):
            cases[f"{size}-{field}"] = (local.user_turn([], query, doc), slot_scores.SCHEMA, values)
    for key, query, schema, expected in grammar.tasks():
        if key in ("plain", "object", "list"):
            cases[key] = (local.user_turn([], query), schema, expected)
    return cases


def selected(cases, rows):
    return [key for key in cases if "-" in key and (rows == "both" or key.startswith(rows + "-"))]


def case(key):
    return "list" if "-" in key else key


def answer(row, task):
    _, schema, expected = task
    valid = grammar.grade(row, schema, expected)
    # Inline arrays can have every correct value despite ignoring a
    # formatting instruction. Report both grades for every list.
    if row["case"] != "list":
        return valid, valid
    lines = row["text"].splitlines()
    return valid, valid and sum('"' in line for line in lines) == len(expected)


def launch(cfg, model, binary, cases, arm, names, proof):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LLMCPU_", "LLAMA_", "GGML_"))}
    env.update(LLMCPU_SOURCE="1", LLMCPU_SCHEMA_SOURCE="1", LLMCPU_ROW_PROBE="1",
               LLMCPU_COLUMN_PROBE="1" if arm == "probe" else "0", LLMCPU_STABLE="15")
    if proof:
        env["LLMCPU_TEST_SLOT_LOGITS"] = "1"
    threads, mask = len(cfg["cpus"]), cfg["mask"]
    rows = []
    with patch.dict(os.environ, env, clear=True), patch.object(local, "runtime", return_value=binary), \
            local.running(model, "cpu", threads, CTX, mask=mask, weights="mapped", record_ids=True,
                          bench=True, draft=None if arm == "direct" else "schema", draft_tokens=LIMIT,
                          extra=("-lv", "4"), batch_threads=threads, batch_mask=mask) as client:
        require(client.binary == binary and client.weights == "mapped" and client.checkpoints_disabled,
                "Server or launch mode mismatch")
        require(client.json("/props")["default_generation_settings"]["n_ctx"] == CTX, "Wrong slot context")
        for name in ["plain", *names, "plain"]:
            messages, schema, _ = cases[name]
            reply = local.chat(client, messages, STEPS, display=False, cache=False, schema=schema, record_limit=True)
            row = dict(name=name, case=case(name), **reply)
            row["values_ok"], row["strict_ok"] = answer(row, cases[name])
            rows.append(row)
        # Keep auxiliary HTTP work outside the run of consecutive requests.
        for row in rows:
            messages, schema, _ = cases[row["name"]]
            template = local.chat_template(client, messages, False, schema)
            rendered = client.json("/apply-template", template)["prompt"]
            ids = client.json("/tokenize", dict(content=rendered, add_special=True, parse_special=True))["tokens"]
            row["prompt_ids"] = ids
            row["input_sha256"] = desktop.digest(ids)
    rewrite.capture_widths(rows, client.evidence, 0)
    desktop.delivered(dict(trials=rows), client.evidence, 0)
    kernels = sorted({m[0] for s in client.evidence if (m := KERNEL.match(s))})
    return dict(arm=arm, trials=rows, batch=client.batch, kernels=kernels,
                events=[s for s in client.evidence if s.startswith(LOG)])


def take_events(events, count):
    rows = []
    while count:
        line = next(events, None)
        require(line is not None, "Missing token deliveries")
        rows.append(line)
        if line.startswith(DELIVER):
            count -= 1
    return rows


def score_rows(lines, prompt_n, ids, widths):
    # Shadow rows after a rejection belong to an uncommitted history.
    # The target can deliver only a prefix of the graph's decisions.
    decisions, observed, batches = [], [], {}
    for g in slot_scores.scores(lines, True):
        if not g["outputs"]:
            require(not g["delivered"], "Output attached to an empty graph")
            continue
        n = len(decisions)
        count = len(g["delivered"])
        require(count and g["prompt"] == (n == 0), "Invalid target graph")
        if n == 0:
            require(g["outputs"] == 1, "Unexpected number of prompt logits")
        else:
            require(g["n"] == g["outputs"] and g["start"] == prompt_n - 1 + n,
                    "Unexpected target graph offset")
            if g["n"] > 1:
                batches[n] = (g["n"], count - 1)
        for i, row in enumerate(g["rows"]):
            require(row["position"] == prompt_n - 1 + n + i and
                    re.fullmatch(r"[a-f0-9]{64}", row["sha256"]), "Bad FP32 row digest or position")
            if i < count:
                decisions.append(row["sha256"])
        observed.extend(g["delivered"])
    require(observed == ids and len(ids) == len(decisions), "Unattributed decision")
    require([width for width, _ in batches.values()] == widths, "Batch widths disagree with logit trace")
    return decisions, batches


def probe_event(lines, batches):
    matches = [i for i, s in enumerate(lines) if s.startswith(COL)]
    require(len(matches) <= 1, "Repeated column probe")
    if not matches:
        return None
    at = matches[0]
    marker = re.fullmatch(COL + r"([1-9]\d*) candidate tokens", lines[at])
    require(marker, "Malformed column trace")
    n = sum(s.startswith(DELIVER) for s in lines[:at])
    require(5 <= n <= 64, "Column probe outside early window")
    result = dict(emitted=n, candidate=int(marker[1]), offered=0)
    events = []
    for line in lines[at+1:]:
        if line.startswith(DELIVER):
            break
        if line.startswith((SOURCE, DRAFT, BATCH)):
            events.append(line)
    # A grammar-prefix conflict can discard a trial. Never credit that
    # marker alone as actual work or as an accepted token.
    if events and events[0].startswith(SOURCE):
        k = min(result["candidate"], LIMIT)
        require(len(events) == 3 and events[:2] == [SOURCE + str(k), DRAFT + str(k)] and
                events[2] == BATCH + str(k + 1), "Column trial and target batch differ")
        result["offered"] = k
        if batches is not None:
            require(n in batches and batches[n][0] == k + 1, "No matching target graph")
            result["accepted"] = batches[n][1]
    return result


def audit_run(cfg, cases, arm, run, names, proof):
    rows, lines = run["trials"], run["events"]
    require(run["arm"] == arm and [r["name"] for r in rows] == ["plain", *names, "plain"],
            "Unexpected arm or task sequence")
    require(run["batch"]["threads"] == len(cfg["cpus"]) and run["batch"]["mask"] == cfg["mask"],
            "Wrong worker configuration")
    require(any(k.endswith("AVX-512 VNNI") for k in run["kernels"]), "No full-width AVX-512 VNNI evidence")
    require(lines.count("llmcpu checked grammar head " + cfg["model"]) == int(arm != "direct"),
            "Missing or unexpected grammar preset")
    require(not any(s.startswith(("llmcpu schema rows ", "llmcpu grammar ")) for s in lines),
            "Unexpected grammar score shortcut")
    require(any(s.startswith("llmcpu slots ") for s in lines) == proof, "Wrong score-tracing mode")
    if arm != "direct":
        require("llmcpu verification order 15" in lines, "No ordered verification evidence")
    grammar.check_qwen_batches(dict(trials=rows, evidence=lines),
                               "cpu" if arm == "direct" else "schema", False, STEPS, CTX)
    stream = iter(lines)
    audited = {}
    for row in rows:
        key = row["name"]
        t = row["timings"]
        ids = row["prompt_ids"]
        n = t["predicted_n"]
        require(type(n) is int and 0 < n <= STEPS and row["finish"] in ("stop", "length") and
                (row["finish"] == "stop" or n == STEPS), f"{key} incomplete stream")
        require(not t.get("cache_n", 0) and t["prompt_n"] == len(ids) and
                0 < len(ids) <= CTX - STEPS and all(type(x) is int and 0 <= x < 151936 for x in ids) and
                desktop.digest(ids) == row["input_sha256"], f"{key} prompt or cache mismatch")
        require(row["case"] == case(key) and answer(row, cases[key]) == (row["values_ok"], row["strict_ok"]),
                f"{key} answer grade changed")
        require(key != "plain" or row["strict_ok"], "Warm-up or reset failed")
        require(math.isfinite(row["wall_s"]) and 0 < row["ttft_s"] <= row["wall_s"],
                f"{key} invalid latency")
        trace = take_events(stream, n)
        trial = dict(timings=t, case=case(key))
        desktop.delivered(dict(trials=[trial]), trace, 0)
        rewrite.capture_widths([trial], trace, 0)
        require(trial["output_sha256"] == row["output_sha256"] and
                trial["verified_batches"] == row["verified_batches"], f"{key} inconsistent ID or batch evidence")
        output = [int(s.split()[2]) for s in trace if s.startswith(DELIVER)]
        require(all(x < 151936 for x in output), f"{key} token out of vocabulary")
        identity = dict(ids=output, prompt=ids, text=row["text"], finish=row["finish"])
        counts = (t.get("draft_n", 0), t.get("draft_n_accepted", 0))
        batches, scores = None, None
        if proof:
            scores, batches = score_rows(trace, len(ids), output, trial["verified_batches"])
            require(sum(accepted for _, accepted in batches.values()) == counts[1],
                    f"{key} acceptance counter differs from score graphs")
        column = probe_event(trace, batches)
        require(not column or (arm == "probe" and "-" in key), "Unexpected column probe on control")
        if key == "plain":
            require(not counts[0], "Schema state reached a plain question")
        evidence = [s for s in trace if s.startswith((COL, SOURCE, DRAFT, BATCH, "llmcpu row "))]
        result = dict(identity=identity, scores=scores, values=row["values_ok"], strict=row["strict_ok"],
                      counts=counts, events=evidence, column=column)
        require(key not in audited or audited[key] == result, "Warm and reset decisions disagree")
        audited[key] = result
    require(next(stream, None) is None, "Extra trace after the last delivery")
    return audited


def audit_proof(cfg, cases, doc):
    require(doc["phase"] == "proof" and doc["config"] == cfg and set(doc["runs"]) == set(ARMS),
            "Wrong proof, inputs, model, binary or affinity")
    names = ["object", "list", *selected(cases, cfg["rows"])]
    checked = {arm: audit_run(cfg, cases, arm, doc["runs"][arm], names, True) for arm in ARMS}
    status = {}
    for key, ref in checked["direct"].items():
        for arm in ("schema", "probe"):
            observed = checked[arm][key]
            require(observed["identity"] == ref["identity"], f"{arm}/{key} changed IDs or visible output")
            require(observed["scores"] == ref["scores"], f"{arm}/{key} changed a committed logit row")
        baseline, probe = checked["schema"][key], checked["probe"][key]
        if "-" not in key:
            require(probe["events"] == baseline["events"] and probe["counts"] == baseline["counts"],
                    f"{key} changed non-column proposals")
        status[key] = dict(ids=len(ref["scores"]), fp32_per_arm=len(ref["scores"]) * 151936,
                           values_ok=ref["values"], strict_ok=ref["strict"], probe=probe["column"],
                           schema_accepted=baseline["counts"][1], probe_accepted=probe["counts"][1])
    return checked, status


def pair_schedule(names, rounds):
    for i in range(rounds):
        start = (i // 2) % len(names)
        order = names[start:] + names[:start]
        if i % 2:
            order = order[::-1]
        yield (("schema", "probe") if i % 2 == 0 else ("probe", "schema")), order


def timing(cfg, cases, model, binary, proof, proof_sha, rounds):
    checked, status = audit_proof(cfg, cases, proof)
    require(status == proof["checked"], "Proof summary is inconsistent")
    names = selected(cases, cfg["rows"])
    hits = [k for k in names if status[k]["values_ok"] and (status[k]["probe"] or {}).get("accepted", 0)]
    require(hits, "No accepted column trial on a correct ordered extraction")
    pairs = []
    for i, (order, tasks) in enumerate(pair_schedule(names, rounds)):
        runs = {}
        for arm in order:
            print(f"timing {i + 1}/{rounds} {arm} {' '.join(tasks)}", flush=True)
            run = launch(cfg, model, binary, cases, arm, tasks, False)
            measured = audit_run(cfg, cases, arm, run, tasks, False)
            for key, actual in measured.items():
                expected = checked[arm][key]
                for field in ("identity", "counts", "events", "values", "strict"):
                    require(actual[field] == expected[field], f"{arm}/{key} {field} differs from proof")
            runs[arm] = run
        pairs.append(dict(round=i+1, order=list(order), cases=tasks, runs=runs))

    def stats(keys):
        windows = {arm: [sum(r["wall_s"] for r in p["runs"][arm]["trials"] if r["name"] in keys)
                         for p in pairs] for arm in ("schema", "probe")}
        initial, new = windows["schema"], windows["probe"]
        ratios = [a / b for a, b in zip(initial, new, strict=True)]
        return dict(cases=keys, schema_median_s=median(initial), probe_median_s=median(new),
                    paired_ratios=ratios, median_ratio=median(ratios), faster_pairs=sum(x > 1 for x in ratios))

    summary = {}
    for field in ("strict_ok", "values_ok"):
        keys = [k for k in names if status[k][field]]
        summary[field] = stats(keys) if keys else None
    summary["per_case"] = {k: stats([k]) if status[k]["values_ok"] else None for k in names}
    return dict(phase="timing", config=cfg, proof_sha256=proof_sha, proof_checks=status, rounds=rounds,
                summary=summary, pairs=pairs)


def binary_path(value):
    if value is not None:
        return value.resolve(strict=True)
    build = ROOT / "build/column80"
    files = {(d / local.EXE).resolve() for d in (build, build / "bin") if (d / local.EXE).is_file()}
    require(len(files) == 1, "Pass --binary with the candidate llama-server path")
    return files.pop()


def publish(path, payload):
    # No report is visible before all verification succeeds. Linking a
    # temporary file in the destination directory also rejects a race
    # with an existing report or symlink without overwriting anything.
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8") as staged:
        json.dump(payload, staged, separators=(",", ":"), allow_nan=False)
        staged.write("\n")
        staged.flush()
        os.fsync(staged.fileno())
        os.link(staged.name, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("proof", "timing"))
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--rows", choices=("12", "24", "both"), default="both")
    parser.add_argument("--proof", type=Path, help="Required for timing, from the same binary, model and mask")
    parser.add_argument("--rounds", type=int, choices=(2, 4, 6, 8), default=4)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    require(sys.platform == "linux", "Use Linux taskset for the pilot")
    require(not os.path.lexists(args.out), "Choose a new output path")
    require((args.phase == "timing") == bool(args.proof), "Use --proof only and always for timing")
    cpus = sorted(os.sched_getaffinity(0))
    require(1 <= len(cpus) <= 64 and max(cpus) < 512, "Select 1 to 64 workers with taskset")
    model, binary = local.resolve_model(args.model), binary_path(args.binary)
    cases = fixtures()
    sources = [Path(__file__).resolve(), HERE / "candidate.patch", DOC / "staff.csv", DOC / "slot_scores.py",
               *(ROOT / "scripts" / (name + ".py") for name in
                 ("local", "bench_grammar", "bench_rows", "bench_desktop", "bench_rewrite", "weight_cache"))]
    def snapshot():
        return [weight_cache.identity(x) for x in [binary, model, *sources]]
    before = snapshot()
    model_sha = weight_cache.sha256(model)
    require(model_sha == local.fetch_desktop.PACKAGES[args.model][2][model.name], "Unrecognized GGUF digest")
    cfg = dict(protocol=1, candidate_base="3a4a11c", model=args.model, model_sha256=model_sha,
               server_sha256=weight_cache.sha256(binary), rows=args.rows, cpus=cpus,
               source_hashes={x.name: weight_cache.sha256(x) for x in sources},
               mask=hex(sum(1 << x for x in cpus)), weights="mapped", steps=STEPS, context=CTX,
               proposal_limit=LIMIT, cache=False, temperature=0, vocabulary=151936,
               tasks_sha256=desktop.digest(cases))
    if args.phase == "proof":
        names = ["object", "list", *selected(cases, args.rows)]
        report = dict(phase="proof", config=cfg, runs={})
        for arm in ARMS:
            print(f"checking {args.model} {arm}", flush=True)
            report["runs"][arm] = launch(cfg, model, binary, cases, arm, names, True)
            audit_run(cfg, cases, arm, report["runs"][arm], names, True)
        _, report["checked"] = audit_proof(cfg, cases, report)
        brief = report["checked"]
    else:
        blob = args.proof.read_bytes()
        report = timing(cfg, cases, model, binary, json.loads(blob), sha(blob), args.rounds)
        brief = report["summary"]
    require(snapshot() == before and cpus == sorted(os.sched_getaffinity(0)), "Run inputs or affinity changed")
    publish(args.out, report)
    print(json.dumps(brief, indent=2), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as problem:
        print(f"Pilot failed ({type(problem).__name__}): {str(problem)[:500]}", file=sys.stderr)
        sys.exit(1)
