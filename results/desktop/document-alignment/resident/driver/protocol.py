"""Model-free protocol and event verification for the resident Qwen3 pilot."""
from collections import deque
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median

HERE = Path(__file__).resolve().parent
ALIAS = "qwen3-0.6b"
GGUF = "Qwen3-0.6B-Q8_0.gguf"
MODEL_HASH = "9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031"
BUNDLE = "d5d495c70f78e3f411852187be527e37e6ab7d08d516053ea5c6b8b07bfc18ee"
SCHEMA = dict(type="array", items=dict(type="string"))
PROFILES = ("12", "24", "inventory", "controls")
POLICIES = ("fresh", "blocks", "partial")
SQUARE = ((0, 1, 2, 3), (1, 3, 0, 2), (3, 2, 1, 0), (2, 0, 3, 1))
CPU = [0, 2, 4]
BATCH = dict(threads=3, mask="0x15", strict=False, min_tokens=2, expert_rows=0,
             expert_strip=0, matrix_rows=0)
VOCAB = 151936
DELIVER = "llmcpu delivered "
ORDER = "llmcpu verification order 15"
HEAD = "llmcpu checked grammar head " + ALIAS
PREFIX = "llmcpu prefix blocks "
EVENTS = (DELIVER, PREFIX, "llmcpu slots ", "llmcpu schema ", "llmcpu verified batch ",
          "llmcpu row ", "llmcpu column ", "llmcpu grammar ")
MATERIAL = ("launcher.json", "native.json", "staff.csv", "inventory.tsv", "protocol.py",
            "pilot.py", "candidate.patch", "resident-only.patch")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def equal(actual, expected, message):
    def canonical(x):
        return json.dumps(x, sort_keys=True, allow_nan=False, separators=(",", ":"))
    require(canonical(actual) == canonical(expected), message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(value):
    return sha(json.dumps(value, separators=(",", ":"), allow_nan=False).encode())


def file_sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    def unique(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), "Duplicate JSON key")
        return obj
    def invalid(value):
        raise ValueError("Invalid JSON number")
    data = path.read_bytes()
    if path.suffix == ".gz":
        data = gzip.decompress(data)
    return json.loads(data, object_pairs_hook=unique, parse_constant=invalid)


def fixtures(profile):
    def item(doc, request, expected, steps, pretty):
        text = ("Use this reference document as data for my questions.\n\n"
                f"<document>\n{doc}\n</document>\n\n{request}" if doc else request)
        return dict(messages=[dict(role="user", content=text)], schema=SCHEMA if doc else None,
                    expected=expected, steps=steps, pretty=pretty)
    tasks = dict(plain=item("", "What is the capital of France? Reply with the city name only.", "Paris", 64, False))

    def roster(size, edited=False):
        lines = (HERE / "staff.csv").read_text(encoding="utf-8").splitlines()[:size+1]
        if edited:
            lines[1] = lines[1].replace("Amina", "Mina")
        for k, name in enumerate(lines[0].split(";")):
            label = f"{size}-{name}" if not edited else "changed-" + name
            request = (f"Extract the {name} column from the semicolon-separated staff directory. "
                       "Return a JSON array of strings, one string per line. Skip the header. "
                       "Keep the spelling and order of all rows. Return only the JSON.")
            tasks[label] = item("\n".join(lines), request, [x.split(";")[k] for x in lines[1:]], 256, True)

    if profile in ("12", "24"):
        roster(int(profile))
    elif profile == "inventory":
        lines = (HERE / "inventory.tsv").read_text(encoding="utf-8").splitlines()
        require(len(lines) == 12, "Wrong inventory")
        for k, name in enumerate(lines[0].split("\t")):
            request = (f"Extract the {name} column from this tab-separated model inventory. "
                       "Return a JSON array of strings in the original order. Skip the header. "
                       "Keep duplicates and preserve every character in each value. Return only the JSON.")
            tasks[name] = item("\n".join(lines), request, [x.split("\t")[k] for x in lines[1:]], 384, False)
    elif profile == "controls":
        roster(12)
        roster(24)
        roster(12, True)
        tasks["limit"] = dict(tasks["24-Team"], steps=8)
    else:
        raise ValueError("Unknown profile")
    return tasks


def queues(profile, square):
    if profile == "controls":
        return [["12-Name", "12-Name", "12-City", "changed-Name", "24-Name", "24-City",
                 "limit", "24-Desk", "plain", "12-Name"]]
    keys = [k for k in fixtures(profile) if k != "plain"]
    require(len(keys) == 4, "Need four fields")
    return [[keys[i] for i in order] for order in (SQUARE if square else SQUARE[:1])]


def arms(kind):
    drafts = ("schema", "probe") if kind == "both" else (kind,)
    return ["default-direct", "fresh-direct", "partial-direct",
            *(policy + "-" + draft for draft in drafts for policy in POLICIES)]


def slot_expected(arm):
    policy, draft = arm.split("-")
    slot = dict(id=0, n_ctx=2048, is_processing=False, speculative=draft != "direct")
    if policy in ("blocks", "partial"):
        slot["llmcpu_prefix_block"] = 256
        if draft != "direct":
            slot["llmcpu_prefix_schema"] = 15
        if policy == "partial":
            slot["llmcpu_prefix_partial"] = 16
    return slot


def settings(arm, avx2, proof):
    policy, draft = arm.split("-")
    env = {}
    if proof:
        env["LLMCPU_TEST_SLOT_LOGITS"] = "1"
    if avx2:
        env.update(LLMCPU_AVX512="0", LLMCPU_VNNI="0")
    if draft != "direct":
        env.update(LLMCPU_SOURCE="1", LLMCPU_ROW_PROBE="1", LLMCPU_SCHEMA_SOURCE="1",
                   LLMCPU_STABLE="15", LLMCPU_COLUMN_PROBE="1" if draft == "probe" else "0")
    if policy in ("blocks", "partial"):
        env["LLMCPU_PREFIX_BLOCKS"] = "1"
        if draft != "direct":
            env["LLMCPU_PREFIX_SCHEMA"] = ALIAS
    if policy == "partial":
        env["LLMCPU_PREFIX_PARTIAL"] = ALIAS
    return env


def metadata(profile, square, draft, avx2, binary_sha):
    require(profile in PROFILES and draft in ("schema", "probe", "both") and
            type(avx2) is bool and type(square) is bool and not (profile == "controls" and square),
            "Invalid protocol")
    native = read(HERE / "native.json")
    files = {k: file_sha(HERE / k) for k in MATERIAL}
    require(native["bundle_tree"] == BUNDLE and native["candidate_patch"] == files["candidate.patch"] and
            native["resident_patch"] == files["resident-only.patch"], "Changed native patch identity")
    require(re.fullmatch("[0-9a-f]{64}", binary_sha), "Missing binary digest")
    return dict(protocol=1, bundle_tree=BUNDLE, server_sha256=binary_sha, model=ALIAS, model_sha256=MODEL_HASH,
                recipe=files, profile=profile, fixture_sha256=digest(fixtures(profile)), square=square,
                draft=draft, avx2=avx2, cpus=CPU, context=2048, batch_size=2048, proposal_limit=15,
                weights="mapped", temperature=0, queues=queues(profile, square))


def lcp(a, b):
    return next((i for i, pair in enumerate(zip(a, b)) if pair[0] != pair[1]), min(len(a), len(b)))


def credit(a, b, policy):
    """Enumerate cut positions independently from the native implementation."""
    if not a or policy not in ("blocks", "partial"):
        return 0
    shared = lcp(a, b)
    shorter, longer = sorted((len(a), len(b)))
    base = max(n for n in range(0, shorter, 256) if n <= shared)
    if policy == "blocks" or longer - base > 256:
        return base
    cut = base
    for pos in range(base + 16, min(shorter, shared + 1), 16):
        if shorter - pos >= 64 or (longer - base < 64 and shorter - pos >= 16):
            cut = pos
    return cut


def turns(arm, groups):
    cached = arm.split("-")[0] in ("blocks", "partial")
    yield "plain", False
    for queue in groups:
        for i, name in enumerate(queue):
            yield name, cached and i > 0
    yield "plain", False


def grade(row, fixture):
    text = row["text"]
    if fixture["schema"] is None:
        valid = text.strip().casefold().rstrip(".") == "paris"
    else:
        try:
            valid = json.loads(text) == fixture["expected"]
        except (ValueError, RecursionError):
            valid = False
    valid = valid and row["finish"] == "stop"
    layout = sum('"' in x for x in text.splitlines()) == len(fixture["expected"])
    return dict(values_ok=valid, strict_ok=valid and (not fixture["pretty"] or layout))

def decision_trace(events, row, arm):
    """Resolve the exact prefix delivered from each full target graph."""
    t = row["timings"]
    prompt, produced = len(row["prompt_ids"]), t["predicted_n"]
    cached = t["cache_n"]
    calls = offered = accepted = unused = 0
    ids, scores, widths, column = [], [], [], None

    def peek():
        return events[0] if events else ""

    def expect(text):
        require(events and events.popleft() == text, "Expected " + text)

    while events:
        emitted = len(ids)
        start = prompt - 1 + emitted
        hint = None
        if peek().startswith(("llmcpu row ", "llmcpu column ")):
            marker = events.popleft()
            require(arm != "direct" and emitted and row["case"] == "list", "Unexpected row event")
            if marker.startswith("llmcpu column "):
                m = re.fullmatch(r"llmcpu column probe ([1-9]\d*) candidate tokens", marker)
                require(m and column is None and arm == "probe" and row["case"] == "list" and
                      5 <= emitted <= 64, "Wrong column probe")
                hint = column = dict(emitted=emitted, candidate=int(m[1]), offered=0)
            else:
                require(re.fullmatch(r"llmcpu row (?:(?:forecast|probe) [1-9]\d* candidate tokens|tokens realigned)",
                                   marker), "Unexpected row format")
        source = peek().startswith("llmcpu schema source ")
        if source:
            line = events.popleft()
            require(row["case"] == "list" and line.replace("source", "draft") == peek(), "Source length")
        draft = 0
        if peek().startswith("llmcpu schema draft "):
            m = re.fullmatch(r"llmcpu schema draft ([1-9]|1[0-5])", events.popleft())
            require(m and emitted and arm != "direct" and row["name"] != "plain", "Invalid schema draft")
            draft = int(m[1])
        if source and hint:
            require(draft == min(hint["candidate"], 15), "Projection width")
            hint["offered"] = draft

        if not emitted:
            expect(f"llmcpu slots view 0 {prompt-cached} 0 {cached} 1 1 {prompt-cached}")
            width = 1
        else:
            m = re.fullmatch(r"llmcpu slots view 0 (\d+) 0 (\d+) 0 (\d+) 0", events.popleft() if events else "")
            require(m and int(m[2]) == start and m[1] == m[3], "Target offset or graph shape")
            width = int(m[1])
            require(1 <= width <= draft + 1 and width >= min(draft + 1, row["steps"] - emitted)
                  and (width > 1) == bool(draft), "Target width")
        if draft:
            expect(f"llmcpu verified batch {width}")
            widths.append(width)
            offered += width - 1
        graph = []
        for i in range(width):
            prefix = f"llmcpu slots scores 0 {start+i} {int(not emitted)} {VOCAB} "
            m = re.fullmatch(prefix + r"([0-9a-f]{64})", events.popleft() if events else "")
            require(m, "Target score missing or at wrong position")
            graph.append(m[1])
        while peek().startswith("llmcpu delivered "):
            m = re.fullmatch(r"llmcpu delivered (\d+)", events.popleft())
            require(m and int(m[1]) < VOCAB, "Invalid delivered ID")
            ids.append(int(m[1]))
        kept = len(ids) - emitted
        require(1 <= kept <= width, "Delivery exceeds target graph")
        scores.extend(graph[:kept])
        calls += 1
        accepted += kept - 1
        unused += width - kept
        if source and hint:
            hint["accepted"] = kept - 1
    require(len(ids) == produced and digest(ids) == row["output_sha256"], "Delivered digest")
    equal([widths, offered, accepted], [row["verified_batches"], t.get("draft_n", 0),
                                       t.get("draft_n_accepted", 0)], "Target counts")
    require(calls == produced - accepted and unused == offered - accepted, "Call or discard count")
    return dict(calls=calls, offered=offered, accepted=accepted, unused=unused,
                column=column, ids=ids, scores=scores)


def launch_settings(arm, avx2, proof):
    policy, kind = arm.split("-")
    env = settings(arm, avx2, proof)
    env.update(LLMCPU_TEST_IDS="1", LLMCPU_TRACE="1", LLMCPU_GREEDY="1",
               LLMCPU_DEMAND="1", LLMCPU_STOCK="0", LLMCPU_BATCH_MIN="2",
               LLMCPU_ROUTE_ROWS="0", LLMCPU_MATRIX_ROWS="0", LLMCPU_ROUTE_SLAB="0")
    ubatch = "512" if policy == "default" else "256"
    flags = (f"--offline --no-mmproj --no-webui --host 127.0.0.1 --port PORT --parallel 1 "
             f"-c 2048 -t 3 -tb 3 --fit off --no-context-shift --reasoning off --no-cache-prompt "
             f"--ubatch-size {ubatch} --batch-size 2048 --ctx-checkpoints 0 --cache-ram 0 "
             f"-ngl 0 --device none --cpu-mask 0x15 --cpu-mask-batch 0x15").split()
    if kind == "direct":
        env.update(LLMCPU_INDEPENDENT="kv")
    else:
        env.update(LLMCPU_QWEN_GRAMMAR=ALIAS, LLMCPU_SUFFIX="schema")
        flags += "--spec-type ngram-simple --spec-ngram-simple-size-n 6 --spec-ngram-simple-size-m 15".split()
    flags += "--load-mode mmap --no-repack --no-warmup -lv 4".split()
    return dict(flags=flags, env=env)


def check_run(cfg, run, arm, groups, prior=None):
    """Verify work independently of the launcher, including the absolute positions of cache hits."""
    proof = prior is None
    policy, kind = arm.split("-")
    tasks = fixtures(cfg["profile"])
    equal(run["launch"], launch_settings(arm, cfg["avx2"], proof), "Launch flags")
    equal(run["slot"], slot_expected(arm), "Slot marker")
    equal(run["batch"], BATCH, "Worker layout")
    equal(run["masks"], [CPU], "Worker affinity")
    require(run["mapped"] and run["arm"] == arm, "Mapping or arm")
    if cfg["avx2"]:
        require(not any("AVX-512" in x or "VNNI" in x for x in run["kernels"]), "Wide CPU path on AVX2")
        kernels = ("llmcpu Q8_0 GEMV AVX2-FMA", "llmcpu Q8_0 prompt AVX2-FMA")
    else:
        kernels = ("llmcpu Q8_0 GEMV AVX-512 VNNI", "llmcpu Q8_0 16-token prompt AVX-512 VNNI")
    require(set(kernels) <= set(run["kernels"]), "Missing CPU dispatch")
    require(run["head"] == [HEAD] * int(kind != "direct") and
            run["order"] == [ORDER] * int(kind != "direct"), "Wrong grammar preset or verification mode")
    rows = run["trials"]
    equal([(r["name"], r["reuse"]) for r in rows], list(turns(arm, groups)), "Request set or order")
    valid = stored = []
    signatures = {}
    checks = []
    for i, row in enumerate(rows):
        name = row["name"]
        task = tasks[name]
        prompt = row["prompt_ids"]
        t = row["timings"]
        require(row["case"] == ("list" if task["schema"] else "plain") and row["steps"] == task["steps"],
                name + " task kind or limit")
        require(0 < len(prompt) <= 2048-task["steps"]-2 and
                all(type(x) is int and 0 <= x < VOCAB for x in prompt) and digest(prompt) == row["input_sha256"],
                name + " prompt digest")
        stop = row["finish"]
        n = t["predicted_n"]
        require(type(n) is int and 0 < n <= task["steps"] and
                (stop == "stop" or stop == "length" and n == task["steps"]), name + " generation cap")
        require(name != "limit" or stop == "length", "Capped control did not reach its limit")
        require(math.isfinite(row["wall_s"]) and 0 < row["ttft_s"] <= row["wall_s"], "Request latency")
        equal(row["grade"], grade(row, task), name + " grade")
        require(name != "plain" or row["grade"]["strict_ok"], "Warm-up or reset")
        events = deque(row["events"])
        cache = 0
        if row["reuse"]:
            eligible = task["schema"] or kind == "direct"
            cache = credit(valid, prompt, policy) if eligible else 0
            raw = lcp(stored, prompt)
            expected = f"{PREFIX}{raw} {len(valid)} {len(prompt)} {cache}"
            require(events and events.popleft() == expected, f"{name} expected {expected}")
        equal([t["cache_n"], t["prompt_n"]], [cache, len(prompt)-cache], name + " cache accounting")
        require(bool(events), "Missing delivery events")
        compact = [s for s in events if not s.startswith("llmcpu slots ")]
        output = [int(x[len(DELIVER):]) for x in compact if x.startswith(DELIVER)]
        require(len(output) == n and digest(output) == row["output_sha256"], name + " response digest")
        identity = dict(prompt=prompt, ids=output, text=row["text"], finish=stop)
        offers = dict(trace=compact, widths=row["verified_batches"], offered=t.get("draft_n", 0),
                      accepted=t.get("draft_n_accepted", 0))
        if proof:
            result = decision_trace(events, row, kind)
            decision = result.pop("scores")
            equal(result.pop("ids"), output, name + " delivery")
        else:
            require(list(events) == compact, "Score probe active while timing")
            decision = None
            result = {}
            equal(identity, prior[name]["identity"], arm + "/" + name + " output differs from proof")
            equal(offers, prior[name]["offers"], arm + "/" + name + " proposals differ from proof")
        key = dict(identity=identity, offers=offers, scores=decision)
        if name in signatures:
            equal(signatures[name], key, name + " changed between repetitions")
        signatures[name] = key
        if 0 < i < len(rows) - 1:
            checks.append(dict(name=name, cached=cache, full=len(prompt), evaluated=len(prompt)-cache,
                               generated=n, **row["grade"], **result))
        # b13171 retains prompt + responses except the current sampled ID.
        # The raw match can extend into that response. Never credit those IDs.
        stored = prompt + output[:-1]
        valid = prompt if (kind == "direct" or
                           task["schema"] and stop == "stop" and output[-1] in (151643, 151645)) else []
    return signatures, checks


def check_proof(cfg, runs):
    equal(list(runs), arms(cfg["draft"]), "Proof arms")
    signatures, summary = {}, {}
    for arm, run in runs.items():
        policy, kind = arm.split("-")
        groups = cfg["queues"] if policy in ("partial", "blocks") else cfg["queues"][:1]
        signatures[arm], details = check_run(cfg, run, arm, groups)
        for name, item in signatures[arm].items():
            reference = signatures["default-direct"][name]
            equal(item["identity"], reference["identity"], f"{arm}/{name} changed answer or prompt")
            if item["scores"] != reference["scores"]:
                at = next(i for i, z in enumerate(zip(item["scores"], reference["scores"])) if z[0] != z[1])
                raise ValueError(f"{arm}/{name} differs from direct at FP32 decision row {at}")
            if policy in ("blocks", "partial"):
                equal(item["offers"], signatures["fresh-" + kind][name]["offers"],
                      f"{arm}/{name} changed proposal decisions")
        keys = ("full", "evaluated", "cached", "generated", "calls", "offered", "accepted",
                "unused", "values_ok", "strict_ok")
        counts = {k: sum(r[k] for r in details) for k in keys}
        counts["committed_fp32"] = VOCAB * counts["generated"]
        counts["column_trials"] = sum(bool(r["column"]) for r in details)
        counts["column_accepted"] = sum((r["column"] or {}).get("accepted", 0) for r in details)
        summary[arm] = dict(requests=len(details), checks=details, **counts)
    return signatures, summary


def proof_reference(doc, cfg):
    require(doc["phase"] == "proof" and doc["verified"] is True, "Prerun proof required")
    equal(doc["config"], cfg, "Proof or build mismatch")
    prior, summary = check_proof(cfg, doc["runs"])
    equal(summary, doc["summary"], "Inconsistent proof summary")
    return prior, summary


def time_schedule(cfg, kind, base, rounds):
    require(cfg["profile"] != "controls" and kind in ("schema", "probe") and ("partial-" + kind) in arms(cfg["draft"]) and
            base in ("fresh", "blocks") and type(rounds) is int and rounds in (2, 4, 8) and
            rounds % len(cfg["queues"]) == 0, "Invalid pair settings")
    for i in range(rounds):
        order = [base + "-" + kind, "partial-" + kind]
        if i % 4 in (1, 2):
            order.reverse()
        yield i+1, order, cfg["queues"][i % len(cfg["queues"])]


def eligible(summary, kind, base):
    control, candidate = (summary[x + "-" + kind] for x in (base, "partial"))
    special = candidate["column_accepted"] if kind == "probe" else candidate["accepted"]
    require(special and candidate["cached"] > control["cached"] and
            any(x["values_ok"] for x in candidate["checks"]), "No usable projection or cache gain")
    # The queue may contain wrong answers. Never print a positive-task
    # aggregate for a set without a correct answer on an additional hit.
    return any(row["values_ok"] and row["cached"] > (0 if base == "fresh" else control["checks"][i]["cached"])
               for i, row in enumerate(candidate["checks"]))


def time_summary(cfg, prior, summary, doc):
    kind, base, rounds = doc["draft"], doc["baseline"], doc["rounds"]
    good_hit = eligible(summary, kind, base)
    pairs = []
    for (rnd, order, group), record in zip(time_schedule(cfg, kind, base, rounds), doc["pairs"], strict=True):
        equal([record["round"], record["order"], record["cases"], list(record["runs"])],
              [rnd, order, group, order], "Pair order")
        paired = {}
        for arm in order:
            run = record["runs"][arm]
            check_run(cfg, run, arm, [group], prior[arm])
            paired[arm] = run["trials"][1:-1]
        pairs.append(paired)

    def metric(field, accept):
        points = []
        for p in pairs:
            totals = [sum(r[field] for r in p[a] if accept(r)) for a in (base + "-" + kind, "partial-" + kind)]
            if not all(totals):
                return None
            points.append(totals)
        ratios = [a/b for a, b in points]
        return dict(sums_s=points, paired=ratios, ratio=median(ratios), faster_pairs=sum(x > 1 for x in ratios))
    return dict(queue=metric("wall_s", lambda r: True), sum_ttft=metric("ttft_s", lambda r: True),
                ordered_values=metric("wall_s", lambda r: r["grade"]["values_ok"]) if good_hit else None,
                instruction=metric("wall_s", lambda r: r["grade"]["strict_ok"]) if good_hit else None,
                correct_additional_hit=good_hit)
