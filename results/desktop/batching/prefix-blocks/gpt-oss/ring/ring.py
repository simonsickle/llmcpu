"""Compare ordinary GPT-OSS prompt reuse to fresh prefill on the stock-size 512-cell SWA ring."""
import argparse
import fcntl
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import re
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent / "pilot"
sys.path.insert(0, str(PILOT))
import audit as a
import run as pilot

QUICK = "2b4c972d09570bc00471b393ed020a7c849405ee2b7c542b261bd0be338f1a57"
LONG = "07f2e0a666b6df7f45f654fc27191c4e293ca5d7fef408ca580e0d0992058086"
SOURCE = {"run.py": "a3894d44b358a0631bd50dd9c885b7a26f9182d8ea6560d987f7c94e82457b74",
          "audit.py": "9470d7941f9d85c41c39a86ea19826767848695a0b61ab593664c67887170af2"}


def script():
    return sha256(Path(__file__).read_bytes()).hexdigest()


def check_meta(m):
    a.keys(m, "boundary steps tails fresh model model_bytes model_sha256 server_sha256 server_bytes workers "
              "staff_sha256 source_pin tools ring_sha256")
    b, tails = m["boundary"], m["tails"]
    a.need(type(b) is int and b in (256, 512, 768, 1024), "Unsupported boundary")
    a.need(type(tails) is list and len(tails) in (0, 2) and
           all(type(t) is int and 10 <= t <= 512 for t in tails), "Use exactly two tail lengths in 10..512")
    a.need(type(m["fresh"]) is bool and (m["fresh"] or (b in (256, 768) and not tails)), "Missing fresh arm")
    a.need(m["ring_sha256"] == script() and a.tools() == SOURCE and m["steps"] == 4, "Source or step count")
    a.equal(m, dict(boundary=b, steps=4, tails=tails, fresh=m["fresh"], model="gpt-oss-20b-MXFP4.gguf",
                    model_bytes=a.BYTES, model_sha256=a.MODEL, server_bytes=a.SERVER_BYTES, server_sha256=a.SERVER,
                    workers=[0, 2, 4], staff_sha256=a.STAFF, source_pin=a.SOURCE_PIN, tools=SOURCE, ring_sha256=script()),
            "Unexpected artifact identities")


def archived(b, staff):
    mode, expected = ("quick", QUICK) if b == 256 else ("long", LONG)
    raw = (PILOT / "raw" / f"{mode}.json").read_bytes()
    a.need(sha256(raw).hexdigest() == expected, "Original pilot bytes changed")
    doc = a.parse(raw)
    a.equal(a.evaluate(doc, staff), doc["result"], "Original comparison changed")
    return doc


def make_inputs(client, staff, boundary, tails):
    table, normal = pilot_tokenize(client, staff, min(boundary, 768))
    if boundary > 768:
        page = table[0] * 2
        cut = max(i+1 for i, p in enumerate(page[:boundary]) if p["piece"] == "\n")
        prefix = [t["id"] for t in page[:cut]] + [table[1][0]["id"]] * (boundary - cut)
        normal = [prefix + [t["id"] for t in q] for q in table[2:]]
    for i, target in enumerate(tails):
        pad = target - (len(normal[i])-boundary) - 3
        normal[i][-1:-1] = [p["id"] for p in table[0][:pad]]
    return table, normal


pilot_tokenize = pilot.tokenize


def inputs(table, staff, b, tails):
    checked = a.inputs(table, staff, min(768, b))
    document, newline, *queries = [[p["id"] for p in group] for group in table]
    prefix = (document + document)[:b]
    while prefix[-1] != newline[0]:
        prefix.pop()
    prefix += newline * (b - len(prefix))
    prompts = [prefix + q for q in queries]
    if b <= 768:
        a.equal(prompts, checked, "Changed aligned inputs")
    for i, distance in enumerate(tails):
        q = queries[i]
        extra = distance - 3 - len(q)
        prompts[i] = prefix + q[:-1] + document[:extra] + q[-1:]
        a.need(len(prompts[i]) + 3 == b + distance, "Wrong ring distance")
    return prompts


def records(launch, prompts, table, name):
    a.need(launch["arm"] == name and launch["tokenization_sha256"] == a.digest(table), "Wrong arm or source")
    # Both runs must have every original non-full initialization setting.
    # This changes only the label for the pre-existing setup validator.
    a.check_setup({**launch, "arm": "original"}, "original")
    logs = [s for s in launch["events"] if s.startswith(("llmcpu slots ", "llmcpu delivered "))]
    a.need(len(logs) == 36, "Expected one view, score and delivery per output")
    result = []
    for i, (r, ids) in enumerate(zip(launch["rows"], prompts, strict=True)):
        row = a.read_row(r, ids, name == "reuse" and i > 0, 4)
        n = len(ids)
        for j, token in enumerate(row["tokens"]):
            k = 12*i + 3*j
            view, score, delivered = logs[k:k+3]
            pos = n - 1 + j
            start = pos if j else row["cache"]
            count = pos + 1 - start
            pp = int(j == 0)
            a.need(view == f"llmcpu slots view 0 {count} 0 {start} {pp} 1 {count*pp}", (name, i, j, view))
            match = re.fullmatch(fr"llmcpu slots scores 0 {pos} {pp} 201088 ([0-9a-f]{{64}})", score)
            a.need(match and delivered == f"llmcpu delivered {token}", (name, i, j, score, delivered))
            row["scores"].append(match.group(1))
        result.append(row)
    return result


def evaluate(doc, staff):
    m, table = doc["meta"], doc["tokenization"]
    check_meta(m)
    b = m["boundary"]
    prompts = inputs(table, staff, b, m["tails"])
    a.need(len(doc["launches"]) == 1 + int(m["fresh"]), "Launch count")
    candidate = records(doc["launches"][-1], prompts, table, "reuse")
    if m["fresh"]:
        reference = records(doc["launches"][0], prompts, table, "original")
    if b in (256, 768) and not m["tails"]:
        pilot_doc = archived(b, staff)
        pinned = records(pilot_doc["launches"][0], prompts, table, "original")
        if m["fresh"]:
            a.equal(reference, pinned, "Fresh reference diverged from archived original")
        reference = pinned
    cached = [r["cache"] for r in candidate]
    distances = []
    for i in (1, 2):
        prev = prompts[i-1] + candidate[i-1]["tokens"][:-1]
        common = next(j for j, pair in enumerate(zip(prev, prompts[i])) if pair[0] != pair[1])
        a.need(cached[i] in (0, b) and common == b, "Unexpected overlap or cache cut")
        distances.append(len(prev)-b)
    delta = a.compare(reference, candidate)
    return dict(passed=not delta and cached == [0, b, b], boundary=b, lengths=list(map(len, prompts)),
                cache_n=cached, distances=distances, differences=delta, scores_per_arm=2413056,
                fresh="live" if m["fresh"] else ("quick" if b == 256 else "long"))


def collect(args, doc):
    repo = args.repo.resolve(strict=True)
    binary = args.server.resolve(strict=True)
    a.check_sources(repo)
    sys.path.insert(0, str(repo/"scripts"))
    import local
    import weight_cache
    pilot.local = local
    model = local.resolve_model("gpt-oss-20b")
    a.need(Path(local.__file__).resolve() == repo/"scripts/local.py", "Wrong runtime")
    staff = repo / a.FIXTURE

    def stamp():
        return [weight_cache.identity(f) for f in (model, binary)]

    initial = stamp()
    b = args.boundary
    live = args.fresh or b not in (256, 768) or bool(args.tails)
    runtime = local.running

    def ordinary(*pos, **kw):
        # Strip the pilot's full-cache switch before forming the real command.
        a.need(kw["extra"] in (pilot.FLAGS, pilot.FLAGS + ("--swa-full",)), "Unexpected command")
        kw["extra"] = pilot.FLAGS
        return runtime(*pos, **kw)

    def build(client, staff, boundary):
        return make_inputs(client, staff, boundary, args.tails)

    with model.open("rb") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        a.need(os.path.samestat(os.fstat(f.fileno()), model.stat()), "GGUF identity")
        doc["meta"] = dict(boundary=b, steps=4, tails=args.tails, fresh=live, model=model.name,
                           model_bytes=initial[0]["bytes"], server_bytes=initial[1]["bytes"],
                           model_sha256=file_digest(f,"sha256").hexdigest(), server_sha256=weight_cache.sha256(binary),
                           workers=sorted(os.sched_getaffinity(0)), staff_sha256=weight_cache.sha256(staff),
                           source_pin=a.SOURCE_PIN, tools=a.tools(), ring_sha256=script())
        def guard():
            a.need(stamp() == initial and sorted(os.sched_getaffinity(0)) == [0, 2, 4], "Files or affinity changed")
            a.check_sources(repo)
            check_meta(doc["meta"])

        guard()
        print("Pinned", doc["meta"], flush=True)
        if b in (256, 768) and not args.tails:
            archived(b, staff)
        with patch.object(local, "running", ordinary), patch.object(pilot, "tokenize", build):
            for arm in (("original", "reuse") if live else ("reuse",)):
                pilot.launch(doc, arm, binary, model, staff)
                guard()


def check(path, staff, review):
    raw = path.read_bytes()
    doc = a.parse(raw)
    a.need("invalid" not in doc, doc.get("invalid"))
    a.keys(doc, "meta tokenization launches result")
    result = evaluate(doc, staff)
    a.equal(result, doc["result"], "Changed result")
    print("PASS" if result["passed"] else "REJECT", path, sha256(raw).hexdigest(), json.dumps(result, sort_keys=True))
    return 0 if result["passed"] or review else 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    cmd = p.add_subparsers(dest="command", required=True)
    run = cmd.add_parser("run")
    run.add_argument("--repo", type=Path, default=Path("local-runs/index-check/reuse51"))
    run.add_argument("--server", type=Path, default=Path("build/reuse51/llama-server"))
    run.add_argument("--boundary", type=int, choices=(256,512,768,1024), required=True)
    run.add_argument("--tails", type=int, nargs=2, default=[], metavar=("FIRST","SECOND"))
    run.add_argument("--fresh", action="store_true")
    run.add_argument("--capture-only", action="store_true")
    run.add_argument("--out", type=Path, required=True)
    audit = cmd.add_parser("check")
    audit.add_argument("files", type=Path, nargs="+")
    audit.add_argument("--review", action="store_true")
    audit.add_argument("--fixture", type=Path, default=a.FIXTURE)
    args = p.parse_args()
    if args.command == "check":
        return max(check(f,args.fixture,args.review) for f in args.files)
    doc = dict(launches=[])
    with args.out.open("xb") as out:
        try:
            collect(args,doc)
            doc["result"] = evaluate(doc,args.repo/a.FIXTURE)
        except Exception as exc:
            doc["invalid"] = f"{type(exc).__name__}: {exc}"
        finally:
            out.write(json.dumps(doc,ensure_ascii=False,allow_nan=False,separators=(",",":")).encode()+b"\n")
    return check(args.out,args.repo/a.FIXTURE,args.capture_only)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print("INVALID", str(exc), file=sys.stderr)
        sys.exit(2)
