"""Verify command evidence and recompute the summaries without a model or executable."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
WINDOW = (HERE/"audit.py").is_file()
if WINDOW == (HERE/"validate.py").is_file():
    raise RuntimeError("Expected exactly one CLI study in this directory")
if WINDOW:
    import audit as harness
else:
    import validate as harness
import report

SERVER = "4036aa5673063e219f3009078734743bbe1311316bf909912eb20150900e815b"
HELPER = "ffa6aaf842d2774392fdbf267393be9fa824583ea8a8e2f9375b466716fbd59a"
WINDOW_SHA = "640232b623dffd21e227b379975645f4283c82b4faeea154c78dd93168e30b56"
DIRECT_SHA = "4e60ae6060c8387d88383401314d800800dc498f138e526e9c4d3b2cfe400547"
QUESTIONS = "d9a17f25722c10ba75fcd38ab696466b8212209510e77bfbe277709bf9f497c8"
SCENARIOS = "29f33e969ec37e6ca35f8dab5a6fa0327bd6f78f0cc42af766a6283e49a90d77"
STAFF = "b67edd9570c129e62f84cdf768481b226336f989af3480b6260e1a86e4b8552c"
PINS = SimpleNamespace(command_sha=WINDOW_SHA, local_sha=HELPER, server_sha=SERVER, questions_sha=QUESTIONS)
MODELS = ("qwen3-0.6b", "granite-moe")
KINDS = ("smoke", "raw", "chat")
NAMES = ("Amina", "Clara", "Vera", "Jacob", "Fatima", "Willem", "Ingrid", "Bruno")
PREFIX = "window52-" if WINDOW else "reuse51-cli-"
LABELS = {PREFIX+k+"_"+m: (m,k) for k in KINDS for m in MODELS}
SMOKE = {
    "reuse51-cli-smoke_granite-moe": "983a8f106ffa09b0c669124e2b33dde249f88e2b5cb802c64d64e3c5a91b59ca",
    "reuse51-cli-smoke_qwen3-0.6b": "f74539df6ae0c2cff33622ddb752c6e32939baa210acaa5718d4a2f73c10633a",
    "window52-smoke_granite-moe": "5f526877fce38e8d1ba731c891649d3e652af811c0822d750475263638c8217f",
    "window52-smoke_qwen3-0.6b": "4ac9b0828ca5734ea18e8e56443a5588f572d511f13b0c5cd9ad788ef116b367",
}
DIRECT = {
    "report.py": "2cf090d2633cfa219fbe8213eeba8762f375197f0726e8e216dd4098d29ede70",
    "run.py": "3992c64b0d4b8d3c7390ca7dea6085f6b204b12349bfed9387f1954c5ddce23c",
    "test_commands.py": "663bb85b65f7a025afb4b635190e614b68cab4a779bd6c4c1f0c058d19191dbf",
    "validate.py": "2c36c7ca21173395b3aeeaf59edfb7e038821f58c3853527bc54593f77e0051d",
}
GROUPED = {
    "audit.py": "45529a05f18b6846ae441042f52e2f21cfd4dbb34fa36c683fc1ad9ad17f785d",
    "report.py": "1818af5a6ad32e73c6aecfa678de75e5ce534c43e3dac031c9bf9ee132a81b75",
    "run.py": "807fedce7e2be2f9148aa98b53e92c4aa559d5efb85fe72e4a15b151ee1a9b93",
    "test_window.py": "a0777575ec8ac8d6fb9b683227fb1eb0e591aaf6067c0a50af2e8566cfc1cfd9",
}
TOOLS = GROUPED if WINDOW else DIRECT
ARM = ("input", "window") if WINDOW else ("--recompute-prefix", "--reuse-prefix")
ORDER = (0, 1, 1, 0, 1, 0, 0, 1)


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode(value, sort=True):
    return (json.dumps(value, sort_keys=sort, indent=2, allow_nan=False) + "\n").encode("utf8")


def read(path):
    need(path.is_file() and not path.is_symlink(), "Expected a regular file: " + path.name)
    return path.read_bytes()


def tools():
    for name, expected in TOOLS.items():
        need(sha(read(HERE/name)) == expected, "Original harness changed: " + name)


def counts(model, kind):
    # Raw lengths come from the independent full-score fixtures. The two
    # templates added 12 and 8 tokens respectively in the chat smoke tests.
    if model == MODELS[0]:
        lengths = [1089,1088,1088,1088,1089,1089,1089,1088]
        extra, short = 12, 25
    else:
        lengths = ([1189,1189,1237,1188,1190,1236,1188,1189] if WINDOW else
                   [1189,1189,1189,1188,1190,1188,1188,1189])
        extra, short = 8, 21
    if kind == "raw":
        return lengths
    chat = [v+extra for v in lengths]
    return [*chat[:2], short, chat[0]] if kind == "smoke" and not WINDOW else chat


def output(rows):
    keys = ("id", "response", "stop", "prompt_tokens", "generated_tokens")
    return b"".join((json.dumps({k:r[k] for k in keys}, ensure_ascii=True, allow_nan=False) + "\n").encode("ascii")
                    for r in rows)


def four(x):
    # All paired trials have exactly four ratios. Compute the middle
    # two directly, independently of the original statistics functions.
    _, b, c, _ = sorted(x)
    return (b+c)/2


def paired(values):
    need(len(values) == 8 and all(type(v) is int and v > 0 for v in values), "Missing launch clocks")
    a = [values[i] for i in (0,3,5,6)]
    b = [values[i] for i in (1,2,4,7)]
    ratios = [x/y for x,y in zip(a,b)]
    result = dict(paired=four(ratios), wins=sum(x>1 for x in ratios), ratios=ratios,
                  four_launch_ratios=[(a[i]+a[i+1])/(b[i]+b[i+1]) for i in (0,2)])
    left, right = ("input", "window") if WINDOW else ("recompute", "reuse")
    result[left+"_s"] = four(a)/1e9
    result[right+"_s"] = four(b)/1e9
    result[left+"_first"] = (ratios[0]+ratios[3])/2
    result[right+"_first"] = (ratios[1]+ratios[2])/2
    result["saved_s" if WINDOW else "median_saved_s"] = four([x-y for x,y in zip(a,b)])/1e9
    return result


def independent(label, doc):
    model, kind = LABELS[label]
    meta, rows, launches = doc["meta"], doc["answers"], doc["launches"]
    smoke = kind == "smoke"
    need((meta["model"], meta["raw"], meta["smoke"]) == (model, kind=="raw", smoke), "Filename mismatch")
    need(meta["server_sha256"] == SERVER and meta["source_sha256"]["scripts/local.py"] == HELPER and
         meta["source_sha256"]["scripts/batch_prompts.py"] == (WINDOW_SHA if WINDOW else DIRECT_SHA),
         "Executable or source identity")
    need(meta["source_sha256"]["results/desktop/document-alignment/staff.csv"] == STAFF, "Directory identity")
    if WINDOW:
        need(meta["source_sha256"]["questions.py"] == QUESTIONS, "Question identity")
    else:
        need(meta["profile"] == "reuse51" and
             meta["source_sha256"]["results/desktop/batching/prefix-blocks/scenarios.py"] == SCENARIOS,
             "Changed release profile or questions")
    names = ("Amina","Clara","short","repeat") if smoke and not WINDOW else NAMES
    need(tuple(r["id"] for r in rows) == names, "Unexpected answer order")
    need([r["prompt_tokens"] for r in rows] == counts(model, kind), "Unexpected input lengths")
    body = output(rows)
    need(len(launches) == (2 if smoke else 8), "Number of launches")
    for i,r in enumerate(launches):
        arm = ARM[ORDER[i]]
        args = r["argv"]
        need(r["pair"] == i//2+1 and r["stdout_bytes"] == len(body) and r["stdout_sha256"] == sha(body),
             "Launch order or reconstructed stdout differs")
        need(r["status"] == 0 and r["stderr_bytes"] == 0, "CLI failure")
        if WINDOW:
            need(r["arm"] == arm and "--reuse-prefix" in args and
                 ("--prefix-window" in args) == (arm=="window"), "Scheduler arm")
        else:
            need(arm in args and ARM[1-ORDER[i]] not in args, "Release arm")
        if smoke:
            need(r["elapsed_ns"] is None and r.get("arrivals_ns") is None, "Timed smoke")
        elif WINDOW:
            arrivals = r["arrivals_ns"]
            need(len(arrivals) == 8 and all(type(x) is int and 0 < x <= r["elapsed_ns"] for x in arrivals) and
                 all(x <= y for x,y in zip(arrivals, arrivals[1:])), "Out-of-order response times")
    summary = dict(prompt_tokens=sum(r["prompt_tokens"] for r in rows),
                   generated_tokens=sum(r["generated_tokens"] for r in rows),
                   stops={k:sum(r["stop"]==k for r in rows) for k in ("eos", "word", "limit")})
    if not smoke:
        summary["whole" if WINDOW else "timing"] = paired([r["elapsed_ns"] for r in launches])
        if WINDOW:
            summary["cumulative"] = [paired([r["arrivals_ns"][i] for r in launches]) for i in range(8)]
    need(encode(doc["summary"]) == encode(summary), "Independent paired arithmetic or stop counts")
    return body


def transcript(label, doc, raw):
    model, kind = LABELS[label]
    lines = []
    for i,r in enumerate(doc["launches"]):
        clock = "smoke"
        if kind != "smoke":
            clock = f"{r['elapsed_ns']/1e9:.3f}s"
            if WINDOW:
                clock = f"first {r['arrivals_ns'][0]/1e9:.3f}s total " + clock
        lines.append(f"{model} {i//2+1} {ARM[ORDER[i]]} {clock} {len(doc['answers'])} answers {r['stdout_sha256']}")
    trailer = "saved" if WINDOW else json.dumps(doc["summary"], allow_nan=False)
    lines.append(f"{sha(raw)} {trailer}")
    return ("\n".join(lines) + "\n").encode()


def verify_record(label, raw, log):
    need(label in LABELS, "Unknown report")
    doc = harness.parse(raw) if WINDOW else harness.decode(raw)
    if WINDOW:
        harness.verify(doc, PINS)
    else:
        harness.verify(doc, SERVER, "reuse51")
    body = independent(label, doc)
    need(encode(doc, sort=False) == raw, "Original JSON bytes changed")
    need(log == transcript(label, doc, raw), "Console transcript mismatch")
    if label in SMOKE:
        need(sha(raw) == SMOKE[label], "Unexpected original smoke report")
    return doc, body


def command(label):
    model, kind = LABELS[label]
    cmd = (f'taskset -c 0,2,4 python3 -BuS "$study/run.py" {model} --repo "$source" '
           '--server-sha "$server_sha" --steps 8')
    if WINDOW:
        cmd += (f' --command-sha {WINDOW_SHA} --local-sha {HELPER}'
                f' --questions "$study/../scores/questions.py" --questions-sha {QUESTIONS}')
    else:
        cmd += " --profile reuse51"
    if kind != "chat":
        cmd += " --"+kind
    return cmd + f' --out "$out/{label}.json" > "$out/{label}.log" 2>&1'


def labels(directory, complete=False):
    need(directory.is_dir() and not directory.is_symlink(), "Missing raw directory")
    found = {p.name for p in directory.iterdir()}
    selected = [key for key in LABELS if key+".json" in found]
    expected = {key+suffix for key in selected for suffix in (".json", ".log")}
    need(found == expected, "Unexpected raw entry or missing transcript")
    need(all(PREFIX+"smoke_"+name in selected for name in MODELS), "Need both smoke records")
    if complete:
        need(set(selected) == set(LABELS), "Missing command studies: " + ", ".join(sorted(set(LABELS)-set(selected))))
    return selected


def summaries(paths):
    if WINDOW:
        result = report.collect(paths, PINS)
    else:
        result = report.summarize(report.collect(paths, SERVER, "reuse51"))
    return encode(result), report.render(result).encode("utf8")


def generate(paths):
    tools()
    records = {}
    for file in paths:
        key = file.stem
        need(key not in records, "Repeated report")
        raw, log = read(file), read(file.with_suffix(".log"))
        doc, body = verify_record(key, raw, log)
        records[key] = dict(bytes=len(raw), sha256=sha(raw), log_bytes=len(log), log_sha256=sha(log),
                            stdout_bytes=len(body), stdout_sha256=sha(body), launches=len(doc["launches"]),
                            command=command(key))
    text, md = summaries(paths)
    inputs = {name:sha(read(HERE/name)) for name in (*TOOLS, "archive.py", "test_archive.py", "README.md")}
    generated = {"summary.json": text, "summary.md": md}
    manifest = dict(study="window" if WINDOW else "release", server_sha256=SERVER, inputs=inputs, reports=records,
                    outputs={name:sha(buf) for name,buf in generated.items()})
    generated["manifest.json"] = encode(manifest)
    checks = {**inputs, **manifest["outputs"], "manifest.json": sha(generated["manifest.json"])}
    for key,r in records.items():
        checks["raw/"+key+".json"] = r["sha256"]
        checks["raw/"+key+".log"] = r["log_sha256"]
    generated["SHA256SUMS"] = "".join(f"{h}  {name}\n" for name,h in sorted(checks.items())).encode("ascii")
    return generated


def check(complete=False):
    rawdir = HERE/"raw"
    selected = labels(rawdir, complete)
    for name, content in generate([rawdir/(k+".json") for k in selected]).items():
        need(read(HERE/name) == content, "Changed archive output " + name)
    return selected


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--complete", action="store_true", help="Require smoke, raw and chat for both models")
    p.add_argument("--commands", action="store_true", help="Print shell commands for the archived records")
    args = p.parse_args()
    keys = check(args.complete)
    if args.commands:
        for key in keys:
            print(command(key))
    else:
        print(f"Verified {len(keys)}/6 records, transcripts, stdout digests and paired statistics")
