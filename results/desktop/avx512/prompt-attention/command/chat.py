"""Compare first output and whole-process time for the shipped Qwen3 article question."""
from argparse import ArgumentParser
import gzip
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import select
import signal
from statistics import median
import subprocess as sp
import sys
from tempfile import TemporaryFile
from time import monotonic_ns

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p/"results/desktop/kv-wide/four/preset/preset.py").exists())
PRESET = ROOT/"results/desktop/kv-wide/four/preset"
sys.path.insert(0, str(PRESET))
import preset
from preset import digest, live, need

CPU = [0, 2, 4]
ORDER = ("AB", "BA", "BA", "AB")
MARK = "llmcpu tiled attention AVX-512"
PACK = "llmcpu tiled attention K pack AVX-512"
MASK = "llmcpu tiled attention mask AVX-512"
ENV = dict(LC_ALL="C.UTF-8", OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1", LLMCPU_REPORT_COMMAND="1")
MANUAL = "55990c0be6397a8533aca9387ebb6a00022fed07559191f0a80328891e43ba4d"
EARLIER = "e3e3fb4129d7bfb8f0715166eced4fd622ad4910fdbee34e1caee5356e25f7fb"


def reference():
    manual = (preset.CHAT/"raw/long94-chat-cache.json").read_bytes()
    earlier = gzip.decompress((PRESET/"raw/tune96-chat-cache.json.gz").read_bytes())
    need(digest(PRESET/"preset.py") == "627e96455ad35f7624752b2d8c5916d1e8d1a540fb39cf180965973b452dc0fc"
         and sha256(manual).hexdigest() == MANUAL and sha256(earlier).hexdigest() == EARLIER, "Earlier reports")
    doc = json.loads(earlier)
    preset.audit(doc, manual)
    expected = preset.answer(doc["requests"][1])
    need(expected["answer"] == "50%" and expected["prompt"] == 5242 and
         expected["predicted"] == 4 and expected["finish"] == "stop", "Earlier answer")
    return expected


def identities(args):
    files = preset.identity()["scripts"].copy()
    changes = {}
    data = args.pins.read_bytes()
    for line in data.decode().splitlines():
        m = re.fullmatch(r"([0-9a-f]{64})  ((?:scripts|tests|src|examples)/[a-zA-Z0-9_./-]+)", line)
        need(m and str(Path(m[2])) == m[2] and ".." not in Path(m[2]).parts and m[2] not in changes, "Manifest")
        changes[m[2]] = m[1]
    need("scripts/local.py" in changes and re.fullmatch("[0-9a-f]{64}", args.server_sha), "Launcher or binary")
    files.update(changes)
    files.update({live.DOCUMENT:live.DOCUMENT_SHA, live.SERVER:args.server_sha, live.MODEL:live.MODEL_SHA})
    return dict(files=files, manifest=sha256(data).hexdigest(), driver=digest(Path(__file__)),
                manual=MANUAL, earlier=EARLIER, pack=args.pack, mask=args.uniform_mask, cpus=CPU, env=ENV)


def inspect(source, ids):
    need(not (source/"build/desktop/bin/llama-server").is_file(), "Ambiguous bundled server")
    for k, h in ids["files"].items():
        need(digest(source/k) == h, "Changed input "+k)


def check_turn(record, ids, expected):
    tuned = record["arm"] == "B"
    need(record["argv"] == live.ARGS + (["--tuned-ops"] if tuned else []), "Command")
    need(record["exit"] == 0 and record["stdout"] == "50%\n", "Command failed or different stdout")
    result = record["report"]
    chat = result["chat"]
    t = chat["timings"]
    answer = dict(batch=result["batch"], weights=result["weights"], prompt=t["prompt_n"],
                  cached=t.get("cache_n", 0), predicted=t["predicted_n"], answer=chat["text"],
                  finish=chat["finish"], stdout_sha256=sha256(record["stdout"].encode()).hexdigest())
    need(answer == expected, "Different work or reply")
    trace = result["evidence"]
    need("llmcpu Q8_0 GEMV AVX-512 VNNI" in trace and
         not any(s.startswith("llmcpu slots scores") for s in trace), "CPU path or score tracing")
    hits = [s for s in trace if s.startswith(("llmcpu paired KV","llmcpu tiled attention"))]
    extra = ([PACK] if ids["pack"] else []) + ([MASK] if ids["mask"] else [])
    need(sorted(hits) == (sorted([MARK, *extra, *live.MARKERS]) if tuned else []), "Attention dispatch")
    if tuned:
        need(hits[-3:] == live.MARKERS and (not ids["pack"] or hits.index(PACK) < hits.index(MARK)),
             "Dispatch order")
    message = "qwen3-0.6b Prompt attention used AVX-512" + (", key transpose" if ids["pack"] else "")
    message += (", uniform masks" if ids["mask"] else "") + "."
    need(sorted(record["status"]) == (sorted([preset.MESSAGE,message]) if tuned else []), "Reported status")
    start, first, end = record["clock_ns"]
    need(all(type(x) is int for x in (start, first, end)) and 0 < start < first <= end, "Command clock")
    spans = (result["setup_s"], chat["ttft_s"], chat["visible_s"], chat["wall_s"], t["prompt_ms"])
    need(all(isinstance(x, (float,int)) and math.isfinite(x) and x > 0 for x in spans), "Invalid timing")
    need(chat["ttft_s"] <= chat["visible_s"] <= chat["wall_s"] and
         result["setup_s"] + chat["wall_s"] <= (end-start)/1e9, "Inconsistent timing")
    return dict(command_ms=(end-start)/1e6, stdout_ms=(first-start)/1e6, prompt_ms=t["prompt_ms"],
                ttft_ms=chat["ttft_s"]*1000, visible_ms=chat["visible_s"]*1000)


def compare(rows, key):
    a, b = ([pair[arm][key] for pair in rows] for arm in "AB")
    ratios = [x/y for x,y in zip(a,b,strict=True)]
    return dict(a_ms=median(a), b_ms=median(b), ratios=ratios, median=median(ratios),
                a_first=median(ratios[i] for i in (0,3)), b_first=median(ratios[1:3]),
                combined=sum(a)/sum(b), wins=sum(x > 1 for x in ratios))


def evaluate(doc, ids, expected, proof=None):
    if proof is not None:
        validate(json.loads(proof), ids, expected)
    need(doc["inputs"] == ids and doc["proof_sha256"] == (sha256(proof).hexdigest() if proof else None),
         "Inputs or score prerequisite")
    order = ORDER if proof is not None else ("AB",)
    need(doc["phase"] == ("time" if proof is not None else "check"), "Phase")
    pairs = [{} for _ in order]
    end = 0
    for idx, (rec,arm) in enumerate(zip(doc["runs"], "".join(order), strict=True)):
        need(rec["arm"] == arm and rec["clock_ns"][0] >= end, "Order or overlapping commands")
        pairs[idx//2][arm] = check_turn(rec, ids, expected)
        end = rec["clock_ns"][-1]
    return {key:compare(pairs,key) for key in pairs[0]["A"]} if proof is not None else {}


def validate(doc, ids, expected, proof=None):
    need(doc["summary"] == evaluate(doc, ids, expected, proof), "Changed summary")


def launch(source, row):
    env = dict(ENV, PATH=os.environ["PATH"], TMPDIR=os.environ.get("TMPDIR","/dev/shm"))
    with TemporaryFile() as log:
        start = monotonic_ns()
        proc = sp.Popen([sys.executable, "-B", *row["argv"]], cwd=source, env=env, stdin=sp.DEVNULL,
                        stdout=sp.PIPE, stderr=log, bufsize=0, start_new_session=True)
        try:
            # The CLI flushes text chunks. Read a single byte before collecting
            # the remainder to avoid timing the newline or interpreter shutdown.
            need(select.select([proc.stdout], [], [], 480)[0], "No output within 480 seconds")
            byte = proc.stdout.read(1)
            first = monotonic_ns()
            tail, _ = proc.communicate(timeout=60)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            row["exit"] = proc.returncode
        end = monotonic_ns()
        row.update(clock_ns=[start,first,end], stdout=(byte+tail).decode())
        log.seek(0)
        lines = log.read().decode(errors="replace").splitlines()
    need(proc.returncode == 0 and byte, "Launcher failed or missing stdout")
    row["status"] = [s for s in lines if s.startswith(("qwen3-0.6b Prompt attention ","qwen3-0.6b Paired attention "))]
    row["report"], = [json.loads(s[14:]) for s in lines if s.startswith("LLMCPU_RESULT ")]


def collect(args, ids, expected, proof):
    need(sorted(os.sched_getaffinity(0)) == CPU, "CPU placement")
    source = args.source.resolve()
    fail = args.out.with_suffix(".rejected.json")
    need(all(not p.exists() and not p.is_symlink() for p in (fail,args.out)), "Fresh paths required")
    doc = dict(phase=args.action, inputs=ids, proof_sha256=sha256(proof).hexdigest() if proof else None, runs=[])
    try:
        inspect(source, ids)
        if proof is not None:
            validate(json.loads(proof), ids, expected)
        for order in (ORDER if proof is not None else ["AB"]):
            for arm in order:
                row = dict(arm=arm, argv=live.ARGS + (["--tuned-ops"] if arm == "B" else []))
                doc["runs"].append(row)
                launch(source, row)
                check_turn(row, ids, expected)
        inspect(source, ids)
        need(identities(args) == ids and (proof is None or proof == args.proof.read_bytes()), "Inputs changed")
        doc["summary"] = evaluate(doc, ids, expected, proof)
        validate(doc, ids, expected, proof)
        payload = json.dumps(doc, indent=2, allow_nan=False) + "\n"
    except Exception as exc:
        with fail.open("x") as f:
            json.dump(dict(doc, error=str(exc)), f, indent=2)
        raise
    with args.out.open("x") as f:
        f.write(payload)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("preflight","check","time","audit"))
    p.add_argument("--source", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--proof", type=Path)
    p.add_argument("--pins", type=Path, required=True)
    p.add_argument("--server-sha", required=True)
    p.add_argument("--pack", action="store_true")
    p.add_argument("--uniform-mask", action="store_true")
    args = p.parse_args()
    need(args.action in ("time","audit") or not args.proof, "Unexpected proof")
    need(args.action != "time" or args.proof, "Timing requires the command check")
    ids, expected = identities(args), reference()
    if args.action == "preflight":
        inspect(args.source, ids)
        print("PASS launcher, document, GGUF and server", args.server_sha)
        return
    proof = args.proof.read_bytes() if args.proof else None
    if args.action != "audit":
        collect(args, ids, expected, proof)
    doc = json.loads(args.out.read_bytes())
    validate(doc, ids, expected, proof)
    for row in doc["runs"]:
        print(row["arm"], row["exit"], row["report"]["chat"]["timings"]["prompt_n"],
              repr(row["stdout"]), row["status"])
    for key, result in doc["summary"].items():
        print(key,json.dumps(result,sort_keys=True))
    print("PASS", digest(args.out))


if __name__ == "__main__":
    main()
