"""Verify single-slot GPT-OSS chat and final-channel continuation against frozen b13171 scores."""
from argparse import ArgumentParser
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256, file_digest
from io import StringIO
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p/"results/desktop/document-alignment/staff.csv").is_file())
DOC = ROOT / "results/desktop/batching/prefix-blocks/gpt-oss"
PROOFS = {
    "chat": "524e4ec3b73e0268569eb11b2caeb6f6a3f49a47a303c11996a0636f6c5dfce2",
    "final": "abd871da1c12f2c21e15b1804f34d21472c91e316552dd92c0dab3afc56b4202",
}
SOURCES = {
    "batch_prompts": "617f464dda255f98babe41840a6849f3765a72fe312856a132c4da89a3d1b8c6",
    "oss_answer": "508bf722769ea0a5877e62edfc73680405aa458dd43a32d68a4e2a8ade4eeab3",
    "local": "80afc43765a4f777fb9489c6d0398cb26928763b9a5db77757da891b730579a5",
    "cpu_cache": "8e6174a2281fa8db74a1c603a30014f1837f193cf65d0f8edfad22e7b66c81e2",
    "fetch_desktop": "92872b9b06cd8556046de4f1c460f2d6c325c421e41387b6bb5664cf1b0d3034",
    "prefix_cache": "d89acbd3b9c8121a1fb27af67a48c93b0fa0f7c0651ab4783050b54d143de423",
    "prepare_dense": "341e9f8d2a5c1bdae0496e96bbbdcd0960bd8121b70d35b51e8cde56b19fd9ee",
    "prepare_palette": "6faed31ced6fcec6cc2953891a37f1f9b3d234ee6935f7dd259b84280b3a51ac",
    "prepare_projection": "da5f9ce843936682e76774821ceafdd3f2f1aa2b20781da1aebc90d26fbe661b",
    "prepare_screen": "8425d294d936715ab0f3d1813a86cfeb089ac7117efad5e978e0e2ec8241e770",
    "weight_cache": "7c52c2ccf9629338d40dfe12a11418dc0d33ade3ef4bf64611b64aac5bef55d6",
}
VALIDATOR = "e4e38e119d14e734dc70b42e84bab8bf4845238a1ac2f9f5244dd84f6df31b1a"
FLAGS = """--offline --no-mmproj --no-webui --host 127.0.0.1 --port PORT --parallel 1 -c 2048 -t 3 -tb 3
--fit off --no-context-shift --reasoning off --no-cache-prompt --ubatch-size 256 --batch-size 2048
--cont-batching --no-kv-unified --threads-http 2 --slots --ctx-checkpoints 0 --cache-ram 0 -ngl 0
--device none --cpu-mask 0x15 --cpu-mask-batch 0x15 --load-mode mmap --no-repack --no-warmup
-lv 4 --no-log-prefix --no-log-timestamps""".split()
PROFILES = {"chat": (339, 18, 96), "short": (339, 4, 4), "final": (349, 2, 96)}
ANSWERS = ((17, "2"), (20, "5"), (22, "7"))
MARKERS = [200002, 200012, 200006, 200005, 200008, 200007, 200003, 199999]
CPUS = [0, 2, 4]
MODES = ("recompute", "reuse")


class Invalid(Exception):
    """Only fixed labels and row ordinals can be printed."""


def need(ok, label):
    if not ok:
        raise Invalid(label)


def sha(raw):
    return sha256(raw).hexdigest()


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def match(actual, expected, label):
    need(encode(actual) == encode(expected), label)


def read(path, pin):
    data = path.read_bytes()
    need(sha(data) == pin, "unexpected input " + path.name)
    return data


read(DOC/"commands/validate.py", VALIDATOR)
sys.path.insert(0, str(DOC/"commands"))
import validate as v
from validate import gate, a


def reference(profile):
    # Each archive already contains original, recompute and reuse launches.
    # Derive fresh targets only from the unmodified Original arm.
    kind = "final" if profile == "final" else "chat"
    path = DOC/f"integrated/raw/ossblocks58-{kind}.json"
    staff = ROOT/a.FIXTURE
    doc, pin = gate.validate(path, staff)
    need(pin == PROOFS[kind] and doc["result"]["passed"], "score reference")
    plans = v.cases.plans(kind, doc["inputs"], staff)
    rows, faults = gate.trace(doc["launches"][0], "original", plans, False, a.digest(doc["inputs"]))
    need(not faults and len(rows) == 3, "reference rows")
    count, n, _ = PROFILES[profile]
    for i, (row, plan, inp) in enumerate(zip(rows, plans, doc["inputs"], strict=True)):
        need(row["tokens"][-2:] == [ANSWERS[i][0], MARKERS[0]], "expected final token and stop")
        row["prompt"] = plan[0]
        row["rendered"] = inp["rendered"]
        row["tokens"] = row["tokens"][:n]
        row["scores"] = row["scores"][:n]
        need(len(row["prompt"]) == count and len(row["scores"]) == len(row["tokens"]) == n,
             "score reference shape")
    return v.payload("chat", staff), rows, pin


def expected_stdout(profile):
    count, n, _ = PROFILES[profile]
    short = profile == "short"
    return "".join(json.dumps(dict(id=key, response=None if short else value, stop="limit" if short else "eos",
                                    prompt_tokens=count, generated_tokens=n,
                                    answer_status="limit" if short else "complete")) + "\n"
                   for key, (_, value) in zip(v.NAMES["chat"], ANSWERS, strict=True)).encode()


def command(profile, mode):
    return [v.MODEL, "--threads", "3", "--mask", "0x15", "--slots", "1", "--ctx", "2048", "--weights",
            "mapped", "--steps", str(PROFILES[profile][2]), "--"+mode+"-prefix"] + (
            ["--answer-only"] if profile == "final" else [])


def schedule(rows, profile, mode):
    # Position, graph geometry and the entire score vector are checked
    # for each delivery. Only the digests are retained in the record.
    events, public = [], []
    for i, row in enumerate(rows):
        ids = row["prompt"]
        output = row["tokens"]
        credit = 0
        if i and mode == "reuse":
            prior = rows[i-1]
            common, _, credit = gate.credit(prior["prompt"], prior["tokens"], ids)
            need(credit == 256, "unexpected reference cache")
            events.append(f"{gate.MARK}{common} {len(prior['prompt'])} {len(ids)} {credit}")
        for j, (t, score) in enumerate(zip(output, row["scores"], strict=True)):
            pos = len(ids)-1+j
            start, pp = (credit, 1) if j == 0 else (pos, 0)
            count = pos+1-start
            events.extend([f"llmcpu slots view 0 {count} 0 {start} {pp} 1 {count*pp}",
                           f"llmcpu slots scores 0 {pos} {pp} {a.WIDTH} {score}",
                           f"llmcpu delivered {t}"])
        public.append(dict(i=i, prompt_sha256=a.digest(ids), prompt_tokens=len(ids), evaluated=len(ids)-credit,
                           cached=credit, generated=len(output), output_sha256=a.digest(output),
                           stop="limit" if profile == "short" else "eos", scores=row["scores"],
                           detokenized=int(profile != "short")))
    return events, public


def arm(profile, mode, rows):
    trace, records = schedule(rows, profile, mode)
    return dict(command=command(profile, mode), flags=FLAGS, masks=[CPUS],
                controls=dict(a.CONTROLS, LLMCPU_PREFIX_BLOCKS="1", LLMCPU_PREFIX_OSS=v.MODEL),
                kv_cells=[2048, 512], ops=sorted(a.OPS), rows=records, trace_sha256=a.digest(trace),
                stdout_sha256=sha(expected_stdout(profile)))


def document(profile, binary, data, rows, pin):
    need(re.fullmatch("[0-9a-f]{64}", binary), "server SHA-256")
    return dict(profile=profile, driver=sha(Path(__file__).read_bytes()), server=binary,
                reference_sha256=pin, validator=VALIDATOR, source=SOURCES, model=a.MODEL,
                stdin_sha256=sha(data), fp32_per_arm=sum(len(r["tokens"]) for r in rows) * a.WIDTH,
                arms={mode:arm(profile, mode, rows) for mode in MODES})


def inspect(raw, profile, server):
    plan = document(profile, server, *reference(profile))
    need(encode(plan) + b"\n" == raw, "changed observation or inputs")
    return plan


def selected_cli(base, *, repo):
    scripts = base/"scripts"
    scripts.mkdir()
    for key, pin in SOURCES.items():
        name = key+".py"
        (scripts/name).write_bytes(read(repo/"scripts"/name, pin))
    return scripts


def launch(profile, mode, data, rows, expected, bp, local, model, server):
    from os.path import samefile
    spawn, old_http, trace = subprocess.Popen, local.Client.json, local.trace_evidence
    controls = dict(PATH=os.environ["PATH"], LC_ALL="C.UTF-8", OPENBLAS_NUM_THREADS="1",
                    TMPDIR="/dev/shm", PYTHONDONTWRITEBYTECODE="1", LLMCPU_AVX512="1", LLMCPU_VNNI="1")
    inputs = [a.parse(line) for line in data.splitlines()]
    steps = PROFILES[profile][2]
    seen, decoded = [], []
    charts = []
    traces = []
    events, _ = schedule(rows, profile, mode)
    launches = []
    recorded = dict(rows=[])

    def start(cmd, *args, **kw):
        need(not launches and samefile(cmd[0], server) and samefile(cmd[2], model), "server or model lookup")
        cmd = [*cmd, "-lv", "4", "--no-log-prefix", "--no-log-timestamps"]
        flags = cmd[3:]
        flags[flags.index("--port")+1] = "PORT"
        match(flags, expected["flags"], "server launch flags")
        env = kw["env"]
        env.update(LLMCPU_TEST_IDS="1", LLMCPU_TEST_SLOT_LOGITS="1")
        active = {k:value for k,value in env.items() if k.startswith(("LLMCPU_", "GGML_", "LLAMA_ARG_"))}
        match(active, expected["controls"], "CPU controls")
        recorded.update(controls=active, flags=flags)
        need(os.fstat(kw["stdout"].fileno()).st_nlink == 0 and kw["stdout"] is kw["stderr"], "native log")
        child = spawn(cmd, *args, **kw)
        launches.append(child.pid)
        return child

    def scratch():
        return os.fdopen(os.memfd_create("oss-scores", os.MFD_CLOEXEC), "w+b")

    def observe(raw):
        if sys.exc_info()[0] is not None:
            return []
        logs = trace(raw)
        need(any("CPU_Mapped model buffer size" in s for s in logs) and
             not any("CPU_REPACK" in s or "using device CUDA" in s for s in logs), "CPU mapping")
        match(sorted(set(logs) & a.OPS), expected["ops"], "operator coverage")
        cells = [int(n) for n in re.findall(rb"creating\s+(?:non-)?SWA KV cache, size = ([0-9]+) cells", raw)]
        match(cells, expected["kv_cells"], "original SWA cache")
        recorded.update(kv_cells=cells, ops=sorted(set(logs) & a.OPS))
        actual = [line for line in logs if line.startswith((gate.MARK, "llmcpu slots ", "llmcpu delivered "))]
        for j, (got, want) in enumerate(zip(actual, events)):
            need(got == want, f"slot view, prefix, score or delivery at event {j}")
        need(len(actual) == len(events), "event count")
        traces.append(a.digest(actual))
        scores = iter(s.split()[-1] for s in actual if s.startswith("llmcpu slots scores "))
        for record in recorded["rows"]:
            record["scores"] = [next(scores) for _ in range(record["generated"])]
        need(next(scores, None) is None, "extra score rows")
        recorded["trace_sha256"] = traces[0]
        return []

    def http(client, route, payload=None):
        i = len(seen)
        if route == "/detokenize":
            need(i > 0 and profile != "short" and i-1 == len(decoded), "unexpected answer body")
            match(payload, {"tokens":[ANSWERS[i-1][0]]}, "non-final decode")
        if route == "/completion":
            goal = dict(prompt=rows[i]["prompt"], n_predict=steps, ignore_eos=False,
                        temperature=0, seed=1, id_slot=0, return_tokens=True,
                        cache_prompt=mode == "reuse" and i > 0)
            match(payload, goal, "input IDs and completion settings")
        if route == "/apply-template":
            need(i == len(charts), "template order")
            match(payload, local.chat_template(client, local.user_turn([], inputs[i]["prompt"]), profile == "final"),
                  "prompt channel")
        result = old_http(client, route, payload)
        if route == "/slots":
            need(launches == [client.pid] and samefile(server, f"/proc/{client.pid}/exe"), "running executable")
            masks = set()
            for task in Path(f"/proc/{client.pid}/task").iterdir():
                try:
                    masks.add(tuple(sorted(os.sched_getaffinity(int(task.name)))))
                except ProcessLookupError:
                    continue
            match(sorted(masks), expected["masks"], "worker placement")
            recorded["masks"] = [list(t) for t in sorted(masks)]
            fields = ["id","is_processing","n_ctx","speculative","llmcpu_prefix_block","llmcpu_prefix_oss"]
            match([{k:s.get(k) for k in fields} for s in result], [dict(gate.slot(mode), id=0)], "slot metadata")
        elif route == "/props":
            need(samefile(result["model_path"], model), "loaded model")
        elif route == "/apply-template":
            need(result["prompt"] == rows[i]["rendered"], "prompt template")
            charts.append(i)
        elif route == "/completion":
            rec = expected["rows"][i]
            t = result["timings"]
            settings = result["generation_settings"]
            need(settings["temperature"] == 0 and settings["n_predict"] == steps and settings["seed"] == 1 and
                 not settings["backend_sampling"] and not settings["stream"] and not settings["ignore_eos"] and
                 not settings["n_probs"] and not t.get("draft_n") and not t.get("draft_n_accepted"), "sampler")
            need(rec["stop"] == result["stop_type"] and result["tokens_evaluated"] == rec["prompt_tokens"] and
                 result["tokens_cached"] == rec["prompt_tokens"] + rec["generated"] - 1 and
                 t["cache_n"] == rec["cached"] and t["prompt_n"] == rec["evaluated"] and
                 t["predicted_n"] == result["tokens_predicted"] == rec["generated"], "row counts")
            match(result["tokens"], rows[i]["tokens"], "changed generated IDs")
            recorded["rows"].append(dict(i=i, prompt_sha256=a.digest(payload["prompt"]),
                                         prompt_tokens=result["tokens_evaluated"], evaluated=t["prompt_n"],
                                         cached=t["cache_n"], generated=t["predicted_n"],
                                         output_sha256=a.digest(result["tokens"]), stop=result["stop_type"],
                                         detokenized=0))
            seen.append(i)
        elif route == "/detokenize":
            need(result["content"] == ANSWERS[i-1][1], "incorrect final value")
            recorded["rows"][i-1]["detokenized"] += 1
            decoded.append(i-1)
        else:
            need(route == "/tokenize", "unexpected endpoint")
        return result

    args = [str(bp.__file__), *command(profile, mode)]
    out = StringIO()
    with (redirect_stderr(StringIO()), redirect_stdout(out), patch.object(sys, "argv", args),
          patch.object(sys, "stdin", StringIO(data.decode())), patch.dict(os.environ, controls, clear=True),
          patch.object(subprocess, "Popen", start), patch.object(local.tempfile, "TemporaryFile", scratch),
          patch.object(local.Client, "json", http), patch.object(local, "trace_evidence", observe)):
        bp.main()
    need(charts == seen == [0, 1, 2] and decoded == ([] if profile == "short" else seen), "missing observation")
    need(traces == [expected["trace_sha256"]], "native trace")
    need(out.getvalue().encode() == expected_stdout(profile), "CLI final records")
    recorded.update(command=args[1:], stdout_sha256=sha(out.getvalue().encode()))
    match(recorded, expected, "live arm readback")
    return recorded


def verify_files(repo):
    for key, pin in SOURCES.items():
        read(repo/"scripts"/(key+".py"), pin)


def run(args, source, plan):
    import fcntl
    data, rows, _ = source
    server = args.server.resolve(strict=True)
    model = args.model.resolve(strict=True)
    need(model.name == v.FILENAME and model.stat().st_size == a.BYTES, "model name or size")
    paths = (model, server, Path(__file__), *(args.repo/"scripts"/(k+".py") for k in SOURCES))

    def state():
        return [(st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_dev, st.st_ino)
                for st in (p.stat() for p in paths)]

    def same():
        need(sorted(os.sched_getaffinity(0)) == CPUS, "CPU assignment")
        need(state() == initial, "source, model or binary drift")

    initial = state()
    same()
    with (model.open("rb") as gguf, server.open("rb") as binary,
          tempfile.TemporaryDirectory(dir="/dev/shm") as tmp):
        fcntl.flock(gguf, fcntl.LOCK_EX | fcntl.LOCK_NB)
        need(file_digest(gguf, "sha256").hexdigest() == a.MODEL, "model digest")
        need(file_digest(binary, "sha256").hexdigest() == args.server_sha, "server digest")
        base = Path(tmp)
        scripts = selected_cli(base, repo=args.repo)
        (base/"models").mkdir()
        (base/"models"/v.FILENAME).symlink_to(model)
        bindir = base/"build/linux/bin"
        bindir.mkdir(parents=True)
        (bindir/"llama-server").symlink_to(server)
        sys.path.insert(0, str(scripts))
        import batch_prompts as bp
        import local, oss_answer
        need(all(Path(mod.__file__).parent == scripts for mod in (bp, local, oss_answer)), "module roots")
        captured = {}
        for mode in MODES:
            same()
            captured[mode] = launch(args.profile, mode, data, rows, plan["arms"][mode], bp, local, model, server)
            same()
        verify_files(scripts.parent)
        verify_files(args.repo)
        match(captured, plan["arms"], "two-policy agreement")
        return dict(plan, arms=captured)


def show(doc, raw):
    print("PASS", doc["profile"], doc["fp32_per_arm"], "FP32 comparisons per policy")
    for mode in MODES:
        record = doc["arms"][mode]
        print(mode, [r["cached"] for r in record["rows"]], record["stdout_sha256"])
    print("SHA256", sha(raw))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "run", "audit"))
    parser.add_argument("--profile", choices=tuple(PROFILES), required=True)
    parser.add_argument("--server-sha", required=True)
    parser.add_argument("--repo", type=Path, default=ROOT/"local-runs/index-check/bundle83")
    parser.add_argument("--server", type=Path, default=ROOT/"build/bundle76/llama-server")
    parser.add_argument("--model", type=Path, default=ROOT/"models"/v.MODEL/v.FILENAME)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    if args.action == "preflight":
        verify_files(args.repo)
        plan = document(args.profile, args.server_sha, *reference(args.profile))
        print("PREFLIGHT", plan["profile"], plan["fp32_per_arm"], "expected FP32 comparisons per arm")
        return
    need(args.out is not None, "pass --out")
    if args.action == "audit":
        raw = args.out.read_bytes()
    else:
        need(not os.path.lexists(args.out) and args.out.parent.is_dir(), "supply a fresh path")
        verify_files(args.repo)
        source = reference(args.profile)
        plan = document(args.profile, args.server_sha, *source)
        raw = encode(run(args, source, plan)) + b"\n"
        inspect(raw, args.profile, args.server_sha)
        with args.out.open("xb") as stream:
            stream.write(raw)
    show(inspect(raw, args.profile, args.server_sha), raw)


if __name__ == "__main__":
    try:
        main()
    except BaseException as exc:
        import traceback
        msg = str(exc) if isinstance(exc, Invalid) else type(exc).__name__
        location = [Path(f.filename).name + "@" + str(f.lineno) for f in traceback.extract_tb(exc.__traceback__)[-5:]]
        print("FAIL", msg, *location, file=sys.stderr)
        sys.exit(1)
