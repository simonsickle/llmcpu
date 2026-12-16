"""Run or audit warm JSON schema extraction on one CPU slot."""
import argparse
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

import protocol as p

ROOT = p.HERE.parents[1]


def load_runtime(repo, model_arg):
    scripts = repo / "scripts"
    manifest = p.read(p.HERE / "launcher.json")
    for name, code in manifest.items():
        p.require(p.file_sha(scripts / name) == code, "Use bundle83 launch helpers: " + name)
    native = p.read(p.HERE / "native.json")
    hashes = {k:p.file_sha(repo / k) for k in native["before"]}
    p.require(hashes in (native["before"], native["after"]), "Unexpected source snapshot")
    sys.path.insert(0, str(scripts))
    import local
    for name in manifest:
        loaded = sys.modules[Path(name).stem]
        p.require((scripts / name).samefile(loaded.__file__), "Mixed launcher: " + name)
    model = local.resolve_model(str(model_arg) if model_arg else p.ALIAS)
    p.require(model.name == p.GGUF and model.stat().st_size == 639446688, "Wrong model")
    # The holdout is an exact projection of the release's public registry.
    inventory = ["Alias\tRepository\tFilename\tBytes"]
    for alias, size in local.fetch_desktop.SINGLE_FILE_BYTES.items():
        org, _, files = local.fetch_desktop.PACKAGES[alias]
        inventory.append("\t".join((alias, org, next(iter(files)), str(size))))
    p.equal((p.HERE/"inventory.tsv").read_text(encoding="utf-8").splitlines(), inventory, "Inventory differs")
    return local, model


def placement(client, binary, model, arm):
    p.require(os.path.samefile(binary, f"/proc/{client.pid}/exe"), "Unexpected server")
    props = client.json("/props")
    p.require(os.path.samefile(model, props["model_path"]) and props["total_slots"] == 1 and
              props["default_generation_settings"]["n_ctx"] == 2048, "Model or slot count")
    slots = client.json("/slots")
    p.require(len(slots) == 1, "Expected one slot")
    row = {k:v for k,v in slots[0].items() if k in ("id","n_ctx","is_processing","speculative")
           or k.startswith("llmcpu_")}
    p.equal(row, p.slot_expected(arm), "No matching native prefix capability")
    return row


def observations(client, run):
    events = client.evidence
    run["mapped"] = any("CPU_Mapped model buffer size" in s for s in events) and not any(
        "CPU_REPACK" in s or "using device CUDA" in s for s in events)
    run["kernels"] = sorted({s for s in events if s.startswith("llmcpu ") and
                              any(k in s for k in ("AVX", "VNNI", "rollback"))})
    run["head"] = [s for s in events if s.startswith("llmcpu checked grammar head ")]
    run["order"] = [s for s in events if s.startswith("llmcpu verification order ")]
    stream = iter(s for s in events if s.startswith(p.EVENTS))
    for row in run["trials"]:
        ids = []
        lines = row["events"] = []
        while len(ids) < row["timings"]["predicted_n"]:
            line = next(stream, None)
            p.require(line is not None, "Missing delivery trace")
            lines.append(line)
            if line.startswith(p.DELIVER):
                ids.append(int(line[len(p.DELIVER):]))
        row["output_sha256"] = p.digest(ids)
        row["verified_batches"] = [int(s.split()[-1]) for s in lines if s.startswith("llmcpu verified batch ")]
    p.require(next(stream, None) is None, "Trailing target events")


def launch(rt, cfg, arm, groups, run, prior=None):
    local, binary, model = rt
    proof = prior is None
    policy, kind = arm.split("-")
    env = {k:v for k,v in os.environ.items() if not k.startswith(("LLMCPU_", "GGML_", "LLAMA_"))}
    env.update(p.settings(arm, cfg["avx2"], proof))
    start = subprocess.Popen

    def capture(cmd, *args, **kwargs):
        p.require(cmd[:3] == [str(binary), "-m", str(model)] and "launch" not in run, "Wrong server command")
        flags = list(cmd[3:])
        flags[flags.index("--port")+1] = "PORT"
        selected = {k:v for k,v in kwargs["env"].items() if k.startswith("LLMCPU_")}
        run["launch"] = dict(flags=flags, env=selected)
        p.equal(run["launch"], p.launch_settings(arm, cfg["avx2"], proof), "Unexpected flags or environment")
        return start(cmd, *args, **kwargs)

    run.update(arm=arm, trials=[])
    tasks = p.fixtures(cfg["profile"])
    with (patch.dict(os.environ, env, clear=True),
          patch.object(local, "runtime", return_value=binary),
          patch.object(subprocess, "Popen", capture),
          local.running(model, "cpu", 3, 2048, mask="0x15", weights="mapped", bench=True,
                        record_ids=True, extra=("-lv", "4"), batch_threads=3, batch_mask="0x15",
                        ubatch_size=512 if policy=="default" else 256,
                        draft=None if kind=="direct" else "schema", draft_tokens=15) as c):
        p.require(c.checkpoints_disabled and c.weights == "mapped", "Uncontrolled prompt checkpoints")
        run.update(batch=c.batch, slot=placement(c, binary, model, arm), setup_s=c.setup)
        # Inspect all templates before any warm-up, separate from timed requests.
        inputs = {}
        for name in dict.fromkeys(name for name, _ in p.turns(arm, groups)):
            task = tasks[name]
            rendered = c.json("/apply-template", local.chat_template(
                c, task["messages"], False, task["schema"]))["prompt"]
            ids = c.json("/tokenize", dict(content=rendered, add_special=True, parse_special=True))["tokens"]
            p.require(ids and len(ids)+task["steps"]+2 <= 2048, "Request exceeds context")
            inputs[name] = ids
        for name, reuse in p.turns(arm, groups):
            task = tasks[name]
            reply = local.chat(c, task["messages"], task["steps"], display=False, cache=reuse,
                               schema=task["schema"], record_limit=True)
            trial = dict(name=name, case="list" if task["schema"] else "plain", steps=task["steps"],
                         reuse=reuse, prompt_ids=inputs[name], input_sha256=p.digest(inputs[name]),
                         grade=p.grade(reply, task), **reply)
            run["trials"].append(trial)
        masks = set()
        for task in Path(f"/proc/{c.pid}/task").iterdir():
            try:
                masks.add(tuple(sorted(os.sched_getaffinity(int(task.name)))))
            except ProcessLookupError:
                continue
        run["masks"] = sorted(map(list, masks))
    observations(c, run)
    p.check_run(cfg, run, arm, groups, prior)
    print(arm, *[(r["name"], r["timings"]["cache_n"], r["timings"]["predicted_n"],
                  r["grade"]["values_ok"]) for r in run["trials"][1:-1]], flush=True)


def run_live(args, report):
    p.require(sys.platform == "linux" and sorted(os.sched_getaffinity(0)) == p.CPU,
              "Use Linux taskset -c 0,2,4")
    repo = args.repo.resolve(strict=True)
    local, model = load_runtime(repo, args.model)
    binary = args.binary.resolve(strict=True)
    files = [model, binary, *(p.HERE/name for name in p.MATERIAL)]
    def snapshot():
        return [(s.st_dev,s.st_ino,s.st_mtime_ns,s.st_size) for s in (f.stat() for f in files)]
    before = snapshot()
    binary_sha = p.file_sha(binary)
    p.require(not args.server_sha or args.server_sha == binary_sha, "Unexpected server digest")
    p.require(p.file_sha(model) == p.MODEL_HASH, "Wrong GGUF digest")
    rt = local, binary, model

    if args.phase == "proof":
        cfg = p.metadata(args.rows, args.square, args.draft, args.avx2, binary_sha)
        report.update(config=cfg, runs={})
        for arm in p.arms(cfg["draft"]):
            groups = cfg["queues"] if arm.startswith(("partial-", "blocks-")) else cfg["queues"][:1]
            record = report["runs"][arm] = {}
            launch(rt, cfg, arm, groups, record)
        _, report["summary"] = p.check_proof(cfg, report["runs"])
    else:
        doc = p.read(args.proof)
        raw = doc["config"]
        cfg = p.metadata(raw["profile"], raw["square"], raw["draft"], raw["avx2"], binary_sha)
        prior, summary = p.proof_reference(doc, cfg)
        kind = args.draft
        p.require("partial-"+kind in prior, "Requested drafter absent from proof")
        p.eligible(summary, kind, args.baseline)
        report.update(config=cfg, proof_sha256=p.file_sha(args.proof), draft=kind, baseline=args.baseline,
                      rounds=args.rounds, pairs=[])
        for rnd, order, tasks in p.time_schedule(cfg, kind, args.baseline, args.rounds):
            pair = dict(round=rnd, order=order, cases=tasks, runs={})
            report["pairs"].append(pair)
            for arm in order:
                print(f"pair {rnd}/{args.rounds}", flush=True)
                record = pair["runs"][arm] = {}
                launch(rt, cfg, arm, [tasks], record, prior[arm])
        p.require(p.file_sha(args.proof) == report["proof_sha256"], "Changed prerequisite proof")
        report["summary"] = p.time_summary(cfg, prior, summary, report)
    p.require(before == snapshot() and sorted(os.sched_getaffinity(0)) == p.CPU, "Changed launch inputs")


def review(report, proof=None):
    p.require(report["verified"] is True, "Unverified record")
    raw = report["config"]
    cfg = p.metadata(raw["profile"], raw["square"], raw["draft"], raw["avx2"], raw["server_sha256"])
    p.equal(raw, cfg, "Protocol or source changed")
    if report["phase"] == "proof":
        p.require(proof is None, "A proof is self-contained")
        _, summary = p.proof_reference(report, cfg)
    else:
        p.require(report["phase"] == "timing" and proof and p.file_sha(proof) == report["proof_sha256"],
                  "Pass the original --proof to verify timing")
        prior, reference = p.proof_reference(p.read(proof), cfg)
        summary = p.time_summary(cfg, prior, reference, report)
        p.equal(summary, report["summary"], "Invalid timing summary")
    return summary


def publish(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(report, allow_nan=False, separators=(",", ":"))+"\n").encode()
    if path.suffix == ".gz":
        data = gzip.compress(data, compresslevel=4, mtime=0)
    with tempfile.NamedTemporaryFile(dir=path.parent) as stage:
        stage.write(data)
        stage.flush()
        os.fsync(stage.fileno())
        os.link(stage.name, path)


def display(phase, summary):
    if phase == "proof":
        for name, report in summary.items():
            print(name, json.dumps({k:v for k,v in report.items() if k!="checks"}, sort_keys=True))
    else:
        print(json.dumps(summary, sort_keys=True))


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="phase", required=True)
    control = argparse.ArgumentParser(add_help=False)
    control.add_argument("--repo", type=Path, default=ROOT/"local-runs/index-check/resident84")
    control.add_argument("--binary", type=Path, default=ROOT/"build/resident84/llama-server")
    control.add_argument("--server-sha")
    control.add_argument("--model", type=Path)
    control.add_argument("--out", type=Path, required=True)
    proof = actions.add_parser("proof", parents=[control])
    proof.add_argument("--rows", choices=p.PROFILES, required=True)
    proof.add_argument("--draft", choices=("schema", "probe", "both"), default="probe")
    proof.add_argument("--square", action="store_true")
    proof.add_argument("--avx2", action="store_true")
    timer = actions.add_parser("timing", parents=[control])
    timer.add_argument("--proof", type=Path, required=True)
    timer.add_argument("--draft", choices=("schema","probe"), default="probe")
    timer.add_argument("--baseline", choices=("fresh","blocks"), default="fresh")
    timer.add_argument("--rounds", type=int, choices=(2,4,8), default=4)
    audit = actions.add_parser("audit")
    audit.add_argument("report", type=Path)
    audit.add_argument("--proof", type=Path)
    args = parser.parse_args()
    if args.phase == "audit":
        doc = p.read(args.report)
        display(doc["phase"], review(doc, args.proof))
        print("PASS", p.file_sha(args.report))
        return
    suffix = ".json.gz" if args.out.suffix == ".gz" else ".json"
    p.require(args.out.name.endswith(suffix), "Use .json or .json.gz")
    rejected = args.out.with_name(args.out.name[:-len(suffix)] + ".rejected" + suffix)
    p.require(not any(os.path.lexists(f) for f in (args.out, rejected)), "Choose fresh output names")
    doc = dict(phase=args.phase, verified=False)
    try:
        run_live(args, doc)
        doc["verified"] = True
        summary = review(doc, getattr(args, "proof", None))
    except Exception as exc:
        doc.update(verified=False, error=f"{type(exc).__name__}: {str(exc)[:500]}")
        publish(rejected, doc)
        print("REJECT", rejected, doc["error"], file=sys.stderr)
        return 1
    publish(args.out, doc)
    display(args.phase, summary)
    print("PASS", p.file_sha(args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
