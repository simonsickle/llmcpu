"""Launch the actual one-slot batch_prompts.py CLI on eight directory requests or a separate chat smoke."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time

import validate as v
from validate import need


def file_sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_sources(root, profile):
    for name, expected in v.sources(profile).items():
        path = root / name
        need(path.is_file() and file_sha256(path) == expected, "Changed source or fixture " + name)


def questions(root, profile, smoke):
    check_sources(root, profile)
    fixture = runpy.run_path(str(root / v.SCENARIOS))
    need(fixture["SOURCE"].resolve() == (root / v.STAFF).resolve(), "Unexpected staff fixture")
    return v.payload(fixture["documents"](), smoke)


def files(root, meta):
    # Mirror the alias lookup and Linux CPU executable preference in the pinned
    # scripts/local.py. The child itself checks the model path via /props.
    model = meta["model_file"]
    matches = {p.resolve(strict=True) for directory in (root/"models", Path.home()/".lmstudio/models")
               for p in directory.rglob(model) if p.is_file()}
    need(len(matches) == 1, "Expected exactly one matching GGUF")
    path = matches.pop()
    need(path.name == model and path.stat().st_size == meta["model_bytes"], "Wrong model or size")
    server = root/"build/desktop/bin/llama-server"
    if not server.is_file():
        server = root/"build/linux/bin/llama-server"
    need(server.is_file() and os.access(server, os.X_OK), "Missing bundled Linux CPU server")
    return {"model": path, "server": server.resolve(strict=True),
            **{name: (root/name).resolve(strict=True) for name in meta["source_sha256"]}}


def identity(path):
    st = path.stat()
    return path, st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def snapshot(root, meta):
    need(sorted(os.sched_getaffinity(0)) == v.CPUS, "Run under taskset -c 0,2,4")
    return {k: identity(p) for k, p in files(root, meta).items()}


def check_launch(root, meta, initial):
    need(snapshot(root, meta) == initial, "File identity changed before launch")
    expected = {"server": meta["server_sha256"], "model": meta["model_sha256"], **meta["source_sha256"]}
    for name, checksum in expected.items():
        need(file_sha256(initial[name][0]) == checksum, "Unexpected SHA-256 for " + name)
    need(snapshot(root, meta) == initial, "Files changed during digest checks")


def environment():
    return {k: value for k, value in os.environ.items()
            if not k.startswith(("PYTHON", "LLMCPU_", "GGML_", "LLAMA_"))}


def trial(root, meta, arm, pair, stdin, env):
    cmd = [sys.executable, *v.command(meta, arm)]
    if not meta["smoke"]:
        start = time.perf_counter_ns()
    result = subprocess.run(cmd, cwd=root, env=env, input=stdin, capture_output=True, timeout=900)
    elapsed = None if meta["smoke"] else time.perf_counter_ns() - start
    need(result.returncode == 0 and not result.stderr,
         f"CLI status {result.returncode}, stderr {result.stderr[-1500:].decode(errors='replace')}")
    rows = v.parse(result.stdout, meta)
    return rows, result.stdout, v.launch(meta, arm, pair, result.stdout, elapsed)


def run(root, meta):
    need(sys.platform == "linux" and sys.version_info >= (3, 11), "Use Python 3.11+ on Linux")
    stdin = questions(root, meta["profile"], meta["smoke"])
    initial = snapshot(root, meta)
    env = environment()
    baseline = None
    launches = []
    for i, pair in enumerate(v.order(meta["smoke"]), 1):
        for arm in pair:
            check_launch(root, meta, initial)
            rows, raw, record = trial(root, meta, arm, i, stdin, env)
            need(snapshot(root, meta) == initial, "Files or worker affinity changed during launch")
            if baseline is None:
                baseline = raw
            need(baseline == raw, "Output differs from first recompute command")
            launches.append(record)
            result = "smoke" if meta["smoke"] else f"{record['elapsed_ns']/1e9:.3f}s"
            print(meta["model"], i, arm, result, len(rows), "answers", record["stdout_sha256"], flush=True)
    doc = dict(meta=meta, answers=rows, launches=launches, summary=v.summarize(rows, launches, meta["smoke"]))
    v.verify(doc, meta["server_sha256"], meta["profile"])
    return doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("alias", choices=v.MODELS)
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--server-sha", required=True, help="Expected SHA-256 of the resolved Linux CPU server")
    parser.add_argument("--profile", choices=v.PROFILES, default="dense53", help="Pinned script set")
    parser.add_argument("--steps", type=int, default=v.STEPS, choices=[v.STEPS])
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--raw", action="store_true", help="Use the plain directory prompts")
    modes.add_argument("--smoke", action="store_true", help="Only the two untimed chat commands")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--proof", type=Path, help="Matching directory score proof for dense --raw")
    args = parser.parse_args()
    if args.profile!="dense53":
        parser.error("Use the frozen dense53 profile.")
    if args.raw and args.alias in ("qwen2.5-1.5b","qwen3-4b"):
        if not args.proof:
            parser.error("Dense raw command verification requires --proof with the matching directory score report.")
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
        import denseproof
        denseproof.bind(v,args.proof,args.alias,args.server_sha)
    elif args.proof:
        parser.error("Only dense --raw consumes a directory proof.")
    need(args.out.parent.is_dir() and not args.out.exists(), "Use a new report path in an existing directory")
    meta = v.metadata(args.alias, args.raw, args.smoke, args.server_sha, args.profile)
    doc = run(args.repo.resolve(strict=True), meta)
    data = (json.dumps(doc, indent=2, allow_nan=False) + "\n").encode("utf8")
    v.verify(v.decode(data), args.server_sha, args.profile)
    with args.out.open("xb") as f:
        f.write(data)
    print(v.digest(data), json.dumps(doc["summary"], allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
