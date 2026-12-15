"""Time complete CLI processes and the arrival of each JSONL answer under both prefix schedules."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import selectors
import signal
import subprocess
import sys
import time

import audit
from audit import need


def file_sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def source_paths(repo, questions, m):
    return {name: (questions if name == audit.QUESTIONS else repo / name).resolve(strict=True)
            for name in m["source_sha256"]}


def stdin_data(repo, questions, m):
    for name, path in source_paths(repo, questions, m).items():
        need(path.is_file() and file_sha256(path) == m["source_sha256"][name], f"Unexpected {name}")
    fixture = runpy.run_path(str(questions))
    need(fixture["SOURCE"].resolve() == (repo / audit.STAFF).resolve(), "Wrong directory data")
    return audit.input_data(fixture["documents"]())


def runtime(paths, m):
    # Mirror the real alias and CPU executable lookup. local.py resolves
    # its own source even when a private candidate links that module.
    root = paths[audit.LOCAL].parents[1]
    name = m["model_file"]
    models = {p.resolve(strict=True) for folder in (root/"models", Path.home()/".lmstudio/models")
              for p in folder.rglob(name) if p.is_file()}
    need(len(models) == 1, "Expected exactly one matching model")
    model = models.pop()
    need(model.name == name and model.stat().st_size == m["model_bytes"], "Wrong model filename or size")
    server = root/"build/desktop/bin/llama-server"
    if not server.is_file():
        server = root/"build/linux/bin/llama-server"
    need(server.is_file() and os.access(server, os.X_OK), "Missing executable CPU server")
    return {"server": server.resolve(strict=True), "model": model}


def identity(path):
    stat = path.stat()
    return path, stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def snapshot(repo, questions, m):
    need(tuple(sorted(os.sched_getaffinity(0))) == audit.CPUS, "Use taskset -c 0,2,4")
    paths = source_paths(repo, questions, m)
    paths.update(runtime(paths, m))
    return {k: identity(p) for k, p in paths.items()}


def preflight(repo, questions, m, initial):
    need(snapshot(repo, questions, m) == initial, "Input identity changed before launch")
    hashes = {**m["source_sha256"], "server": m["server_sha256"], "model": m["model_sha256"]}
    for key, h in hashes.items():
        need(file_sha256(initial[key][0]) == h, "Mismatched SHA-256 for " + key)
    need(snapshot(repo, questions, m) == initial, "Files changed during hashing")


def environment():
    return {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "LLMCPU_", "GGML_", "LLAMA_"))}


def transfer(proc, content, start, deadline):
    """Drain both pipes while writing input. Timestamp the read containing each newline.

    A child can start its server after reading one request. Blocking until
    all of stdin is written could delay the first observed response.
    """
    sent = 0
    stdout, stderr = bytearray(), bytearray()
    arrivals = [] if start is not None else None
    with selectors.DefaultSelector() as sel:
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            os.set_blocking(stream.fileno(), False)
            sel.register(stream, selectors.EVENT_WRITE if stream is proc.stdin else selectors.EVENT_READ)
        while sel.get_map():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Command exceeded its time limit")
            for key, _ in sel.select(remaining):
                stream = key.fileobj
                try:
                    if stream is proc.stdin:
                        try:
                            sent += os.write(key.fd, content[sent:sent+4096])
                            if sent < len(content):
                                continue
                        except BrokenPipeError:
                            pass
                    else:
                        buf = os.read(key.fd, 65536)
                        if buf:
                            if stream is proc.stdout:
                                if arrivals is not None:
                                    now = time.perf_counter_ns() - start
                                    arrivals.extend([now] * buf.count(b"\n"))
                                stdout.extend(buf)
                            else:
                                stderr.extend(buf)
                            continue
                except BlockingIOError:
                    continue
                sel.unregister(stream)
                stream.close()
    code = proc.wait(timeout=max(0., deadline-time.monotonic()))
    elapsed = time.perf_counter_ns()-start if start is not None else None
    need(code == 0 and not stderr, f"Command status {code}. {stderr[-1500:].decode(errors='replace')}")
    need(sent == len(content), "CLI exited before consuming the request stream")
    return bytes(stdout), elapsed, arrivals


def execute(cmd, root, env, data, smoke):
    deadline = time.monotonic() + 900
    start = None if smoke else time.perf_counter_ns()
    with subprocess.Popen(cmd, cwd=root, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, bufsize=0, start_new_session=True) as proc:
        try:
            return transfer(proc, data, start, deadline)
        except BaseException:
            # A timeout can leave the bundled server holding the model.
            # Only this newly created CLI session belongs to this launch.
            if proc.returncode is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            raise


def run(args):
    need(sys.platform == "linux" and sys.version_info >= (3,11), "Use Python 3.11+ on Linux")
    repo = args.repo.resolve(strict=True)
    questions = (args.questions or repo / audit.QUESTIONS).resolve(strict=True)
    m = audit.metadata(args.alias, args.raw, args.smoke, args)
    data = stdin_data(repo, questions, m)
    env = environment()
    initial = snapshot(repo, questions, m)
    launches = []
    baseline = None
    for i, pair in enumerate(audit.order(m), 1):
        for arm in pair:
            cmd = [sys.executable, *audit.command(m, arm)]
            preflight(repo, questions, m, initial)
            raw, elapsed, arrivals = execute(cmd, repo, env, data, args.smoke)
            need(snapshot(repo, questions, m) == initial, "File identity changed during command")
            rows = audit.answers(raw)
            if baseline is None:
                baseline = raw
            need(raw == baseline, "Process stdout differs from the first input-order command")
            launches.append(audit.launch(m, arm, i, raw, elapsed, arrivals))
            clocks = "smoke" if args.smoke else f"first {arrivals[0]/1e9:.3f}s total {elapsed/1e9:.3f}s"
            print(args.alias, i, arm, clocks, len(rows), "answers", audit.digest(raw), flush=True)
    doc = dict(meta=m, answers=rows, launches=launches, summary=audit.summarize(m, rows, launches))
    audit.verify(doc, args)
    return doc


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("alias", choices=audit.MODELS)
    p.add_argument("--repo", type=Path, default=Path("."))
    p.add_argument("--questions", type=Path, help="Optional alternative location of questions.py")
    audit.pins(p)
    p.add_argument("--raw", action="store_true")
    p.add_argument("--steps", type=int, choices=[audit.STEPS], default=audit.STEPS)
    p.add_argument("--smoke", action="store_true", help="Two untimed launches with all eight requests")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    need(args.out.parent.is_dir() and not args.out.exists(), "Use a new report path in an existing directory")
    doc = run(args)
    data = (json.dumps(doc, indent=2, allow_nan=False) + "\n").encode("utf8")
    audit.verify(audit.parse(data), args)
    with args.out.open("xb") as f:
        f.write(data)
    print(audit.digest(data), "saved", flush=True)


if __name__ == "__main__":
    main()
