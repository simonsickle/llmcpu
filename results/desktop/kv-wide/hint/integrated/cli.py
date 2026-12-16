"""Verify one ordinary Linux CPU command against a prior public output digest."""
from argparse import ArgumentParser
import fcntl
from gzip import decompress
from hashlib import file_digest, sha256
import os
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory, TemporaryFile
import time

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / "results/desktop/batching/rebuild89/archive89.py").is_file())
REPO = Path(os.environ.get("LLMCPU_TEST_REPO", ROOT / "local-runs/index-check/release90")).resolve()
BUILD = Path(os.environ.get("LLMCPU_TEST_BUILD", ROOT / "local-runs/slot90/release90")).resolve()
SERVER = REPO / "build/linux/bin/llama-server"
TREE = "63e6d179091bf5371f8b6660729d8d78164b63c34344bf91946f1aa6338deb96"
FILES = "f8703e3c27ae02afc70dc6605975608cd5cd6d91de85b0a978aa48432b58226f"
STUDY = ROOT / "results/desktop/batching/rebuild89"
ORACLE = "187b1b8bef5f43f865ede5cb8c57ca7a069d45d0205353f9c988622697a9fe7e"
if sha256((STUDY / "archive89.py").read_bytes()).hexdigest() != ORACLE:
    raise SystemExit("Changed public checker")
sys.path.insert(0, str(STUDY))
import archive89 as tail
from archive89 import base, queues, c, eq, need, read, sha, encode

CASES = {
    "q3-fresh": (base, "bundle83-smoke", "prior"),
    "q3-window": (tail, "bundle89-q3-window-9", "partial"),
    "q3-fields": (tail, "bundle89-q3-fields-9", "partial"),
    "q3-eight": (queues, "bundle85-q3-queue-1", "eight"),
    "granite-eight": (queues, "bundle85-granite-queue-1", "eight"),
    "oss-final": (base, "bundle83-oss-final-1", "blocks"),
    "q3-4096": (base, "bundle83-q3-long4096-1", "blocks"),
    "q3-window-avx2": (tail, "bundle89-q3-window-9-avx2", "partial"),
}
DEBUG = ["-lv", "4", "--no-log-prefix", "--no-log-timestamps"]


def reference(label):
    module, name, arm = CASES[label]
    module.seal()
    entry = [d for d in map(read, module.INDEX.read_bytes().splitlines()) if d["name"] == name]
    need(len(entry) == 1, "missing or duplicate public record " + name)
    packed = (module.RAW / (name + ".json.gz")).read_bytes()
    log = (module.RAW / (name + ".log")).read_bytes()
    raw = decompress(packed)
    result = module.inspect(name, raw, log)
    eq(entry[0], base.item(name, entry[0]["previous"], raw, packed, log, result), "public receipt")
    key = name if module is base else module.label83(name)
    stdin, _ = base.fixtures()[key.removesuffix("-avx2")]
    doc = read(raw)
    cfg = doc["cfg"]
    selected = next(r for r in doc["runs"] if r["arm"] == arm)
    argv = c.argv(cfg, arm)
    need(argv and selected["argv"] == argv and sha(stdin) == doc["input"], "command fixture")
    need(selected["stdout"] == result["stdout"] and selected["flags"][-4:] == DEBUG, "observed agreement")
    flags = selected["flags"][:-4]
    need(flags[0] == "--offline" and flags[flags.index("--host")+1] == "127.0.0.1", "offline server")
    need(flags[flags.index("--device")+1] == "none" and flags[flags.index("-ngl")+1] == "0", "CPU server")
    fn, size, _, model = c.MODELS[cfg["model"]]
    need(model == doc["model_sha"], "reference model")
    receipt = dict(label=label, oracle_sha256=ORACLE, driver_sha256=sha(Path(__file__).read_bytes()),
                   tree=TREE, release_files_sha256=FILES, scripts=c.SCRIPTS["bundle"],
                   reference=name, reference_sha256=sha(raw), arm=arm, cpus=c.CPUS, avx2=cfg["avx2"],
                   alias=cfg["model"], gguf=fn, model_sha256=model, model_bytes=size,
                   argv=["-BS", "-X", "utf8", "scripts/batch_prompts.py", *argv], flags=flags,
                   stdin_sha256=sha(stdin), stdout_sha256=result["stdout"], rows=result["requests"])
    return receipt, stdin


def source():
    need((BUILD / "tree").read_bytes() == (TREE + "\n").encode(), "stage")
    manifest = (BUILD / "release.sha256").read_bytes()
    need(sha(manifest) == FILES, "release manifest")
    pins = {path: h for h, path in (s.split("  ", 1) for s in manifest.decode().splitlines())}
    need(len(pins) == 25, "source inventory")
    for key, h in c.SCRIPTS["bundle"].items():
        eq(pins.setdefault("scripts/" + key + ".py", h), h, "release launcher")
    for name, h in pins.items():
        need(sha((REPO / name).read_bytes()) == h, "release file " + name)
    return [REPO / k for k in pins]


def stamp(path):
    st = path.stat()
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def children(proc):
    # start_new_session=True gives this command a private session and group.
    # Some kernels omit the per-task children file. Select by group first,
    # then confirm parent, process group and session before reading any argv.
    for child in Path("/proc").iterdir():
        if not child.name.isdecimal() or child.name == str(proc.pid):
            continue
        try:
            if os.getpgid(int(child.name)) != proc.pid:
                continue
            fields = (child / "stat").read_bytes().rsplit(b")", 1)[1].split()
            if list(map(int, fields[1:4])) == [proc.pid] * 3:
                yield child
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue


def observe(proc, model, expected):
    # This launcher starts its own local CPU server from the main thread.
    # Sample only its direct child, without hooking or modifying the CLI.
    deadline = time.monotonic() + 60
    while proc.poll() is None and time.monotonic() < deadline:
        try:
            for child in children(proc):
                if not (child / "exe").samefile(SERVER):
                    continue
                args = [os.fsdecode(v) for v in (child / "cmdline").read_bytes().rstrip(b"\0").split(b"\0")]
                need(len(args) >= 4 and Path(args[0]).samefile(SERVER) and args[1] == "-m"
                     and Path(args[2]).samefile(model), "live executable or model")
                eq(sorted(os.sched_getaffinity(int(child.name))), c.CPUS, "server affinity")
                flags = args[3:]
                port = flags.index("--port") + 1
                need(flags[port].isdigit() and 0 < int(flags[port]) <= 65535, "local port")
                flags[port] = "PORT"
                eq(flags, expected, "server flags")
                return
        except (FileNotFoundError, ProcessLookupError):
            pass
        time.sleep(0.025)
    raise c.Invalid("no matching local server observed")


def command(receipt, stdin, model):
    with TemporaryDirectory(dir="/dev/shm", prefix="release-cli-") as work, TemporaryFile(dir=work) as data:
        data.write(stdin)
        data.seek(0)
        env = dict(PATH="/usr/bin:/bin", HOME=work, TMPDIR=work, LC_ALL="C.UTF-8",
                   OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
        if receipt["avx2"]:
            env.update(LLMCPU_AVX512="0", LLMCPU_VNNI="0")
        with subprocess.Popen([sys.executable, *receipt["argv"]], cwd=REPO, env=env, start_new_session=True,
                              stdin=data, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
            try:
                observe(proc, model, receipt["flags"])
                out, err = proc.communicate(timeout=1800)
            except BaseException:
                if proc.poll() is None:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                raise
        need(proc.returncode == 0 and not err, f"CLI exit {proc.returncode}, stderr bytes {len(err)}")
        need(len(out.splitlines()) == receipt["rows"] and sha(out) == receipt["stdout_sha256"],
             "different JSONL output digest " + sha(out))


def live(receipt, stdin):
    paths = source()
    eq(sorted(os.sched_getaffinity(0)), c.CPUS, "use taskset -c 0,2,4")
    server_sha = receipt["server_sha256"]
    pins = (BUILD / "binaries.sha256").read_text().splitlines()
    need([s for s in pins if s.endswith("  bin/llama-server")] == [server_sha + "  bin/llama-server"],
         "server build receipt")
    need(not (REPO / "build/desktop/bin/llama-server").is_file(), "use a dedicated Linux build")
    model = (REPO / "models" / receipt["alias"] / receipt["gguf"]).resolve(strict=True)
    need(model.name == receipt["gguf"] and model.stat().st_size == receipt["model_bytes"], "GGUF identity")
    paths += [SERVER, model, BUILD / "binaries.sha256", BUILD / "release.sha256"]
    before = list(map(stamp, paths))
    with model.open("rb") as weights, SERVER.open("rb") as binary:
        fcntl.flock(weights, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for f, path, h in ((binary, SERVER, server_sha), (weights, model, receipt["model_sha256"])):
            need(os.path.samestat(os.fstat(f.fileno()), path.stat()) and
                 file_digest(f, "sha256").hexdigest() == h, "binary or model SHA-256")
        need(list(map(stamp, paths)) == before, "changed input before command")
        command(receipt, stdin, model)
        need(list(map(stamp, paths)) == before, "changed input during command")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("list", "preflight", "run", "check"))
    parser.add_argument("label", nargs="?", choices=CASES)
    parser.add_argument("--server-sha")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.mode == "list":
        for label, (module, name, arm) in CASES.items():
            exists = (module.RAW / (name + ".json.gz")).is_file()
            print("AVAILABLE" if exists else "MISSING", label, name, arm)
        return
    need(args.label, "supply a profile label")
    receipt, stdin = reference(args.label)
    if args.mode == "preflight":
        source()
        print("PREFLIGHT", args.label, receipt["reference"], receipt["rows"], receipt["stdout_sha256"])
        return
    need(args.out and args.server_sha and c.valid(args.server_sha), "supply --out and --server-sha")
    receipt["server_sha256"] = args.server_sha
    data = encode(receipt) + b"\n"
    if args.mode == "run":
        need(not args.out.exists(), "output exists")
        live(receipt, stdin)
        with args.out.open("xb") as stream:
            stream.write(data)
    need(args.out.read_bytes() == data, "different CLI receipt")
    print("PASS", args.label, "rows", receipt["rows"], "stdout", receipt["stdout_sha256"],
          "server", receipt["server_sha256"], "receipt", sha(data))


if __name__ == "__main__":
    try:
        main()
    except (c.Invalid, tail.old.Invalid) as exc:
        sys.exit("REJECT " + str(exc))
    except Exception as exc:
        sys.exit("REJECT " + type(exc).__name__)
