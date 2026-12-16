"""Verify the optional Linux KV hint against successful, rejected and real madvise calls."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import shlex
import subprocess as sp
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent
LIMIT = 16 << 20
PAGES = dict(LLMCPU_KV_PAGES="1")
HUGE = dict(LLMCPU_KV_HUGE="1")
BOTH = PAGES | HUGE

# The "real" case passes through to Linux. The others check the behavior
# on success or failure independently of the host's THP policy.
CASES = {
    "unset": ("ordinary", "none", {}),
    "hint-alone": ("ordinary", "none", HUGE),
    "disabled-pages": ("ordinary", "none", HUGE | dict(LLMCPU_KV_PAGES="0")),
    "malformed-pages": ("ordinary", "none", HUGE | dict(LLMCPU_KV_PAGES="01")),
    "stock": ("ordinary", "none", BOTH | dict(LLMCPU_STOCK="1")),
    "malformed-stock": ("ordinary", "none", BOTH | dict(LLMCPU_STOCK="00")),
    "other-role": ("role", "none", BOTH),
    "other-type": ("type", "none", BOTH),
    "metadata-only": ("metadata", "none", BOTH),
    "below-threshold": ("small", "none", BOTH),
    "map-failed": ("deny-map", "none", BOTH),
    "buffer-failed": ("deny-buffer", "none", BOTH),
    "ordinary-pages": ("tail", "none", PAGES),
    "disabled-hint": ("tail", "none", PAGES | dict(LLMCPU_KV_HUGE="0")),
    "malformed-hint": ("tail", "none", PAGES | dict(LLMCPU_KV_HUGE="01")),
    "empty-hint": ("tail", "none", PAGES | dict(LLMCPU_KV_HUGE="")),
    "at-threshold": ("exact", "accept", BOTH),
    "partial-page": ("tail", "accept", BOTH | dict(LLMCPU_STOCK="0")),
    "advice-rejected": ("tail", "deny", BOTH),
    "trace-off": ("tail", "accept", BOTH | dict(LLMCPU_TRACE="0")),
    "over-4-GiB": ("sparse", "accept", BOTH),
    "linux-advice": ("tail", "real", BOTH),
}


def counts(mode, hint):
    size = {"small": LIMIT-32, "exact": LIMIT, "sparse": (1 << 32)+32}.get(mode, LIMIT+32)
    wrapped = mode in ("exact", "tail", "sparse")
    return (size, int(wrapped or mode in ("deny-map", "deny-buffer")), int(hint != "none"),
            2 * int(wrapped), int(wrapped or mode == "deny-buffer"))


def line(label, size, maps, hints, clears, releases):
    return (f"PASS {label}, {size} bytes, mmap {maps}, MADV_HUGEPAGE {hints}, "
            f"MADV_DONTNEED {clears}, munmap {releases}\n")


def expected():
    return "".join(line(k, *counts(m, h)) for k, (m, h, _) in CASES.items()).encode()


def compile_probe(root, binary, env):
    build = (root/"build/linux").resolve(strict=True)
    commands = json.loads((build/"compile_commands.json").read_bytes())
    unit = build/"desktop-memory.cpp"
    row, = (row for row in commands if Path(row["file"]).resolve() == unit)
    argv = shlex.split(row["command"])
    if Path(row["directory"]).resolve() != build or "-DGGML_USE_CPU" not in argv or not unit.is_file():
        raise ValueError("Need the Linux CPU desktop build with the private memory source")
    src = root/".deps/llama.cpp"
    includes = [src/"include", src/"src", src/"ggml/include", src/"ggml/src"]
    lib = build/"llama/ggml/src"
    archives = [build/"llama/src/libllama.a", *(lib/k for k in ("libggml-cpu.a", "libggml.a", "libggml-base.a"))]
    wrappers = ["-Wl,--wrap="+k for k in ("mmap", "madvise", "munmap", "ggml_backend_cpu_buffer_from_ptr")]
    sp.run([argv[0], "-std=c++17", "-O2", "-DGGML_USE_CPU", "-Wall", "-Wextra", "-Werror",
            *(v for p in includes for v in ("-isystem", p)), HERE/"huge.cpp", *wrappers,
            "-Wl,--start-group", *archives, "-Wl,--end-group", "-pthread", "-ldl", "-lm", "-o", binary],
           cwd=build, env=env, check=True)


def check(binary, clean):
    for label, (mode, hint, settings) in CASES.items():
        env = clean | settings
        proc = sp.run([binary, mode, hint], env=env, capture_output=True, text=True)
        if proc.returncode:
            raise RuntimeError(f"{label} exited {proc.returncode}\n{proc.stdout}{proc.stderr}")
        *actual, accepted = map(int, proc.stdout.split())
        if tuple(actual) != counts(mode, hint):
            raise ValueError(f"{label} got {actual}, expected {counts(mode, hint)}")
        if accepted not in {"none": {-1}, "accept": {1}, "deny": {0}, "real": {0, 1}}[hint]:
            raise ValueError(f"{label} unexpected advice result {accepted}")
        size, _, hints, clears, _ = actual
        actions = []
        if clears and env["LLMCPU_TRACE"] == "1":
            actions = ["mapped"]
            if hints:
                actions.append("huge-advised" if accepted else "huge-unavailable")
            actions.extend(["cleared"] * clears)
        expected_trace = [f"llmcpu KV pages {action} {size} bytes" for action in actions]
        seen = [s for s in proc.stderr.splitlines() if "llmcpu KV pages" in s]
        if seen != expected_trace:
            raise ValueError(f"{label} trace {seen}, expected {expected_trace}")
        print(line(label, *actual), end="", flush=True)


def run(root):
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("LLMCPU_", "LLAMA_", "GGML_"))}
    clean.update(LC_ALL="C", LLMCPU_TRACE="1")
    with TemporaryDirectory(prefix="kv-huge-") as tmp:
        binary = Path(tmp).resolve()/"huge"
        compile_probe(root, binary, clean)
        check(binary, clean)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    run(parser.parse_args().source.resolve(strict=True))
