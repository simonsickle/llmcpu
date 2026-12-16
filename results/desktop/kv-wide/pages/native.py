"""Check Linux KV allocation, page residency and fallback with the server's static libraries."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import shlex
import subprocess as sp
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
LIMIT = 16 << 20
ON = dict(LLMCPU_KV_PAGES="1")
# Each fresh process exercises a size and policy. Counts include failed calls.
CASES = {
    "unset": ("normal", {}),
    "disabled": ("normal", dict(LLMCPU_KV_PAGES="0")),
    "malformed": ("normal", dict(LLMCPU_KV_PAGES="01")),
    "stock": ("normal", ON | dict(LLMCPU_STOCK="1")),
    "malformed-stock": ("normal", ON | dict(LLMCPU_STOCK="00")),
    "other-role": ("role", ON),
    "other-type": ("type", ON),
    "metadata-only": ("metadata", ON),
    "below-threshold": ("small", ON),
    "at-threshold": ("exact", ON),
    "partial-page": ("tail", ON | dict(LLMCPU_STOCK="0")),
    "no-trace": ("tail", ON | dict(LLMCPU_TRACE="0")),
    "map-failed": ("deny-map", ON),
    "buffer-failed": ("deny-buffer", ON),
    "partial-discard": ("deny-clear", ON),
    "over-4-GiB": ("sparse", ON),
}
COUNTS = {
    "exact": (1, 3, 1), "tail": (1, 3, 1), "deny-clear": (1, 3, 1),
    "deny-map": (1, 0, 0), "deny-buffer": (1, 0, 1), "sparse": (1, 1, 1),
}


def expected_line(label, mode):
    n = {"small":LIMIT-32, "exact":LIMIT, "sparse":(1<<32)+32}.get(mode,LIMIT+32)
    maps, clears, releases = COUNTS.get(mode,(0,0,0))
    return f"PASS {label}, {n} bytes, mmap {maps}, madvise {clears}, munmap {releases}\n"


def expected():
    return "".join(expected_line(k,m) for k,(m,_) in CASES.items()).encode()


def compile_probe(root, binary, env):
    build = (root/"build/linux").resolve(strict=True)
    commands = json.loads((build/"compile_commands.json").read_bytes())
    unit = build/"desktop-memory.cpp"
    row, = (row for row in commands if Path(row["file"]).resolve()==unit)
    argv = shlex.split(row["command"])
    if Path(row["directory"]).resolve()!=build or "-DGGML_USE_CPU" not in argv or not unit.is_file():
        raise ValueError("Need the Linux CPU desktop build with the private memory source")
    src = root/".deps/llama.cpp"
    includes = [src/"include", src/"src", src/"ggml/include", src/"ggml/src"]
    lib = build/"llama/ggml/src"
    archives = [build/"llama/src/libllama.a", *(lib/k for k in ("libggml-cpu.a","libggml.a","libggml-base.a"))]
    wrappers = ["-Wl,--wrap="+k for k in ("mmap","madvise","munmap","ggml_backend_cpu_buffer_from_ptr")]
    sp.run([argv[0],"-std=c++17","-O2","-DGGML_USE_CPU","-Wall","-Wextra","-Werror",
            *(v for p in includes for v in ("-isystem",p)),HERE/"pages.cpp",*wrappers,
            "-Wl,--start-group",*archives,"-Wl,--end-group","-pthread","-ldl","-lm","-o",binary],
           cwd=build,env=env,check=True)


def run(root):
    clean = {k:v for k,v in os.environ.items() if not k.startswith(("LLMCPU_","LLAMA_","GGML_"))}
    clean.update(LC_ALL="C",LLMCPU_TRACE="1")
    with TemporaryDirectory(prefix="kv-pages-") as tmp:
        binary = Path(tmp).resolve()/"pages"
        compile_probe(root,binary,clean)
        for label,(mode,settings) in CASES.items():
            env = clean | settings
            proc = sp.run([binary,mode],env=env,capture_output=True,text=True)
            if proc.returncode:
                raise RuntimeError(f"{label} exited {proc.returncode}\n{proc.stdout}{proc.stderr}")
            n,maps,clears,releases = map(int,proc.stdout.split())
            actual = f"PASS {label}, {n} bytes, mmap {maps}, madvise {clears}, munmap {releases}\n"
            if actual!=expected_line(label,mode):
                raise ValueError(f"Unexpected allocation or clear counts in {actual}")
            want = []
            if clears and env["LLMCPU_TRACE"]=="1":
                want = [f"llmcpu KV pages mapped {n} bytes"]
                want += [f"llmcpu KV pages cleared {n} bytes"] * (clears-int(mode=="deny-clear"))
            seen = [line for line in proc.stderr.splitlines() if "llmcpu KV pages" in line]
            if seen!=want:
                raise ValueError(f"{label} trace {seen}, expected {want}")
            print(actual,end="",flush=True)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--source",required=True,type=Path)
    run(p.parse_args().source.resolve(strict=True))
