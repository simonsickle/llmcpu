"""Run both optimized and sanitized direct BPE probes against the pinned Unicode implementation."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import shlex
import subprocess as sp
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
MODES = {
    "optimized": ["-O3"],
    "ASan+UBSan": ["-O1","-fno-omit-frame-pointer","-fno-pie","-no-pie",
                   "-fsanitize=address,undefined","-fno-sanitize-recover=all"],
}


def line(mode,raw,accepted,escaped,large):
    return (f"PASS {mode}, {raw} raw inputs, {accepted} direct, {escaped} escaped inputs, "
            f"{large} long output bytes, guard pages and controls\n").encode()


def expected():
    return b"".join(line(mode,65792,9092,65792,262144) for mode in MODES)


def run(root):
    build = (root/"build/linux").resolve(strict=True)
    table = json.loads((build/"compile_commands.json").read_bytes())
    unit = build/"desktop-vocab.cpp"
    def includes_unit(record):
        path = (Path(record["directory"])/record["file"]).resolve()
        return path==unit or (path.parent.name=="Unity" and path.suffix==".cxx" and
                              str(unit) in path.read_text())

    row, = [x for x in table if includes_unit(x)]
    compiler = shlex.split(row["command"])[0]
    if (Path(row["directory"]).resolve()!=build or "llmcpu::BytePieces" not in unit.read_text()
            or not (root/"src/desktop/vocab.hpp").is_file()):
        raise ValueError("Expected the private desktop vocabulary source")
    src = root/".deps/llama.cpp"
    includes = [src/"include",src/"src",src/"ggml/include",src/"ggml/src"]
    lib = build/"llama/ggml/src"
    libs = [build/"llama/src/libllama.a",*(lib/k for k in ("libggml-cpu.a","libggml.a","libggml-base.a"))]
    env = {k:v for k,v in os.environ.items() if not k.startswith(("LLMCPU_","LLAMA_","GGML_"))}
    env.update(LC_ALL="C",ASAN_OPTIONS="halt_on_error=1",UBSAN_OPTIONS="halt_on_error=1")
    log = b""
    with TemporaryDirectory(prefix="bpe-pieces-") as tmp:
        for mode,flags in MODES.items():
            binary = Path(tmp).resolve()/mode
            sp.run([compiler,"-std=c++17",*flags,"-DGGML_USE_CPU","-Wall","-Wextra","-Werror",
                    "-I",root/"src/desktop",*(x for inc in includes for x in ("-isystem",inc)),
                    HERE/"pieces.cpp","-Wl,--start-group",*libs,"-Wl,--end-group",
                    "-pthread","-ldl","-lm","-o",binary],cwd=build,env=env,check=True)
            proc = sp.run([binary],env=env,capture_output=True,text=True,timeout=120)
            if proc.returncode or proc.stderr:
                raise RuntimeError(f"{mode} exited {proc.returncode}\n{proc.stdout}{proc.stderr}")
            log += line(mode,*map(int,proc.stdout.split()))
    if log!=expected():
        raise ValueError(f"Unexpected BPE test counts: {log!r}")
    print(log.decode(),end="")


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source",required=True,type=Path)
    run(parser.parse_args().source.resolve(strict=True))
