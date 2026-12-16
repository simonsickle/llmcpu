"""Record the Release server's generated CMake sources and compiler options."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess as sp
import sys

OPTIONS = dict(CMAKE_GENERATOR="Ninja", CMAKE_BUILD_TYPE="Release", CMAKE_EXPORT_COMPILE_COMMANDS="ON",
               LLMCPU_TEST_AVX2_ONLY="OFF", LLMCPU_REFERENCE_ONLY="OFF", LLMCPU_PROFILE="OFF",
               GGML_NATIVE="OFF", GGML_AVX2="ON", GGML_OPENMP="OFF", GGML_CPU_REPACK="ON")
REQUIRED = {"desktop-context.cpp", "desktop-graph.cpp", "desktop-server.cpp", "desktop-ops.cpp"}


def encode(data):
    return (json.dumps(data, sort_keys=True, indent=2, allow_nan=False)+"\n").encode()


def receipt(source, server, code, delta):
    root = source.resolve()
    folder = root/"build/linux"
    cache = dict(re.findall(r"^(\w+):\w+=(.*)$", (folder/"CMakeCache.txt").read_text(), re.M))
    if Path(cache["CMAKE_HOME_DIRECTORY"]).resolve()!=root/"src/desktop":
        raise ValueError("Wrong build tree")
    if any(cache.get(k)!=v for k,v in OPTIONS.items()):
        raise ValueError("Expected the normal Linux Release server")
    # Record distinct flag sets once. The generated files themselves contain
    # absolute include paths, so preserve their original byte hashes.
    paths = {str(root):"$ROOT", str(Path(cache["LLAMA"]).resolve()):"$LLAMA"}
    def normalize(s):
        for path, label in paths.items():
            s = s.replace(path, label)
        return s

    db = json.loads((folder/"compile_commands.json").read_bytes())
    generated = {p.name:sha256(p.read_bytes()).hexdigest()
                 for p in folder.glob("desktop-*") if p.suffix in (".c",".cpp")}
    groups = {}
    for row in db:
        path = (Path(row["directory"])/row["file"]).resolve()
        files = [path.name] if path.parent==folder and path.name in generated else []
        # llama uses unity builds. Map the grouped sources back to the
        # compiler invocation that consumed them, including graph and context.
        if path.parent.name=="Unity":
            included = re.findall(r'^#include "([^"]+)"', path.read_text(), re.M)
            files = [Path(k).name for k in included if Path(k).parent==folder]
        if not files:
            continue
        command, sep, _ = row["command"].partition(" -o ")
        if not sep:
            raise ValueError("Unexpected compiler command")
        groups.setdefault(normalize(command), []).extend(files)
    if not REQUIRED<=generated.keys() or sorted(generated)!=sorted(k for seq in groups.values() for k in seq):
        raise ValueError("Missing generated server files")
    versions = {}
    for tool in ("cc", "c++", "cmake", "ninja"):
        versions[tool] = sp.check_output([tool,"--version"], text=True).splitlines()[0]
    return encode(dict(options=OPTIONS, tools=versions, generated=generated,
                       commands={k:sorted(v) for k,v in groups.items()},
                       database=sha256(normalize(encode(db).decode()).encode()).hexdigest(),
                       server=server, source=code, patch=delta))


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--files", type=Path, required=True)
    args = cli.parse_args()
    inputs = [args.source/"build/linux/bin/llama-server", args.files/"source.sha256", args.files/"release.patch"]
    sys.stdout.buffer.write(receipt(args.source, *(sha256(p.read_bytes()).hexdigest() for p in inputs)))
