"""Record the dense Q4_K objects, generated sources and two linked programs."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess as sp
import sys

OPTIONS = dict(CMAKE_GENERATOR="Ninja", CMAKE_BUILD_TYPE="Release", CMAKE_EXPORT_COMPILE_COMMANDS="ON",
               LLMCPU_TEST_AVX2_ONLY="OFF", LLMCPU_REFERENCE_ONLY="OFF", LLMCPU_PROFILE="OFF",
               GGML_NATIVE="OFF", GGML_AVX2="ON", GGML_OPENMP="OFF", GGML_CPU_REPACK="ON",
               GGML_AVX512="OFF", GGML_AVX512_VNNI="OFF", BUILD_SHARED_LIBS="OFF")
GENERATED = {"desktop-context.cpp", "desktop-graph.cpp", "desktop-server.cpp", "desktop-ops.cpp"}
# Probe the dependencies that matter for the six edited files, including
# the preprocessed assembly and the checker that includes q4raw.inc.
UNITS = {"src/desktop/dispatch.cpp":["src/desktop/q4rows_512.hpp", "src/desktop/rows.h"],
         "src/desktop/matrix.cpp":["src/desktop/rows.h"],
         "src/desktop/kquants_vl.S":["src/desktop/q4rows_512.inc"],
         "tests/kquants.cpp":["tests/q4raw.inc"]}


def encode(data):
    return (json.dumps(data, sort_keys=True, indent=2, allow_nan=False)+"\n").encode()


def digest(data):
    return sha256(data).hexdigest()


def binary(path):
    data = path.read_bytes()
    if not data.startswith(b"\x7fELF") or b"llmcpu Q4_K dense x4 AVX-512 VNNI" not in data:
        raise ValueError("Missing dense x4 marker in "+str(path))
    return digest(data)


def unit(root, folder, row, key, normalize):
    obj = (folder/row["output"]).resolve()
    target = str(obj.relative_to(folder))
    deps = sp.check_output(["ninja","-t","deps",target],cwd=folder,text=True).splitlines()
    if not deps or "(VALID)" not in deps[0]:
        raise ValueError("Missing or stale Ninja dependency record for "+key)
    includes = {(folder/line.strip()).resolve() for line in deps[1:] if line.strip()}
    if any((root/name) not in includes for name in UNITS[key]):
        raise ValueError("Incomplete include dependencies for "+key)
    return dict(command=normalize(row["command"]), includes=UNITS[key], object=digest(obj.read_bytes()))


def receipt(source, code, delta):
    root = source.resolve()
    folder = root/"build/linux"
    cache = dict(re.findall(r"^(\w+):\w+=(.*)$", (folder/"CMakeCache.txt").read_text(), re.M))
    if Path(cache["CMAKE_HOME_DIRECTORY"]).resolve()!=root/"src/desktop":
        raise ValueError("Wrong build tree")
    if any(cache.get(k)!=v for k,v in OPTIONS.items()):
        raise ValueError("Expected the normal Linux Release configuration")

    def normalize(s):
        return s.replace(str(root),"$ROOT").replace(str(Path(cache["LLAMA"]).resolve()),"$LLAMA")

    db = json.loads((folder/"compile_commands.json").read_bytes())
    generated = {p.name:digest(p.read_bytes()) for p in folder.glob("desktop-*") if p.suffix in (".c",".cpp")}
    units = {}
    for row in db:
        path = (Path(row["directory"])/row["file"]).resolve()
        if not path.is_relative_to(root):
            continue
        key = str(path.relative_to(root))
        if key in UNITS:
            if key in units or Path(row["directory"]).resolve()!=folder:
                raise ValueError("Unexpected compiler setup for "+key)
            units[key] = unit(root,folder,row,key,normalize)
    if not GENERATED<=generated.keys() or units.keys()!=UNITS.keys():
        raise ValueError("Missing generated or kernel files")
    versions = {tool:sp.check_output([tool,"--version"], text=True).splitlines()[0]
                for tool in ("cc","c++","cmake","ninja")}
    return encode(dict(options=OPTIONS, tools=versions, generated=generated, units=units,
                       database=digest(normalize(encode(db).decode()).encode()),
                       server=binary(folder/"bin/llama-server"), checker=binary(folder/"bin/check-kquants"),
                       source=code, patch=delta))


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--files", type=Path, required=True)
    args = cli.parse_args()
    sys.stdout.buffer.write(receipt(args.source, digest((args.files/"source.sha256").read_bytes()),
                                    digest((args.files/"release.patch").read_bytes())))
