"""Capture the compiled attention unit, its dependencies and the executable."""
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
HEADERS = ("src/desktop/grouped_attention.inc", "src/desktop/kv512.inc", "src/desktop/kv512_math.inc")
MARKERS = ("llmcpu paired KV AVX-512", "llmcpu paired KV four queries AVX-512",
           "llmcpu paired KV prefetch AVX-512", "llmcpu paired KV long AVX-512", "LLMCPU_KV512_LONG",
           "llmcpu paired KV medium AVX-512", "LLMCPU_KV512_MID")


def encode(data):
    return (json.dumps(data, sort_keys=True, indent=2, allow_nan=False)+"\n").encode()


def digest(data):
    return sha256(data).hexdigest()


def receipt(root, code, delta):
    root = root.resolve(strict=True)
    folder = root/"build/linux"
    cache = dict(re.findall(r"^(\w+):\w+=(.*)$", (folder/"CMakeCache.txt").read_text(), re.M))
    if (Path(cache["CMAKE_HOME_DIRECTORY"]).resolve()!=root/"src/desktop" or
            any(cache.get(k)!=v for k,v in OPTIONS.items())):
        raise ValueError("Expected a Linux CPU release server")
    unit = folder/"desktop-ops.cpp"
    if unit.read_text().count(f'#include "{root/HEADERS[0]}"')!=1:
        raise ValueError("Wrong attention include")
    database = json.loads((folder/"compile_commands.json").read_bytes())
    row, = [r for r in database if (Path(r["directory"])/r["file"]).resolve()==unit]
    obj = (folder/row["output"]).resolve()
    if not obj.is_relative_to(folder) or obj.name!="desktop-ops.cpp.o":
        raise ValueError("Wrong attention object")
    lines = sp.check_output(["ninja","-t","deps",str(obj.relative_to(folder))],
                            cwd=folder,text=True).splitlines()
    deps = {(folder/line.strip()).resolve() for line in lines[1:] if line.strip()}
    if not lines or "(VALID)" not in lines[0] or not all(root/k in deps for k in HEADERS):
        raise ValueError("Missing paired attention header dependencies")
    server, compiled = (f.read_bytes() for f in (folder/"bin/llama-server",obj))
    for raw in server, compiled:
        if raw[:4]!=b"\x7fELF" or any(x.encode() not in raw for x in MARKERS):
            raise ValueError("Missing Linux binary or medium attention markers")

    def normalize(t):
        return t.replace(str(root),"$ROOT").replace(str(Path(cache["LLAMA"]).resolve()),"$LLAMA")

    tools = {k:sp.check_output([k,"--version"],text=True).splitlines()[0] for k in ("cc","c++","cmake","ninja")}
    return encode(dict(options=OPTIONS, tools=tools, source=code, patch=delta, server=digest(server),
                       unit=digest(unit.read_bytes()), object=digest(compiled), command=normalize(row["command"]),
                       headers={k:digest((root/k).read_bytes()) for k in HEADERS},
                       database=digest(normalize(encode(database).decode()).encode())))


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--source",type=Path,required=True)
    cli.add_argument("--files",type=Path,required=True)
    args = cli.parse_args()
    sys.stdout.buffer.write(receipt(args.source,digest((args.files/"source.sha256").read_bytes()),
                                    digest((args.files/"release.patch").read_bytes())))
