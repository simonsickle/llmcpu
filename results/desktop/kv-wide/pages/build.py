"""Capture the compiled KV memory unit, its dependencies and the executable."""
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
               GGML_AVX512="OFF", GGML_AVX512_VNNI="OFF", BUILD_SHARED_LIBS="OFF",
               GGML_AVAILABLE_BACKENDS="ggml-cpu", GGML_BACKEND_DL="OFF")
HEADERS = ("src/desktop/kv_pages.hpp",)
MARKERS = ("llmcpu KV pages", "LLMCPU_KV_PAGES")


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
    unit = folder/"desktop-memory.cpp"
    upstream = (Path(cache["LLAMA"])/"src/llama-memory.cpp").resolve(strict=True)
    text = upstream.read_text()
    before = "buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft)); // real buffer"
    after = "buf.reset(llmcpu_kv_pages::allocate(ctx, buft, name)); // real buffer"
    expected = f'#include "{root/HEADERS[0]}"\n'+text.replace(before,after)
    if text.count(before)!=1 or unit.read_text().rstrip("\n")!=expected.rstrip("\n"):
        raise ValueError("Unexpected generated memory allocator")
    database = json.loads((folder/"compile_commands.json").read_bytes())
    if any((Path(r["directory"])/r["file"]).resolve()==upstream for r in database):
        raise ValueError("Compiling an additional unmodified memory implementation")
    row, = [r for r in database if (Path(r["directory"])/r["file"]).resolve()==unit]
    obj = (folder/row["output"]).resolve()
    if not obj.is_relative_to(folder) or obj.name!="desktop-memory.cpp.o":
        raise ValueError("Wrong KV memory object")
    lines = sp.check_output(["ninja","-t","deps",str(obj.relative_to(folder))],
                            cwd=folder,text=True).splitlines()
    deps = {(folder/line.strip()).resolve() for line in lines[1:] if line.strip()}
    headers = {root/k for k in HEADERS}|{(Path(cache["LLAMA"])/"ggml/src/ggml-backend-impl.h").resolve()}
    if not lines or "(VALID)" not in lines[0] or not headers<=deps:
        raise ValueError("Missing KV page header dependencies")
    server, compiled = (f.read_bytes() for f in (folder/"bin/llama-server",obj))
    for raw in server, compiled:
        if raw[:4]!=b"\x7fELF" or any(x.encode() not in raw for x in MARKERS):
            raise ValueError("Missing Linux binary or KV page markers")

    def normalize(t):
        return t.replace(str(root),"$ROOT").replace(str(Path(cache["LLAMA"]).resolve()),"$LLAMA")

    tools = {k:sp.check_output([k,"--version"],text=True).splitlines()[0] for k in ("cc","c++","cmake","ninja")}
    return encode(dict(options=OPTIONS, tools=tools, source=code, patch=delta, server=digest(server),
                       upstream=digest(upstream.read_bytes()),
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
