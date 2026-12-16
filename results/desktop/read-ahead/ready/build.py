"""Record CMake configuration, server and all compiled inputs to the scheduling change."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess as sp
import sys

HERE = Path(__file__).resolve().parent
if not (HERE/"native.py").is_file():
    sys.path.insert(0,str(HERE.parent/"ready"))
import native

OPTIONS = dict(CMAKE_GENERATOR="Ninja",CMAKE_BUILD_TYPE="Release",CMAKE_EXPORT_COMPILE_COMMANDS="ON",
               LLMCPU_TEST_AVX2_ONLY="OFF",LLMCPU_REFERENCE_ONLY="OFF",LLMCPU_PROFILE="OFF",
               GGML_NATIVE="OFF",GGML_AVX2="ON",GGML_OPENMP="OFF",GGML_CPU_REPACK="ON",
               GGML_AVX512="OFF",GGML_AVX512_VNNI="OFF",BUILD_SHARED_LIBS="OFF")
UNITS = {"desktop-matmul.c","desktop-context.cpp","dispatch.cpp","weights.cpp"}


def encode(data):
    return (json.dumps(data,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()


def digest(data):
    return sha256(data).hexdigest()


def receipt(root,code,delta):
    root = root.resolve(strict=True)
    folder = root/"build/linux"
    cache = dict(re.findall(r"^(\w+):\w+=(.*)$",(folder/"CMakeCache.txt").read_text(),re.M))
    if Path(cache["CMAKE_HOME_DIRECTORY"]).resolve()!=root/"src/desktop" or any(
            cache.get(k)!=v for k,v in OPTIONS.items()):
        raise ValueError("Expected a Linux CPU release server")
    native.generated(root,folder)
    def normalize(s):
        return s.replace(str(root),"$ROOT").replace(str(Path(cache["LLAMA"]).resolve()),"$LLAMA")

    generated = {p.name:digest(p.read_bytes()) for p in folder.glob("desktop-*") if p.suffix in (".c",".cpp")}
    db = json.loads((folder/"compile_commands.json").read_bytes())
    sources = {folder/"desktop-matmul.c",folder/"desktop-context.cpp",
               root/"src/desktop/dispatch.cpp",root/"src/desktop/weights.cpp"}
    units = {}
    for row in db:
        path = (Path(row["directory"])/row["file"]).resolve()
        if path.parent.name=="Unity":
            includes = re.findall(r'^#include "([^"]+)"',path.read_text(),re.M)
            files = {Path(s) for s in includes}&sources
        else:
            files = {path}&sources
        for source in files:
            obj = (folder/row["output"]).resolve()
            if not obj.is_relative_to(folder) or source.name in units:
                raise ValueError("Unexpected build target "+source.name)
            units[source.name] = dict(object=digest(obj.read_bytes()),command=normalize(row["command"]),
                                      source=digest(source.read_bytes()))
    if set(units)!=UNITS:
        raise ValueError("Missing compiled scheduler inputs "+str(UNITS-units.keys()))
    server = (folder/"bin/llama-server").read_bytes()
    if server[:4]!=b"\x7fELF" or b"llmcpu raw GGUF ready mode" not in server:
        raise ValueError("Missing scheduler or Linux executable")
    versions = {tool:sp.check_output([tool,"--version"],text=True).splitlines()[0]
                for tool in ("cc","c++","cmake","ninja")}
    return encode(dict(tools=versions,options=OPTIONS,generated=generated,units=units,
                       database=digest(normalize(encode(db).decode()).encode()),
                       server=digest(server),source=code,patch=delta))


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--source",type=Path,required=True)
    cli.add_argument("--files",type=Path,required=True)
    args = cli.parse_args()
    sys.stdout.buffer.write(receipt(args.source,digest((args.files/"source.sha256").read_bytes()),
                                    digest((args.files/"release.patch").read_bytes())))
