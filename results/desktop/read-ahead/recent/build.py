"""Record CMake configuration, server and the inputs to the recent-route pilot."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess as sp
import sys

OPTIONS = dict(CMAKE_GENERATOR="Ninja",CMAKE_BUILD_TYPE="Release",CMAKE_EXPORT_COMPILE_COMMANDS="ON",
               LLMCPU_TEST_AVX2_ONLY="OFF",LLMCPU_REFERENCE_ONLY="OFF",LLMCPU_PROFILE="OFF",
               GGML_NATIVE="OFF",GGML_AVX2="ON",GGML_OPENMP="OFF",GGML_CPU_REPACK="ON",
               GGML_AVX512="OFF",GGML_AVX512_VNNI="OFF",BUILD_SHARED_LIBS="OFF")
UNITS = {"desktop-context.cpp","weights.cpp"}
HEADERS = ["src/desktop/raw_demand.hpp","src/desktop/raw_recent.hpp"]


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
    text = (folder/"desktop-context.cpp").read_text()
    order = [text.index(x) for x in (
        "llmcpu::RawRecent::context();", "llmcpu::RawRecent::graph();",
        "llmcpu::RawRecent recent;", "recent.start(", "raw.recent=&recent;",
        "recent.finish(raw,result==GGML_STATUS_SUCCESS);", "recent.report();")]
    if order!=sorted(order) or text.count("raw_recent.hpp")!=1 or text.count("recent.report();")!=1:
        raise ValueError("Missing recent-route checks in the generated context")
    def normalize(s):
        return s.replace(str(root),"$ROOT").replace(str(Path(cache["LLAMA"]).resolve()),"$LLAMA")

    generated = {p.name:digest(p.read_bytes()) for p in folder.glob("desktop-*") if p.suffix in (".c",".cpp")}
    db = json.loads((folder/"compile_commands.json").read_bytes())
    sources = {folder/"desktop-context.cpp",root/"src/desktop/weights.cpp"}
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
            deps = sp.check_output(["ninja","-t","deps",str(obj.relative_to(folder))],
                                   cwd=folder,text=True).splitlines()
            included = {(folder/s.strip()).resolve() for s in deps[1:] if s.strip()}
            if not deps or "(VALID)" not in deps[0] or any(root/f not in included for f in HEADERS):
                raise ValueError("Missing recent headers in " + str(source))
            units[source.name] = dict(object=digest(obj.read_bytes()),command=normalize(row["command"]),
                                      source=digest(source.read_bytes()),includes=HEADERS)
    if set(units)!=UNITS:
        raise ValueError("Missing compiled recent-route inputs "+str(UNITS-units.keys()))
    server = (folder/"bin/llama-server").read_bytes()
    if server[:4]!=b"\x7fELF" or b"llmcpu raw GGUF recent mode" not in server or b"LLMCPU_RAW_RECENT" not in server:
        raise ValueError("Missing recent-route instrumentation or Linux executable")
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
