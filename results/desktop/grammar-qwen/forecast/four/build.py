"""Capture the Qwen3 4B forecast build, including the two consumers of the header."""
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
HEADER = "src/desktop/schema_forecast.hpp"
UNITS = ("desktop-speculative.cpp","suffix.cpp","desktop-model.cpp")


def digest(data):
    return sha256(data).hexdigest()


def encode(doc):
    return (json.dumps(doc,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()


def receipt(root,source,delta):
    root = root.resolve(strict=True)
    b = root/"build/linux"
    cache = dict(re.findall(r"^(\w+):\w+=(.*)$",(b/"CMakeCache.txt").read_text(),re.M))
    if (Path(cache["CMAKE_HOME_DIRECTORY"]).resolve()!=root/"src/desktop" or
            any(cache.get(k)!=v for k,v in OPTIONS.items())):
        raise ValueError("Expected a Linux CPU release build")
    model = (b/"desktop-model.cpp").read_text()
    if ('!std::strcmp(preset,"qwen3-4b") && arch == LLM_ARCH_QWEN3 && width == 2560 && layers == 36' not in model
            or "llmcpu checked grammar head" not in model or "vocab.n_tokens() != 151936" not in model):
        raise ValueError("Missing Qwen3 4B head validation")
    generated = {p.name:digest(p.read_bytes()) for p in b.glob("desktop-*") if p.suffix in (".c",".cpp")}
    forecast = (b/"desktop-speculative.cpp").read_text()
    positions = [forecast.index(x) for x in ("schema_forecast.hpp", "SchemaForecast::configured(only_lookup)",
                                             "schema_forecast.begin();", "schema_forecast.extend(")]
    if positions!=sorted(positions) or '"qwen3-4b"' not in (root/HEADER).read_text():
        raise ValueError("Missing Qwen3 4B forecast selector")

    def normalize(s):
        return s.replace(str(root),"$ROOT").replace(str(Path(cache["LLAMA"]).resolve()),"$LLAMA")

    db = json.loads((b/"compile_commands.json").read_bytes())
    watch = {b/UNITS[0], root/"src/desktop"/UNITS[1], b/UNITS[2]}
    units = {}
    for row in db:
        path = (Path(row["directory"])/row["file"]).resolve()
        if path.parent.name=="Unity":
            includes = re.findall(r'^#include "([^"]+)"',path.read_text(),re.M)
            targets = {Path(f) for f in includes}&watch
        else:
            targets = {path}&watch
        for target in targets:
            obj = (b/row["output"]).resolve()
            if not obj.is_relative_to(b) or target.name in units:
                raise ValueError("Unexpected duplicate or external object")
            deps = sp.check_output(["ninja","-t","deps",str(obj.relative_to(b))],cwd=b,text=True).splitlines()
            found = {(b/s.strip()).resolve() for s in deps[1:] if s.strip()}
            required = [target]+([root/HEADER] if target.name!=UNITS[2] else [])
            if not deps or "(VALID)" not in deps[0] or not set(required)<=found:
                raise ValueError("Missing compiler dependencies for "+str(target))
            units[target.name] = dict(command=normalize(row["command"]),object=digest(obj.read_bytes()),
                                      source=digest(target.read_bytes()),inputs=[normalize(str(s)) for s in required])
    if set(units)!=set(UNITS):
        raise ValueError("Missing compiled forecast inputs "+str(set(UNITS)-set(units)))
    server = (b/"bin/llama-server").read_bytes()
    if not server.startswith(b"\x7fELF") or not all(k in server for k in (
            b"qwen3-4b",b"LLMCPU_SCHEMA_SEED",b"LLMCPU_SCHEMA_WIDE",b"llmcpu checked grammar head")):
        raise ValueError("Missing executable or forecast controls")
    tools = {name:sp.check_output([name,"--version"],text=True).splitlines()[0]
             for name in ("cc","c++","cmake","ninja")}
    return encode(dict(tools=tools,options=OPTIONS,generated=generated,units=units,server=digest(server),
                       source=source,patch=delta,database=digest(normalize(encode(db).decode()).encode())))


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--files",type=Path,required=True)
    opt = parser.parse_args()
    sys.stdout.buffer.write(receipt(opt.source,digest((opt.files/"source.sha256").read_bytes()),
                                    digest((opt.files/"release.patch").read_bytes())))
