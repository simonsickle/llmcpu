"""Bind the token proposal path, both row header consumers and the CPU server."""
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
HEADER = "src/desktop/row_forecast.hpp"
SUFFIX = "src/desktop/suffix.cpp"
VERIFY = "build/linux/desktop-speculative.cpp"
INPUTS = (HEADER,"src/desktop/splice.hpp")
MARKERS = (b"LLMCPU_JSON_ROWS",b"llmcpu JSON rows")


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
    generated = (root/VERIFY).read_text()
    offsets = [generated.index(x) for x in ("splice.hpp","splice.begin(","splice.refit(","splice.propose(")]
    if offsets!=sorted(offsets) or "RowForecast::json_rows(" not in (root/SUFFIX).read_text():
        raise ValueError("Missing splice planner")

    def clean(s):
        return s.replace(str(root),"$ROOT").replace(str(Path(cache["LLAMA"]).resolve()),"$LLAMA")

    database = json.loads((b/"compile_commands.json").read_bytes())
    units = {}
    for key in (SUFFIX,VERIFY):
        row, = [e for e in database if (Path(e["directory"])/e["file"]).resolve()==root/key]
        obj = (b/row["output"]).resolve()
        if not obj.is_relative_to(b) or obj.name!=Path(key).name+".o":
            raise ValueError("Wrong proposal object")
        deps = sp.check_output(["ninja","-t","deps",str(obj.relative_to(b))],cwd=b,text=True).splitlines()
        found = {(b/s.strip()).resolve() for s in deps[1:] if s.strip()}
        if not deps or "(VALID)" not in deps[0] or not {root/f for f in (key,*INPUTS)}<=found:
            raise ValueError("Missing proposal dependencies")
        data = obj.read_bytes()
        if key==SUFFIX and not all(marker in data for marker in MARKERS):
            raise ValueError("Missing JSON selector")
        units[key] = dict(command=clean(row["command"]),source=digest((root/key).read_bytes()),object=digest(data))
    server = (b/"bin/llama-server").read_bytes()
    if not server.startswith(b"\x7fELF") or not all(marker in server for marker in MARKERS):
        raise ValueError("Missing CPU server or JSON row markers")
    tools = {name:sp.check_output([name,"--version"],text=True).splitlines()[0]
             for name in ("cc","c++","cmake","ninja")}
    return encode(dict(tools=tools,options=OPTIONS,units=units,server=digest(server),source=source,patch=delta,
                       headers={k:digest((root/k).read_bytes()) for k in INPUTS},
                       database=digest(clean(encode(database).decode()).encode())))


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--source",type=Path,required=True)
    cli.add_argument("--files",type=Path,required=True)
    a = cli.parse_args()
    sys.stdout.buffer.write(receipt(a.source,digest((a.files/"source.sha256").read_bytes()),
                                    digest((a.files/"release.patch").read_bytes())))
