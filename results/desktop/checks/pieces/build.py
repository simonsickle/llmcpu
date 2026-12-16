"""Bind the checker to the compiled desktop vocabulary and its dependencies."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess as sp
import sys

OPTIONS = dict(CMAKE_GENERATOR="Ninja", CMAKE_BUILD_TYPE="Release", CMAKE_EXPORT_COMPILE_COMMANDS="ON",
               LLMCPU_TEST_AVX2_ONLY="OFF", LLMCPU_REFERENCE_ONLY="OFF", LLMCPU_PROFILE="OFF",
               GGML_NATIVE="OFF", GGML_AVX2="ON", GGML_OPENMP="OFF", BUILD_SHARED_LIBS="OFF",
               GGML_AVAILABLE_BACKENDS="ggml-cpu", GGML_BACKEND_DL="OFF")
HEADER = "src/desktop/vocab.hpp"
MARKS = ("llmcpu direct BPE pieces", "llmcpu parallel BPE vocabulary", "LLMCPU_BYTE_PIECES")


def digest(raw):
    return sha256(raw).hexdigest()


def encode(data):
    return (json.dumps(data,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()


def receipt(root, source, patch):
    root = root.resolve(strict=True)
    b = root/"build/linux"
    options = dict(re.findall(r"^(\w+):\w+=(.*)$",(b/"CMakeCache.txt").read_text(),re.M))
    if any(options.get(k)!=v for k,v in OPTIONS.items()) or Path(options["CMAKE_HOME_DIRECTORY"])!=root/"src/desktop":
        raise ValueError("Expected a Linux release CPU build")
    llama = Path(options["LLAMA"]).resolve(strict=True)
    upstream = llama/"src/llama-vocab.cpp"
    unit = b/"desktop-vocab.cpp"
    generated = unit.read_text()
    if not generated.startswith(f'#include "{root/HEADER}"\n') or any(generated.count(m)!=1 for m in MARKS[:2]):
        raise ValueError("Unexpected generated vocabulary")
    # The pinned CMake build can fold the private copy into a Unity translation unit.
    units = {unit}
    for p in (b/"llama/src/CMakeFiles/llama.dir/Unity").glob("*.cxx"):
        if f'#include "{unit}"' in p.read_text():
            units.add(p)
    commands = json.loads((b/"compile_commands.json").read_bytes())
    row, = [r for r in commands if (Path(r["directory"])/r["file"]).resolve() in units]
    obj = (b/row["output"]).resolve()
    lines = sp.check_output(["ninja","-t","deps",str(obj.relative_to(b))],cwd=b,text=True).splitlines()
    deps = {(b/line.strip()).resolve() for line in lines[1:] if line.strip()}
    if not lines or "(VALID)" not in lines[0] or not {unit,root/HEADER}<=deps or upstream in deps:
        raise ValueError("Incomplete vocabulary dependencies")
    binary = (b/"bin/check-desktop-logits").read_bytes()
    compiled = obj.read_bytes()
    for data in (compiled,binary):
        if data[:4]!=b"\x7fELF" or any(m.encode() not in data for m in MARKS):
            raise ValueError("Missing checker or byte-decoding markers")

    def clean(text):
        return text.replace(str(root),"$ROOT").replace(str(llama),"$LLAMA")

    tools = {k:sp.check_output([k,"--version"],text=True).splitlines()[0] for k in ("cc","c++","cmake","ninja")}
    return encode(dict(source=source,patch=patch,checker=digest(binary),header=digest((root/HEADER).read_bytes()),
                       upstream=digest(upstream.read_bytes()),unit=digest(unit.read_bytes()),object=digest(compiled),
                       options=OPTIONS,tools=tools,command=clean(row["command"]),
                       database=digest(clean(encode(commands).decode()).encode())))


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--files",type=Path,required=True)
    a = p.parse_args()
    sys.stdout.buffer.write(receipt(a.source,digest((a.files/"source.sha256").read_bytes()),
                                    digest((a.files/"release.patch").read_bytes())))
