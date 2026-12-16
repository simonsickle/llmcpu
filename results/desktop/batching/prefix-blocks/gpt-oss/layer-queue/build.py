"""Record the release server, generated selector and its compiler invocation."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess as sp
import sys

HERE = Path(__file__).resolve().parent
if not (HERE/"native.py").is_file():
    sys.path.insert(0,str(HERE.parent/"cli"))
import native

OPTIONS = dict(CMAKE_GENERATOR="Ninja", CMAKE_BUILD_TYPE="Release", CMAKE_EXPORT_COMPILE_COMMANDS="ON",
               LLMCPU_TEST_AVX2_ONLY="OFF", LLMCPU_REFERENCE_ONLY="OFF", LLMCPU_PROFILE="OFF",
               GGML_NATIVE="OFF", GGML_AVX2="ON", GGML_OPENMP="OFF", GGML_CPU_REPACK="ON",
               GGML_AVX512="OFF", GGML_AVX512_VNNI="OFF", BUILD_SHARED_LIBS="OFF")
REQUIRED = {"desktop-context.cpp", "desktop-graph.cpp", "desktop-server.cpp", "desktop-ops.cpp"}


def encode(data):
    return (json.dumps(data, indent=2, sort_keys=True, allow_nan=False)+"\n").encode()


def digest(data):
    return sha256(data).hexdigest()


def receipt(source, code, delta):
    root = source.resolve()
    folder = root/"build/linux"
    cache = dict(re.findall(r"^(\w+):\w+=(.*)$", (folder/"CMakeCache.txt").read_text(), re.M))
    if Path(cache["CMAKE_HOME_DIRECTORY"]).resolve()!=root/"src/desktop":
        raise ValueError("Different build tree")
    if any(cache.get(k)!=v for k,v in OPTIONS.items()):
        raise ValueError("Expected a Linux CPU release build")

    def normalize(s):
        return s.replace(str(root),"$ROOT").replace(str(Path(cache["LLAMA"]).resolve()),"$LLAMA")

    db = json.loads((folder/"compile_commands.json").read_bytes())
    generated = {p.name:digest(p.read_bytes()) for p in folder.glob("desktop-*") if p.suffix in (".c",".cpp")}
    unit = folder/"desktop-server.cpp"
    if not REQUIRED<=generated.keys():
        raise ValueError("Missing generated sources")
    # Check that CMake inserted the same policy that the two fixture builds tested.
    selector = native.between((root/"src/desktop/prefix_blocks.cmake").read_text(),
                              'slot.n_ctx   = n_ctx_slot();" [=[\n', '\n]=])')
    text = unit.read_text()
    if (text.count(selector)!=1 or text.count('res["llmcpu_prefix_reads"] = "layer"')!=1 or
            'option("LLMCPU_RAW_DEMAND","1")' not in selector):
        raise ValueError("Different server policy")
    row, = [r for r in db if (Path(r["directory"])/r["file"]).resolve()==unit]
    if Path(row["directory"]).resolve()!=folder:
        raise ValueError("Different compiler directory")
    obj = (folder/row["output"]).resolve()
    if not obj.is_relative_to(folder) or obj.name!="desktop-server.cpp.o":
        raise ValueError("Wrong server object")
    server = (folder/"bin/llama-server").read_bytes()
    if not server.startswith(b"\x7fELF") or b"llmcpu_prefix_reads" not in server:
        raise ValueError("Missing Linux server with the layer reader")
    tools = {tool:sp.check_output([tool,"--version"],text=True).splitlines()[0]
             for tool in ("cc","c++","cmake","ninja")}
    return encode(dict(options=OPTIONS, tools=tools, generated=generated, command=normalize(row["command"]),
                       database=digest(normalize(encode(db).decode()).encode()), object=digest(obj.read_bytes()),
                       fixture=digest(native.render(root).encode()), selector=digest(selector.encode()),
                       server=digest(server), source=code, patch=delta))


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--source",type=Path,required=True)
    cli.add_argument("--files",type=Path,required=True)
    a = cli.parse_args()
    sys.stdout.buffer.write(receipt(a.source,digest((a.files/"source.sha256").read_bytes()),
                                    digest((a.files/"release.patch").read_bytes())))
