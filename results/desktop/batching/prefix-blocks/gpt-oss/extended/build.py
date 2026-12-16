"""Bind extended GPT-OSS rewind to the compiled CPU context, server and Release binary."""
from argparse import ArgumentParser
from pathlib import Path
from types import ModuleType
from hashlib import sha256
import json
import re
import subprocess as sp
import sys

KV = Path("results/desktop/kv-wide/pages/build.py")
ROOT = next(p for p in Path(__file__).resolve().parents if (p/KV).is_file())
pages = ModuleType("kv_build")
pages.__file__ = str(ROOT/KV)
source = (ROOT/KV).read_bytes()
if sha256(source).hexdigest()!="3aa1199d0c79130cc055a957391f69da44ce2098868a065a78591e3681f8c950":
    raise ValueError("Changed KV build verifier")
exec(compile(source, pages.__file__, "exec"), pages.__dict__)
digest, encode, OPTIONS = pages.digest, pages.encode, pages.OPTIONS
HEADER = "src/desktop/slots.hpp"
RULE = "src/desktop/prefix_blocks.cmake"
CONTEXT = "src/desktop/prefix_oss.inc"
UNITS = {
    "server": ("tools/server/server-context.cpp", (HEADER,),
               (b"LLMCPU_PREFIX_REWIND", b"llmcpu_prefix_rewind", b"prefix_oss_extended")),
    "context": ("src/llama-context.cpp", (HEADER,CONTEXT), (b"prefix_oss_extended",))
}


def receipt(root, base, parent, code, delta):
    root = root.resolve(strict=True)
    folder = root/"build/linux"
    info = json.loads(pages.receipt(root,code,delta))
    cache = (folder/"CMakeCache.txt").read_text()
    llama = Path(re.search(r"^LLAMA:PATH=(.*)$",cache,re.M)[1]).resolve()
    commands = json.loads((folder/"compile_commands.json").read_bytes())
    binary = (folder/"bin/llama-server").read_bytes()
    if digest(binary)!=info["server"]:
        raise ValueError("Server changed")
    units = {}
    for label,(original,headers,markers) in UNITS.items():
        unit = folder/("desktop-"+label+".cpp")
        upstream = llama/original
        # llama may compile the context inside a generated Unity file.
        rows = []
        for r in commands:
            p = (Path(r["directory"])/r["file"]).resolve()
            includes = p.read_text() if p.parent.name=="Unity" else ""
            if p==upstream or str(upstream) in includes:
                raise ValueError("Unexpected additional unmodified unit")
            if p==unit or str(unit) in includes:
                rows.append(r)
        row, = rows
        obj = (folder/row["output"]).resolve()
        lines = sp.check_output(["ninja","-t","deps",str(obj.relative_to(folder))],
                                cwd=folder,text=True).splitlines()
        deps = {(folder/s.strip()).resolve() for s in lines[1:] if s.strip()}
        if not lines or "(VALID)" not in lines[0] or not {unit,*(root/k for k in headers)}<=deps:
            raise ValueError("Missing compiled prefix dependencies")
        compiled = obj.read_bytes()
        if label=="server" and not all(k in unit.read_bytes() for k in (*markers,b"even-384")):
            raise ValueError("Missing extended selector or slot marker")
        if compiled[:4]!=b"\x7fELF" or any(k not in data for k in markers for data in (compiled,binary)):
            raise ValueError("Missing GPT-OSS rewind controls")
        command = row["command"].replace(str(root),"$ROOT").replace(str(llama),"$LLAMA")
        units[label] = dict(upstream=digest(upstream.read_bytes()),unit=digest(unit.read_bytes()),
                            object=digest(compiled),command=command)
    info.update(base=base,parent=parent,units=units,
                inputs={k:digest((root/k).read_bytes()) for k in (HEADER,RULE,CONTEXT)})
    return encode(info)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--files",type=Path,required=True)
    a = p.parse_args()
    sys.stdout.buffer.write(receipt(a.source,(a.files/"base").read_text().strip(),
                                    *(digest((a.files/k).read_bytes()) for k in
                                      ("parent.sha256","source.sha256","release.patch"))))
