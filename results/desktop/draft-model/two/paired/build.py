"""Bind the paired Qwen draft to the generated sources, release objects and Linux programs."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from types import ModuleType
import json
import re
import subprocess as sp
import sys

HERE = Path(__file__).resolve().parent
if not (HERE/"native.py").is_file():
    sys.path.insert(0,str(HERE.parent/"native"))
import native

FOUR = Path("results/desktop/avx512/q4-decode/four/build.py")
ROOT = next(d for d in HERE.parents if (d/FOUR).is_file())
BASE = "003be38295959b81ff3d75b563e26d190c6a0f41083093b98f20ef5ed75fe23c"
PARENT = "f5c7f3a56db8be5b430eef55f6fabcee6600cffdf34238fef3ab2b3fa52135f9"
SOURCE = "fd77c7dccb9566c55faeac4214e45723a7c40c31dc3d672995f9c715df7f7eaf"
SERVER = "build/linux/bin/llama-server"
DRIVER,TRACE_DRIVER = "driver/draft.py","driver/trace.py"
NEW = "src/desktop/simple_pair.cmake"
BEFORE = native.BEFORE
SAMPLER = dict(upstream=native.UPSTREAM,speculative=native.SPECULATIVE,accept=native.ACCEPT,
               context=native.CONTEXT,guard=native.GUARD)
need = native.need

# Reuse the CMake settings, normalized commands, object digests and
# Ninja include checks from the four-row study.
code = (ROOT/FOUR).read_bytes()
need(sha256(code).hexdigest()=="8bc0d37808fa454a611673f05e0e4349be398cc91ce22568fc60addf92c6b64e","Release helper")
base = ModuleType("release")
exec(compile(code,str(ROOT/FOUR),"exec"),base.__dict__)
digest,encode,OPTIONS = base.digest,base.encode,base.OPTIONS
GENERATED = base.GENERATED = base.GENERATED|{"desktop-sampling.cpp","desktop-speculative.cpp"}
CONTEXT = "build/linux/desktop-server.cpp"
SAMPLE = "build/linux/desktop-sampling.cpp"
SPEC = "build/linux/desktop-speculative.cpp"
CHECK = "tests/kquants.cpp"
UNITS = base.UNITS = {
    CONTEXT:["src/desktop/simple_kv.hpp"],
    SAMPLE:["src/desktop/greedy.inc"],
    SPEC:["src/desktop/draft.hpp","src/desktop/lookup_budget.hpp","src/desktop/schema_forecast.hpp"],
    CHECK:["src/desktop/simple_kv.hpp","tests/simple_kv.inc"],
}


def binary(path):
    markers = {
        "llama-server":[b"LLMCPU_SIMPLE_PAIR",b"llmcpu simple pair enabled",b"llmcpu simple paired",
                        b"Unexpected paired draft configuration",b"Failed to process paired draft rows",
                        b"llmcpu simple tokenizer verified",b"llmcpu simple matched EOG %zu %d",
                        b"llmcpu simple reused %zu %d",b"Invalid simple draft acceptance"],
        "check-kquants":[b"Draft-simple prefix and all 135 target verdict lengths passed."],
    }
    data = path.read_bytes()
    need(data.startswith(b"\x7fELF") and all(k in data for k in markers[path.name]),"Unrecognized "+path.name)
    return digest(data)


base.binary = binary


def inputs(pins):
    def ledger(items):
        return "".join(h+"  "+k+"\n" for k,h in sorted(items.items())).encode()
    files = {k:h for h,k in (line.split("  ") for line in pins.decode().splitlines())}
    need(ledger(files)==pins and {SERVER,DRIVER,TRACE_DRIVER,NEW}<=files.keys() and
         all(re.fullmatch("[0-9a-f]{64}",h) for h in files.values()),"Launch manifest")
    files.pop(DRIVER)
    files.pop(TRACE_DRIVER)
    server = files.pop(SERVER)
    parent = files|BEFORE
    del parent[NEW]
    need(len(files)==361 and digest(ledger(files))==SOURCE and digest(ledger(parent))==PARENT and
         set(native.AFTER)==set(BEFORE)|{NEW} and all(files.get(k)==h for k,h in native.AFTER.items()),
         "Unexpected source or parent")
    return files,server


def validate(raw,pins):
    _,server = inputs(pins)
    data = json.loads(raw)
    need(encode(data)==raw and set(data)==set("options tools generated units database server checker source sampler".split()),
         "Build record fields")
    need(data["options"]==OPTIONS and data["server"]==server and data["source"]==SOURCE and data["sampler"]==SAMPLER,
         "Different release settings, sampler, server or input")
    tools = data["tools"]
    need(set(tools)=={"cc","c++","ninja","cmake"} and all(type(s) is str and s for s in tools.values()),"Tool versions")
    generated,units = data["generated"],data["units"]
    need(GENERATED<=generated.keys() and all(re.fullmatch(r"desktop-[\w-]+\.c(pp)?",k) for k in generated),
         "Generated sources")
    need(set(units)==set(UNITS),"Compiled files")
    for k,u in units.items():
        need(set(u)=={"command","object","includes"} and u["includes"]==UNITS[k],"Different includes for "+k)
        cmd = u["command"].split()
        need(all(arg in cmd for arg in ("$ROOT/"+k,"-O3","-DNDEBUG","-o","-c")) and
             not any(arg.startswith(("-march=native","-mavx512","-DLLMCPU_TEST_AVX2_ONLY")) for arg in cmd),
             "Unexpected command for "+k)
        if k==CONTEXT:
            need("-Dcommon_context_can_seq_rm=llmcpu_can_seq_rm" in cmd,"Unexpected server compilation")
    built = [data[k] for k in ("checker","server","database")]+[u["object"] for u in units.values()]
    need(len(set(built))==len(built) and all(re.fullmatch("[a-f0-9]{64}",s) for s in [*built,*generated.values()]),
         "Build hashes")
    return data


def dependencies(root):
    """Follow the generated files to the two archives and the linked server."""
    folder = root/"build/linux"

    def linked(target,inputs):
        query = sp.check_output(["ninja","-t","query",target],cwd=folder,text=True)
        # Explicit and implicit inputs count. Order-only edges do not.
        edges = query.split("  outputs:")[0].splitlines()
        paths = {(folder/line.strip().removeprefix("| ")).resolve() for line in edges
                 if line.startswith("    ") and not line.strip().startswith("||")}
        need(all((folder/path).resolve() in paths for path in inputs),"Missing dependency of "+target)

    linked("build.ninja",[root/path for path in (
        "src/desktop/CMakeLists.txt","src/desktop/simple_kv.cmake",NEW,
        ".deps/llama.cpp/common/speculative.cpp",".deps/llama.cpp/common/sampling.cpp",
        ".deps/llama.cpp/tools/server/server-context.cpp")])
    db = json.loads((folder/"compile_commands.json").read_bytes())
    objects = {}
    for row in db:
        source = (Path(row["directory"])/row["file"]).resolve()
        if source.is_relative_to(root):
            objects[str(source.relative_to(root))] = row["output"]
    common = "llama/common/libllama-common.a"
    context = "llama/tools/server/libserver-context.a"
    linked(common,[objects[SPEC],objects[SAMPLE]])
    linked(context,[objects[CONTEXT]])
    linked("bin/llama-server",[common,context])
    linked("bin/check-kquants",[objects[CHECK]])


def receipt(source,pins):
    root = source.resolve(strict=True)
    files,_ = inputs(pins)
    need(all(digest((root/k).read_bytes())==h for k,h in files.items()),"Changed source")
    native.verify(root)
    dependencies(root)
    data = json.loads(base.receipt(root,SOURCE,None))
    del data["patch"]
    raw = encode(data|dict(sampler=SAMPLER))
    validate(raw,pins)
    return raw


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--source",type=Path,required=True)
    cli.add_argument("--pins",type=Path,required=True)
    args = cli.parse_args()
    sys.stdout.buffer.write(receipt(args.source,args.pins.read_bytes()))
