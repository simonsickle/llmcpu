"""Bind the Linux release build to the sampler, draft-KV guard and exact inputs."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from types import ModuleType
import json
import re
import sys

HERE = Path(__file__).resolve().parent
if not (HERE/"native.py").is_file():
    sys.path.insert(0,str(HERE.parent/"native"))
import native

FOUR = Path("results/desktop/avx512/q4-decode/four/build.py")
ROOT = next(d for d in HERE.parents if (d/FOUR).is_file())
BASE = "1ddb456db916d974c12ae93783ea0c2cc2cc310086f0374ecc276fd2140f2cf1"
PARENT = "485b78e0047725628c8c731c91906d74f04e7dae48bb619c9543b4069918ae05"
SOURCE = "88e44f2a6b820c3f0c30c40545b9dd9c862816d98a110af8da93a81efca1368b"
SERVER = "build/linux/bin/llama-server"
DRIVER = "driver/stop.py"
BEFORE = {
    "src/desktop/simple_kv.cmake":"d3627eb58c1fee85a43f2230392db29803476a801508427dd05b3a29af8d9ca4",
    "src/desktop/simple_kv.hpp":native.OLD,
    "tests/simple_kv.inc":"a29b9b17158b19949458ac037d459719d309ce181e3289d0b64ad4439683262c",
}
SAMPLER = dict(upstream=native.UPSTREAM,accept=native.ACCEPT,context=native.CONTEXT,guard=native.GUARD)
need = native.need

# The existing helper verifies CMake settings, normalized commands, object
# digests and Ninja's dependency records without rebuilding anything.
code = (ROOT/FOUR).read_bytes()
need(sha256(code).hexdigest()=="8bc0d37808fa454a611673f05e0e4349be398cc91ce22568fc60addf92c6b64e","Release helper")
base = ModuleType("release")
exec(compile(code,str(ROOT/FOUR),"exec"),base.__dict__)
digest,encode,OPTIONS = base.digest,base.encode,base.OPTIONS
GENERATED = base.GENERATED = base.GENERATED|{"desktop-sampling.cpp"}
CONTEXT = "build/linux/desktop-server.cpp"
UNITS = base.UNITS = {
    CONTEXT:["src/desktop/simple_kv.hpp"],
    "build/linux/desktop-sampling.cpp":["src/desktop/greedy.inc"],
    "tests/kquants.cpp":["src/desktop/simple_kv.hpp","tests/simple_kv.inc"],
}


def binary(path):
    markers = {
        "llama-server":[b"llmcpu simple tokenizer verified",b"llmcpu simple matched EOG %zu %d",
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
    need(ledger(files)==pins and {SERVER,DRIVER}<=files.keys() and
         all(re.fullmatch("[0-9a-f]{64}",h) for h in files.values()),"Launch manifest")
    files.pop(DRIVER)
    server = files.pop(SERVER)
    need(len(files)==360 and digest(ledger(files))==SOURCE and digest(ledger(files|BEFORE))==PARENT and
         all(files[k]==h for k,h in native.AFTER.items()),"Unexpected source or parent")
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
        cmd = u["command"].split()
        need(set(u)=={"command","object","includes"} and u["includes"]==UNITS[k] and
             all(arg in cmd for arg in ("$ROOT/"+k,"-O3","-DNDEBUG","-o","-c")) and
             not any(arg.startswith(("-march=native","-mavx512","-DLLMCPU_TEST_AVX2_ONLY")) for arg in cmd),
             "Wrong command or includes for "+k)
        if k==CONTEXT:
            need("-Dcommon_context_can_seq_rm=llmcpu_can_seq_rm" in cmd,"Unexpected server compilation")
    built = [data[k] for k in ("checker","server","database")]+[u["object"] for u in units.values()]
    need(len(set(built))==len(built) and all(re.fullmatch("[a-f0-9]{64}",s) for s in [*built,*generated.values()]),
         "Build hashes")
    return data


def receipt(source,pins):
    root = source.resolve(strict=True)
    files,_ = inputs(pins)
    need(all(digest((root/k).read_bytes())==h for k,h in files.items()),"Changed source")
    native.verify(root)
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
