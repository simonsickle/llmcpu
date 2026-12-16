"""Check the release build and 256-bit Q4_K functions in both linked Linux programs."""
from argparse import ArgumentParser
import gzip
import json
from pathlib import Path
import re
import subprocess as sp
import sys
from types import ModuleType

HERE = Path(__file__).resolve().parent
path = HERE/"identity.py"
identity = ModuleType("narrow_identity")
identity.__file__ = str(path)
exec(compile(path.read_bytes(),str(path),"exec"),identity.__dict__)
need,digest = identity.need,identity.digest
FOUR = Path("results/desktop/avx512/q4-decode/four/build.py")
ROOT = next(p for p in HERE.parents if (p/FOUR).is_file())
BASE = "8a31e4cb612b7b87166ee7ab3408e2c45b014d38f815d220742e0fad3d1b338a"
PARENT = "88e44f2a6b820c3f0c30c40545b9dd9c862816d98a110af8da93a81efca1368b"
SERVER = "build/linux/bin/llama-server"
ASSEMBLY = "src/desktop/kquants.S"
VECTOR = "src/desktop/kquants_vl.S"
DISPATCH = "src/desktop/dispatch.cpp"
INCLUDE = "src/desktop/q4raw_256.inc"
KERNEL = "efad3f189296de4cac1f2a35c48c162dd1b6d09fc55326f30d4737339b9cfce1"
MARKERS = (b"LLMCPU_Q4_RAW_BATCH",b"llmcpu Q4_K raw rows %s\n")

# Reuse the release configuration, Ninja dependency checks and command normalization.
path = ROOT/FOUR
body = path.read_bytes()
need(digest(body)=="8bc0d37808fa454a611673f05e0e4349be398cc91ce22568fc60addf92c6b64e","Build helper")
base = ModuleType("four_row_build")
exec(compile(body,str(path),"exec"),base.__dict__)
encode,OPTIONS,GENERATED = base.encode,base.OPTIONS,base.GENERATED
UNITS = base.UNITS = {
    ASSEMBLY:[INCLUDE],
    VECTOR:[ASSEMBLY,INCLUDE],
    DISPATCH:["src/desktop/rows.h","src/desktop/cpu.hpp"],
    "tests/kquants.cpp":["tests/q4raw.inc"],
}


def manifest(raw):
    entries = {key:h for h,key in (line.split() for line in raw.decode().splitlines())}
    need(raw==ledger(entries),"Source manifest ordering")
    return entries


def ledger(entries):
    return "".join(h+"  "+key+"\n" for key,h in sorted(entries.items())).encode()


BEFORE = {
    "scripts/bench_avx512.py":"0db7cfa4bc42d6285d50e0127f8145c148c2b948bd36a9ff9d2abba839f87598",
    "scripts/check_desktop_avx2.py":"bd6122813060645a46ad79f3a615d873f0ce5afb7a62907afd4d2634ef4c9617",
    "src/desktop/dispatch.cpp":"29b2f6e03b79b294fd7a02f0bb1fe0e22c2d471686cd90759df0ad07806385d4",
    "src/desktop/q4raw_256.inc":"448aabd492a4168176dee219cc873cc337ede442fefa383bf8117f7920ea59b1",
    "src/desktop/rows.h":"f3ffb68c3b27f213b1ccf58d0dba674c0ba934b6c924120b6d6006f22ac9a384",
    "tests/q4raw.inc":"dbd48c546fe1eef8b2c02f3d49191d9af9172c1cd7cf78f8943e71008807edca",
    "tests/test_desktop.py":"e7d6d3f15e040173128747eadade662d2a9d2b782aa28baa6f4fc9946cd76b7f",
}


def check_sources(files,source):
    code = {k:h for k,h in files.items() if not k.startswith(("build/","driver/"))}
    need(len(code)==360 and digest(ledger(code|BEFORE))==PARENT and digest(ledger(code))==source and
         code.get(INCLUDE)==KERNEL and
         all(code[k]!=h and re.fullmatch("[0-9a-f]{64}",code[k]) for k,h in BEFORE.items()),
         "Expected only the seven Q4_K changes")


def binary(path):
    data = path.read_bytes()
    need(data.startswith(b"\x7fELF") and all(s in data for s in MARKERS),"Missing Q4_K controls in "+path.name)
    return digest(data)


base.binary = binary


def check_build(raw,files,source,delta):
    data = json.loads(raw)
    need(encode(data)==raw and set(data)=={"server","checker","source","patch","identity","options",
         "database","generated","units","tools"},"Unexpected build record")
    need(data["options"]==OPTIONS and (data["server"],data["source"],data["patch"])==
         (files[SERVER],source,delta),"Wrong binary or inputs")
    check_sources(files,source)
    generated,units = data["generated"],data["units"]
    need(GENERATED<=generated.keys() and all(re.fullmatch(r"desktop-[\w-]+\.c(pp)?",k) for k in generated),
         "Generated sources")
    need(set(units)==set(UNITS),"Missing translation unit")
    for k,u in units.items():
        cmd = u["command"].split()
        need(set(u)=={"command","includes","object"} and u["includes"]==UNITS[k] and
             {"$ROOT/"+k,"-O3","-DNDEBUG","-o","-c"}<=set(cmd) and
             not any(arg.startswith(("-mavx512","-march=native","-DLLMCPU_TEST_AVX2_ONLY")) for arg in cmd),
             "Wrong compile command or dependencies for "+k)
    expected = identity.expected([units[k]["object"] for k in (ASSEMBLY,VECTOR)],
                                 [data["checker"],data["server"]])
    need(encode(data["identity"])==encode(expected),"Q4_K instructions or table hashes")
    built = [data[k] for k in ("server","checker","database")]+[u["object"] for u in units.values()]
    need(len(set(built))==len(built) and all(re.fullmatch("[0-9a-f]{64}",h)
         for h in [*built,*generated.values(),source,delta]),"Build hashes")
    need(set(data["tools"])=={"cc","c++","cmake","ninja"} and
         all(isinstance(s,str) and s for s in data["tools"].values()),"Tool versions")


def receipt(source,code,delta):
    root = source.resolve()
    folder = root/"build/linux"
    data = json.loads(base.receipt(root,code,delta))
    db = json.loads((folder/"compile_commands.json").read_bytes())

    def product(key):
        row, = [r for r in db if (Path(r["directory"])/r["file"]).resolve()==root/key]
        obj = folder/row["output"]
        need(digest(obj.read_bytes())==data["units"][key]["object"],"Changed object "+key)
        return obj

    def refs(path):
        nm = sp.check_output(["nm","-u",path],text=True)
        return set(re.findall(r"^\s*U (\w+)$",nm,re.M))

    dispatch = product(DISPATCH)
    binary(dispatch)
    need(set(identity.MAIN)<=refs(dispatch),"Missing 256-bit dispatch references")
    need((set(identity.VL)|{"llmcpu_use_vl"})<=refs(product(ASSEMBLY)),"Missing VL references")
    need("llmcpu_q4_batch" in refs(product("tests/kquants.cpp")),"Missing native regression call")
    symbols = sp.check_output(["nm","--defined-only",dispatch],text=True)
    need(re.search(r" T llmcpu_q4_batch$",symbols,re.M),"Missing batch selector")
    data["identity"] = identity.verify(product(ASSEMBLY),product(VECTOR),folder/"bin/check-kquants",root/SERVER)
    return encode(data)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True,help="Source with completed Linux Release build")
    parser.add_argument("--files",type=Path,required=True,help="Directory with source.sha256 and release.patch[.gz]")
    args = parser.parse_args()
    raw = (args.files/"source.sha256").read_bytes()
    files,code = manifest(raw),digest(raw)
    check_sources(files,code)
    need(all(digest((args.source/k).read_bytes())==h for k,h in files.items()),"Build inputs changed")
    patch = args.files/"release.patch"
    delta = digest(patch.read_bytes() if patch.is_file() else gzip.decompress(patch.with_suffix(".patch.gz").read_bytes()))
    result = receipt(args.source,code,delta)
    check_build(result,files|{SERVER:digest((args.source/SERVER).read_bytes())},code,delta)
    sys.stdout.buffer.write(result)
