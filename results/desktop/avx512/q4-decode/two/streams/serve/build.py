"""Record the Q4_K dispatch objects and check both linked Linux programs."""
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
identity = ModuleType("two_input_identity")
identity.__file__ = str(path)
exec(compile(path.read_bytes(),str(path),"exec"),identity.__dict__)
ROOT,SCREEN,need,digest = identity.ROOT,identity.SCREEN,identity.need,identity.digest
BASE = "8a31e4cb612b7b87166ee7ab3408e2c45b014d38f815d220742e0fad3d1b338a"
PARENT = "88e44f2a6b820c3f0c30c40545b9dd9c862816d98a110af8da93a81efca1368b"
SERVER = "build/linux/bin/llama-server"
ASSEMBLY = "src/desktop/kquants_vl.S"
DISPATCH = "src/desktop/dispatch.cpp"
MATRIX = "src/desktop/matrix.cpp"
MARKERS = (b"LLMCPU_Q4_TWO",b"llmcpu Q4_K two split AVX-512 VNNI",b"llmcpu Q4_K two t0_2 AVX-512 VNNI")

# The four-row experiment changed the same six source files. Reuse its
# release configuration, Ninja dependency checks and command normalization.
path = ROOT/"results/desktop/avx512/q4-decode/four/build.py"
body = path.read_bytes()
need(digest(body)=="8bc0d37808fa454a611673f05e0e4349be398cc91ce22568fc60addf92c6b64e","Build helper")
base = ModuleType("four_row_build")
exec(compile(body,str(path),"exec"),base.__dict__)
encode,OPTIONS,UNITS,GENERATED = base.encode,base.OPTIONS,base.UNITS,base.GENERATED


def manifest(raw):
    entries = {key:h for h,key in (line.split() for line in raw.decode().splitlines())}
    need(raw==ledger(entries),"Source manifest ordering")
    return entries


def ledger(entries):
    return "".join(h+"  "+key+"\n" for key,h in sorted(entries.items())).encode()


prior = manifest(identity.pinned("sources.sha256",identity.screen.SOURCES))
BEFORE = {key:prior[key] for key in (DISPATCH,MATRIX,"src/desktop/rows.h",
                                    "src/desktop/q4rows_512.hpp","src/desktop/q4rows_512.inc")}
BEFORE["tests/q4raw.inc"] = "dbd48c546fe1eef8b2c02f3d49191d9af9172c1cd7cf78f8943e71008807edca"


def check_sources(files,source):
    code = {k:h for k,h in files.items() if not k.startswith(("build/","driver/"))}
    need(len(code)==360 and digest(ledger(code|BEFORE))==PARENT and digest(ledger(code))==source and
         all(code[k]!=h and re.fullmatch("[0-9a-f]{64}",code[k]) for k,h in BEFORE.items()),
         "Expected only the six Q4_K changes")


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
    expected = identity.expected(units[ASSEMBLY]["object"],[data["checker"],data["server"]])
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
    need("llmcpu_q4_two" in refs(product(MATRIX)),"Missing dense call")
    need(set(identity.NAMES)<=refs(dispatch),"Missing two-input kernel references")
    data["identity"] = identity.verify(product(ASSEMBLY),folder/"bin/check-kquants",root/SERVER)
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
