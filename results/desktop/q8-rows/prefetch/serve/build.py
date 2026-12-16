"""Bind Linux Q8_0 dispatch and both linked programs to the screened kernels."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess as sp
import sys
from tempfile import TemporaryDirectory
from types import ModuleType


HERE = Path(__file__).resolve().parent
SCREEN = Path("results/desktop/q8-rows/prefetch")
ROOT = next(d for d in HERE.parents if (d/SCREEN/"receipt.json").is_file())
BASE = "ef611b8820d537e7570c16333df21ede9cba0940dda2e9f5f2e083d10dbb1a50"
PARENT = "d5cd26ceda6263c55627638f04131ec1db29e4392d204c8f5b3420e3c2188631"
SERVER = "build/linux/bin/llama-server"
ASSEMBLY = "src/desktop/kquants_vl.S"
DISPATCH = "src/desktop/dispatch.cpp"
MARKERS = (b"LLMCPU_Q8_PREFETCH", b"llmcpu Q8_0 prefetch %s AVX-512 VNNI", b"t0_8", b"t1_16", b"unroll")


def need(test,why):
    if not test:
        raise ValueError(why)


# Reuse the release settings, generated source list, Ninja dependency
# checks and normalized compiler commands from the four-row build.
path = ROOT/"results/desktop/avx512/q4-decode/four/build.py"
body = path.read_bytes()
need(sha256(body).hexdigest()=="8bc0d37808fa454a611673f05e0e4349be398cc91ce22568fc60addf92c6b64e","Build helper")
base = ModuleType("release")
exec(compile(body,str(path),"exec"),base.__dict__)
encode,digest,OPTIONS = base.encode,base.digest,base.OPTIONS
GENERATED = base.GENERATED
UNITS = base.UNITS = {
    ASSEMBLY:["src/desktop/rows_512.inc"],
    DISPATCH:["src/desktop/rows_512.hpp","src/desktop/rows.h","src/desktop/cpu.hpp"],
    "src/desktop/matrix.cpp":["src/desktop/rows.h"],
    "tests/kquants.cpp":["tests/rows_512.inc"],
}

path = HERE/"identity.py" if (HERE/"identity.py").is_file() else HERE.parent/"kernel/identity.py"
identity = ModuleType("identity")
identity.__file__ = str(path)
exec(compile(path.read_bytes(),str(path),"exec"),identity.__dict__)

pins = (ROOT/SCREEN/"sources.sha256").read_bytes()
need(digest(pins)=="434c4c212d463b6cf4f4fa07a786ea18ab7eb7c07137d88c51635a35269dd2e3","Screen sources")
ORIGINAL = {k:h for h,k in (line.split() for line in pins.decode().splitlines())}
BEFORE = {k:ORIGINAL[k] for k in (DISPATCH,"src/desktop/rows_512.inc","src/desktop/rows_512.hpp")}
BEFORE["tests/rows_512.inc"] = "f7819bceae2d1d96f7179e78b8ee406248e19ea0f6c2cbc4dba1a14a674e1353"


def check_sources(files,source):
    def stamp(items):
        return digest("".join(h+"  "+k+"\n" for k,h in sorted(items.items())).encode())

    code = {k:h for k,h in files.items() if not k.startswith(("build/","driver/"))}
    need(len(code)==358 and stamp(code|BEFORE)==PARENT and stamp(code)==source and
         all(code[k]!=h and re.fullmatch("[0-9a-f]{64}",code[k]) for k,h in BEFORE.items()),
         "Different parent or candidate sources")


def binary(path):
    data = path.read_bytes()
    need(data.startswith(b"\x7fELF") and all(mark in data for mark in MARKERS),"Missing Q8_0 controls in "+str(path))
    return digest(data)


base.binary = binary


def check_build(raw,files,source,delta):
    data = json.loads(raw)
    need(encode(data)==raw and set(data)=={"server","checker","source","patch","identity","options",
         "database","generated","units","tools"},"Unexpected build record")
    need(data["options"]==OPTIONS and (data["server"],data["source"],data["patch"])==
         (files[SERVER],source,delta),"Wrong program or inputs")
    check_sources(files,source)
    generated,units = data["generated"],data["units"]
    need(GENERATED<=generated.keys() and all(re.fullmatch(r"desktop-[\w-]+\.c(pp)?",k) for k in generated),
         "Generated files")
    need(set(units)==set(UNITS),"Missing translation unit")
    for k,u in units.items():
        cmd = u["command"].split()
        need(set(u)=={"command","includes","object"} and u["includes"]==UNITS[k] and
             all(arg in cmd for arg in ("$ROOT/"+k,"-O3","-DNDEBUG","-o","-c")) and
             not any(arg.startswith(("-mavx512","-march=native","-DLLMCPU_TEST_AVX2_ONLY"))
                     for arg in cmd),"Wrong command or dependencies for "+k)
    expected = identity.expected(units[ASSEMBLY]["object"],[data["checker"],data["server"]])
    need(encode(data["identity"])==encode(expected),"Q8_0 kernel identity")
    built = [data[k] for k in ("server","checker","database")]+[u["object"] for u in units.values()]
    need(len(set(built))==len(built) and all(re.fullmatch("[0-9a-f]{64}",h)
         for h in [*built,*generated.values(),source,delta]),"Build hashes")
    need(set(data["tools"])=={"cc","c++","cmake","ninja"} and all(data["tools"].values()),"Tool versions")


def receipt(source,code,delta,original=None):
    root = source.resolve()
    folder = root/"build/linux"
    data = json.loads(base.receipt(root,code,delta))
    db = json.loads((folder/"compile_commands.json").read_bytes())

    def product(key):
        row, = [r for r in db if (Path(r["directory"])/r["file"]).resolve()==root/key]
        obj = folder/row["output"]
        need(digest(obj.read_bytes())==data["units"][key]["object"],"Object changed "+key)
        return obj

    dispatch = product(DISPATCH)
    binary(dispatch)
    refs = set(re.findall(r"^\s*U (\w+)$",sp.check_output(["nm","-u",dispatch],text=True),re.M))
    need({identity.BASE,*identity.WINNERS,identity.CONTROL}<=refs,"Missing Q8_0 dispatch references")
    outputs = (product(ASSEMBLY),folder/"bin/check-kquants",root/SERVER)
    if original:
        data["identity"] = identity.verify(original,*outputs)
    else:
        # Export only the eight hashed inputs. The working tree may have
        # moved on since the screen or already contain the experimental code.
        with TemporaryDirectory() as tmp:
            tree = Path(tmp)
            (tree/"src/desktop").mkdir(parents=True)
            for key,h in ORIGINAL.items():
                body = sp.check_output(["git","show",BASE+":"+key],cwd=ROOT)
                need(digest(body)==h,"Different screen input "+key)
                (tree/key).write_bytes(body)
            data["identity"] = identity.verify(tree,*outputs)
    return encode(data)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--source",type=Path,required=True,help="Candidate source and Linux build tree")
    cli.add_argument("--files",type=Path,required=True,help="Directory with source.sha256 and release.patch")
    cli.add_argument("--root",type=Path,help="Unpatched screen sources, default from the pinned commit")
    args = cli.parse_args()
    manifest = (args.files/"source.sha256").read_bytes()
    files = {k:h for h,k in (line.split() for line in manifest.decode().splitlines())}
    code = digest(manifest)
    check_sources(files,code)
    need(all(digest((args.source/k).read_bytes())==h for k,h in files.items()),"Changed build inputs")
    delta = digest((args.files/"release.patch").read_bytes())
    raw = receipt(args.source,code,delta,args.root)
    check_build(raw,files|{SERVER:digest((args.source/SERVER).read_bytes())},code,delta)
    sys.stdout.buffer.write(raw)
