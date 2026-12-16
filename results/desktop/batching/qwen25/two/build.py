"""Verify both published Q4_K kernel families in the merged Linux server and checker."""
from argparse import ArgumentParser
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess as sp
import sys
from types import ModuleType

HERE = Path(__file__).resolve().parent
FOUR = Path("results/desktop/avx512/q4-decode/four/build.py")
ROOT = next(p for p in HERE.parents if (p/FOUR).is_file())
BASE = "5495e178bde42581a17be317cfd67ec0d4bde4045a52ea196d05ea5297a5dd41"
PARENT = "d713a3f2e62d9fc98c339356ca6ccd4e9f50b2758704ee5318b3d0a32e24a1a6"
BEFORE = {
    "scripts/batch_prompts.py":"a14108abe6aa5cc60576d9001d430e29aeed0b7ca944320fddb559c554bf8262",
    "scripts/local.py":"c85bef8e15f6f4ad2d821862e9ec52cfd8281372da70554d084b0954211479d9",
    "tests/test_batch_prompts.py":"414ba1f059c3e1108c337d4c8cf103a105ae1494f98ec26c6b7b0d5618203adc",
}
SERVER = "build/linux/bin/llama-server"
ASSEMBLY = "src/desktop/kquants.S"
VECTOR = "src/desktop/kquants_vl.S"
DISPATCH = "src/desktop/dispatch.cpp"
MATRIX = "src/desktop/matrix.cpp"
TESTS = "tests/kquants.cpp"
RAW = "src/desktop/q4raw_256.inc"
MARKERS = (b"LLMCPU_Q4_RAW_BATCH",b"llmcpu Q4_K raw rows %s\n",b"LLMCPU_Q4_TWO",
           b"llmcpu Q4_K two split AVX-512 VNNI\n",b"llmcpu Q4_K two t0_2 AVX-512 VNNI\n")


def pinned(file,expected):
    path = ROOT/file
    body = path.read_bytes()
    if sha256(body).hexdigest()!=expected:
        raise ValueError("Changed helper "+str(file))
    module = ModuleType(path.stem)
    module.__file__ = str(path)
    exec(compile(body,str(path),"exec"),module.__dict__)
    return module


base = pinned(FOUR,"8bc0d37808fa454a611673f05e0e4349be398cc91ce22568fc60addf92c6b64e")
narrow = pinned("results/desktop/avx2/q4-shared/two/identity.py",
                "5c9c8f4f626d2c6effd6b90c3dfd3f4d387cd0a68799445331adf19ab4ee24fd")
wide = pinned("results/desktop/avx512/q4-decode/two/streams/serve/identity.py",
              "d9ea606c7c3f6f14af87d85804a6c290549384d828cac4f9cc660c35e20ea0af")
need,digest,encode = narrow.need,base.digest,base.encode
OPTIONS,GENERATED = base.OPTIONS,base.GENERATED
# The original Ninja dependency checker now inspects both assembly paths.
UNITS = base.UNITS = {
    ASSEMBLY:[RAW],
    VECTOR:[ASSEMBLY,RAW,"src/desktop/q4rows_512.inc"],
    DISPATCH:["src/desktop/rows.h","src/desktop/cpu.hpp","src/desktop/q4rows_512.hpp"],
    MATRIX:["src/desktop/rows.h"],
    TESTS:["tests/q4raw.inc"],
}


def ledger(entries):
    return "".join(h+"  "+key+"\n" for key,h in sorted(entries.items())).encode()


def manifest(raw):
    entries = {key:h for h,key in (line.split() for line in raw.decode().splitlines())}
    need(raw==ledger(entries),"Source manifest ordering")
    return entries


def check_sources(files,source):
    code = {k:h for k,h in files.items() if not k.startswith(("build/","driver/"))}
    need(len(code)==360 and digest(ledger(code|BEFORE))==PARENT and digest(ledger(code))==source and
         all(code[k]!=h and re.fullmatch("[0-9a-f]{64}",code[k]) for k,h in BEFORE.items()),
         "Expected only the three client and test changes")


def binary(path):
    data = path.read_bytes()
    need(data.startswith(b"\x7fELF") and all(s in data for s in MARKERS),"Missing Q4_K controls in "+path.name)
    return digest(data)


base.binary = binary


def expected(units,checker,server):
    main,vl = (units[k]["object"] for k in (ASSEMBLY,VECTOR))
    linked = [checker,server]
    return dict(narrow=narrow.expected([main,vl],linked),wide=wide.expected(vl,linked))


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
    for key,unit in units.items():
        cmd = unit["command"].split()
        need(set(unit)=={"command","includes","object"} and unit["includes"]==UNITS[key] and
             {"$ROOT/"+key,"-O3","-DNDEBUG","-o","-c"}<=set(cmd) and
             not any(arg.startswith(("-mavx512","-march=native","-DLLMCPU_TEST_AVX2_ONLY")) for arg in cmd),
             "Wrong compile command or dependencies for "+key)
    need(encode(data["identity"])==encode(expected(units,data["checker"],data["server"])),
         "Q4_K instructions, tables or linked artifacts")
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
    products = {}
    for key in UNITS:
        row, = [r for r in db if (Path(r["directory"])/r["file"]).resolve()==root/key]
        obj = products[key] = folder/row["output"]
        need(digest(obj.read_bytes())==data["units"][key]["object"],"Changed object "+key)

    def refs(key):
        nm = sp.check_output(["nm","-u",products[key]],text=True)
        return set(re.findall(r"^\s*U (\w+)$",nm,re.M))

    binary(products[DISPATCH])
    selectors = {"llmcpu_q4_batch","llmcpu_q4_two"}
    symbols = sp.check_output(["nm","--defined-only",products[DISPATCH]],text=True)
    need(selectors<=set(re.findall(r" T (\w+)$",symbols,re.M)),"Missing Q4_K selectors")
    need(selectors<=refs(TESTS),"Missing native regression calls")
    need("llmcpu_q4_two" in refs(MATRIX),"Missing dense call")
    need(set(narrow.MAIN+wide.NAMES)<=refs(DISPATCH),"Missing kernel references")
    need(set(narrow.VL)|{"llmcpu_use_vl"}<=refs(ASSEMBLY),"Missing VL references")
    linked = (folder/"bin/check-kquants",root/SERVER)
    data["identity"] = dict(narrow=narrow.verify(products[ASSEMBLY],products[VECTOR],*linked),
                            wide=wide.verify(products[VECTOR],*linked))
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
