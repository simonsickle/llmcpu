"""Verify the four-input Q4_K assembly and both linked Linux Release programs."""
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
TWO = Path("results/desktop/batching/qwen25/two")
ROOT = next(p for p in HERE.parents if (p/TWO/"build.py").is_file())
SCREEN = ROOT/"results/desktop/avx512/q4-decode/four-inputs"
BASE = "003be38295959b81ff3d75b563e26d190c6a0f41083093b98f20ef5ed75fe23c"
PARENT = "f5c7f3a56db8be5b430eef55f6fabcee6600cffdf34238fef3ab2b3fa52135f9"
ROWS = "src/desktop/q4rows_512.inc"
MERGED = "6f8a40daf916f8ba8cca26346f70a0d6db18c65d98f5b9cf185cc19b1a15ac27"


def locked(path,expected):
    data = path.read_bytes()
    if sha256(data).hexdigest()!=expected:
        raise ValueError("Changed reference "+str(path))
    return data


# Extend a private copy of the two-slot verifier. This keeps all its build,
# dependency, AVX2 and two-input AVX-512 checks in effect.
prior = ModuleType("two_slot_build")
prior.__file__ = str(ROOT/TWO/"build.py")
body = locked(Path(prior.__file__),"f4fc7c7300599e791e0be9a6dba354b0ec8a71eae7209f1cc62ce7b679d7f06d")
exec(compile(body,prior.__file__,"exec"),prior.__dict__)
pinned,need,digest,encode = prior.pinned,prior.need,prior.digest,prior.encode
UNITS,OPTIONS,GENERATED = prior.UNITS,prior.OPTIONS,prior.GENERATED
SERVER,ASSEMBLY,VECTOR = prior.SERVER,prior.ASSEMBLY,prior.VECTOR
DISPATCH,MATRIX,TESTS = prior.DISPATCH,prior.MATRIX,prior.TESTS
manifest,ledger = prior.manifest,prior.ledger
parent = manifest(locked(ROOT/TWO/"source.sha256",PARENT))
BEFORE = {k:parent[k] for k in (DISPATCH,MATRIX,"src/desktop/q4rows_512.hpp",ROWS,
                                "src/desktop/rows.h","tests/q4raw.inc")}

screen = pinned(SCREEN/"capture.py","d1821a72ee36981614120902a250e44391a4b2d3cc322c889a9d5b8e12dba0b7")
study = json.loads(locked(SCREEN/"receipt.json","bd57ce323de1bb1a912481116b547943605cc7d2b25242fe1ba4139970b1c747"))
split = locked(SCREEN/"quad.inc","a18f5edac91b6580094fd9d570ff4944d27cfec74cb74b7e01a1ab40017e5ed3")
PINS = screen.CONTROL | {screen.KERNEL:screen.CANDIDATE}
need(PINS=={k:study["functions"][k] for k in PINS},"Different screened Q4_K functions")
NAMES = ("llmcpu_q4rows_pack4","llmcpu_q4rows_4","llmcpu_q4quad_split")
SIZES = (301,777,2847)
READS = (2,8,17)


def check_sources(files,source):
    code = {k:h for k,h in files.items() if not k.startswith(("build/","driver/"))}
    need(code.keys()==parent.keys() and (code|BEFORE)==parent and digest(ledger(code))==source and
         all(code[k]!=h and re.fullmatch("[0-9a-f]{64}",code[k]) for k,h in BEFORE.items()),
         "Expected only the six four-input source and test changes")
    need(code[ROWS]==MERGED,"Different four-input assembly source")


def quad_expected(obj,linked):
    functions = {k:dict(size=size,sha256=PINS[k][0],table_reads=count,tables_sha256=PINS[k][1])
                 for k,size,count in zip(NAMES,SIZES,READS,strict=True)}
    return dict(reference=study["products"]["variants.o"],object=obj,linked=linked,functions=functions)


def functions(path):
    # The screen's ELF reader normalizes only table displacements. It checks
    # each relocation and hashes the 64 bytes read at every resolved address.
    code = screen.two.assembly(path,NAMES)
    result = {}
    for name,(body,constants,ops) in code.items():
        need(ops[-1][1]=="ret","Unexpected function end in "+name)
        result[name] = dict(size=ops[-1][0]+1-ops[0][0],sha256=body,
                            table_reads=sum("[rip" in op for _,op in ops),tables_sha256=constants)
    return result


def verify(obj,checker,server):
    hashes = []
    for index,path in enumerate((obj,checker,server)):
        data = path.read_bytes()
        kind = int.from_bytes(data[16:18],"little")
        need(kind==1 if not index else kind in (2,3),"Wrong ELF type for "+path.name)
        hashes.append(digest(data))
        need(functions(path)==quad_expected("",[])["functions"],
             "Four-input instructions or lookup tables changed in "+path.name)
    return quad_expected(hashes[0],hashes[1:])


previous = prior.expected


def expected(units,checker,server):
    quad = quad_expected(units[VECTOR]["object"],[checker,server])
    return previous(units,checker,server) | {"quad":quad}


prior.check_sources = check_sources
prior.expected = expected
prior.MARKERS += (b"LLMCPU_Q4_FOUR",b"llmcpu Q4_K four split AVX-512 VNNI")
check_build = prior.check_build


def receipt(source,code,delta):
    root = source.resolve()
    rows = (root/ROWS).read_bytes()
    need(digest(rows)==MERGED and rows.endswith(b"\n"+split) and
         digest(rows[:-1-len(split)])==BEFORE[ROWS],"Expected the screened split assembly appended unchanged")
    data = json.loads(prior.receipt(root,code,delta))
    folder = root/"build/linux"
    db = json.loads((folder/"compile_commands.json").read_bytes())
    products = {}
    for key in (VECTOR,DISPATCH,MATRIX,TESTS):
        row, = [r for r in db if (Path(r["directory"])/r["file"]).resolve()==root/key]
        obj = products[key] = folder/row["output"]
        need(digest(obj.read_bytes())==data["units"][key]["object"],"Changed object "+key)

    def symbols(key,flag,kind):
        nm = sp.check_output(["nm",flag,products[key]],text=True)
        return set(re.findall(r" "+kind+r" (\w+)$",nm,re.M))

    selectors = {"llmcpu_q4_four","llmcpu_q4_four_enabled"}
    need(selectors<=symbols(DISPATCH,"--defined-only","T") and selectors<=symbols(MATRIX,"-u","U") and
         "llmcpu_q4_four" in symbols(TESTS,"-u","U"),"Missing four-input selectors or calls")
    refs = symbols(DISPATCH,"-u","U")
    need(set(NAMES)<=refs and screen.WORD not in refs,"Unexpected four-input dispatch targets")
    need(screen.WORD not in symbols(VECTOR,"--defined-only","T"),"Unexpected alternate kernel")
    data["identity"]["quad"] = verify(products[VECTOR],folder/"bin/check-kquants",root/SERVER)
    need(data["identity"]==expected(data["units"],data["checker"],data["server"]),"Changed Q4_K artifacts")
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
