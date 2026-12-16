"""Bind both CPU programs and the MXFP4 assembly object to the screened x16 kernels."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess as sp
import sys
from types import ModuleType


BASE = Path("results/desktop/mxfp4-panel/triple")
ROOT = next(d for d in Path(__file__).resolve().parents if (d/BASE/"triple.hpp").is_file())
TRIPLE = ROOT/BASE
SERVER = "build/linux/bin/llama-server"
ASSEMBLY = "src/desktop/kquants_vl.S"
DISPATCH = "src/desktop/dispatch.cpp"
MATMUL = "build/linux/desktop-matmul.c"
KERNELS = {
    "src/desktop/mxtriple_512.hpp":"b81c160666e60f7261ed044b747e091713abd4cd5b71baa28195c28fb65e285d",
    "src/desktop/mxtriple_512.inc":"e1370117270df86c8fb13f4d2e268cf6ed9fb9d600c33bdc3e180ee9c44ceb51",
}
REFERENCE = "d52bede1a7d178447e41fbccbc46ef474342c89e4ce7e461b66b30a6befd4a3d"
MARKERS = (b"LLMCPU_MX_TRIPLE", b"llmcpu MXFP4 triple AVX-512 VNNI")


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
GENERATED = base.GENERATED = base.GENERATED|{"desktop-matmul.c"}
UNITS = base.UNITS = {
    ASSEMBLY:["src/desktop/mxrows_512.inc","src/desktop/mxtriple_512.inc"],
    DISPATCH:["src/desktop/rows.h","src/desktop/mxrows_512.hpp","src/desktop/mxtriple_512.hpp"],
    MATMUL:["src/desktop/rows.h","src/desktop/experts.inc"],
    "tests/kquants.cpp":["tests/mxrows.inc"],
}
for key,h in KERNELS.items():
    need(digest((TRIPLE/("triple"+Path(key).suffix)).read_bytes())==h,"Changed screening kernel")
native = (TRIPLE/"native/binary.sha256").read_bytes()
need(digest(native)=="a6b39bb981853f6f0f45bb8b11ffb62cf78563f28279327fc78f746db1e9d7d9" and
     f"{REFERENCE}  test.o" in native.decode().splitlines(),"Changed reference object receipt")


def binary(path):
    data = path.read_bytes()
    need(data.startswith(b"\x7fELF") and all(mark in data for mark in MARKERS),"Missing MXFP4 controls in "+str(path))
    return digest(data)


base.binary = binary

# Ordered constant sizes in bytes. W3 indexes the entire 256-float
# E8M0 table via its LEA. The remaining operands are actual vector or
# broadcast loads, including the nibble mask and the 16-entry LUT.
LOADS = {"llmcpu_mxt_x8":(64,), "llmcpu_mxt_w3":(1024,64,64,4,16), "llmcpu_mxt_dot":(64,)}


def loops(path):
    def dump(*flags):
        return sp.check_output(["objdump",*flags,path],text=True).splitlines()

    parts, = [s.split() for s in dump("-h") if " .rodata " in s]
    size,vma,_,offset = (int(x,16) for x in parts[2:6])
    with path.open("rb") as f:
        header = f.read(20)
        need(header[:6]==b"\x7fELF\x02\x01" and header[18:]==b"\x3e\0","Expected x86-64 ELF")
        obj = header[16:18]==b"\x01\0"
        f.seek(offset)
        data = f.read(size)
    relocs = {}
    if obj:
        for line in dump("-r","-j",".text"):
            if re.match("[0-9a-f]+ ",line):
                pos,kind,ref = line.split()
                relocs[int(pos,16)] = kind,ref
    result = {}
    for name,widths in LOADS.items():
        listing = dump("-d","--disassemble="+name,"-Mintel","--insn-width=16")
        first, = [int(s.split()[0],16) for s in listing if s.endswith(" <"+name+">:")]
        code,constants = bytearray(),bytearray()
        used = set()
        for line in listing:
            if not re.match(r"\s*[0-9a-f]+:\t",line):
                continue
            addr,raw,op = line.split("\t")
            need(int(addr[:-1],16)==first+len(code),"Discontinuous "+name)
            insn = bytes.fromhex(raw)
            if "[rip" in op:
                need(len(used)<len(widths),"Extra constant")
                n = widths[len(used)]
                need(len(insn)==(7 if n==1024 else 10),"Unexpected constant load")
                pos = first+len(code)+len(insn)-4
                if obj:
                    kind,ref = relocs[pos]
                    need(kind=="R_X86_64_PC32" and re.fullmatch(r"\.rodata[+-]0x[0-9a-f]+",ref)
                         and insn[-4:]==bytes(4),"Unexpected relocation")
                    target = int(ref.removeprefix(".rodata"),16)+4
                else:
                    target = pos+4+int.from_bytes(insn[-4:],"little",signed=True)-vma
                need(0<=target<=size-n and (target+vma)%min(n,64)==0,"Invalid constant range")
                constants.extend(data[target:target+n])
                insn = insn[:-4]+bytes(4)
                used.add(pos)
            code.extend(insn)
        need(first%32==0 and code.endswith(b"\xc3") and len(constants)==sum(widths),"Incomplete "+name)
        if obj:
            need({p for p in relocs if first<=p<first+len(code)}==used,"Extra relocation")
        result[name] = dict(code=digest(code),bytes=len(code),constants=digest(constants))
    return result


def expected_loops():
    # Recompute with --reference and the original Linux test.o.
    return {
        "llmcpu_mxt_x8":dict(bytes=899,
            code="2b6d50968cdc7741a79da5cdee32cd78d02ea59c3e5a25bf247ed47c25bd3f62",
            constants="4c6a435d9adefdb6b847be4670e63a63f93bf7f2f2c6cf48b6688aecd365c240"),
        "llmcpu_mxt_w3":dict(bytes=358,
            code="9e62700dcdb1c0f9ade75a0cf62dd6d1f1ecad7e950c25265caa1183015580c9",
            constants="aa0c2de59fb6d90622031117db210ab928718bd99e2a2fdf3aa7b7e74729d8b1"),
        "llmcpu_mxt_dot":dict(bytes=1557,
            code="d07751b3942a8a757e457eee5cb7d0570baf53a7d283afd2239f9ba65c9b5895",
            constants="01f005b3b2fab9f332e8cae872071ae9468114077a3d8327368a75ab0e916ded"),
    }


def check_loops(data):
    need(encode(data)==encode(expected_loops()),"Assembly or constants differ from the screened kernels")


def check_build(raw,files,source,delta):
    data = json.loads(raw)
    need(encode(data)==raw and set(data)=={"server","checker","source","patch","loops","options",
         "database","generated","units","tools"},"Unexpected build record")
    need(data["options"]==OPTIONS and (data["server"],data["source"],data["patch"])==
         (files[SERVER],source,delta),"Wrong program or inputs")
    need(all(files.get(key)==h for key,h in KERNELS.items()),"Different kernel sources")
    check_loops(data["loops"])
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
    built = [data[k] for k in ("server","checker","database")]+[u["object"] for u in units.values()]
    need(len(set(built))==len(built) and all(re.fullmatch("[0-9a-f]{64}",h)
         for h in [*built,*generated.values(),source,delta]),"Build hashes")
    need(set(data["tools"])=={"cc","c++","cmake","ninja"} and all(data["tools"].values()),"Tool versions")


def receipt(source,code,delta):
    root = source.resolve()
    folder = root/"build/linux"
    for key,h in KERNELS.items():
        need(digest((root/key).read_bytes())==h,"Kernel source changed "+key)
    data = json.loads(base.receipt(root,code,delta))
    db = json.loads((folder/"compile_commands.json").read_bytes())

    def product(key):
        row, = [r for r in db if (Path(r["directory"])/r["file"]).resolve()==root/key]
        obj = folder/row["output"]
        need(digest(obj.read_bytes())==data["units"][key]["object"],"Object changed "+key)
        return obj

    # Check both sides of the C to C++ call, not just the assembly definitions.
    dispatch = product(DISPATCH)
    need(all(token in dispatch.read_bytes() for token in MARKERS),"Missing dispatch controls")
    for key,path,names in [
        ("C caller",product(MATMUL),["llmcpu_mx_triple16"]),
        ("C++ dispatcher",dispatch,LOADS),
    ]:
        refs = set(re.findall(r"^\s*U (\w+)$",sp.check_output(["nm","-u",path],text=True),re.M))
        need(set(names)<=refs,"Missing references from "+key)
    data["loops"] = loops(product(ASSEMBLY))
    check_loops(data["loops"])
    for program in ("llama-server","check-kquants"):
        check_loops(loops(folder/"bin"/program))
    raw = encode(data)
    check_build(raw,KERNELS|{SERVER:data["server"]},code,delta)
    return raw


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--source",type=Path)
    cli.add_argument("--files",type=Path)
    cli.add_argument("--reference",type=Path,help="Check the original screening object")
    args = cli.parse_args()
    if args.source and args.files and not args.reference:
        sys.stdout.buffer.write(receipt(args.source,digest((args.files/"source.sha256").read_bytes()),
                                        digest((args.files/"release.patch").read_bytes())))
    elif args.reference and not (args.source or args.files):
        need(digest(args.reference.read_bytes())==REFERENCE,"Wrong benchmark object")
        info = loops(args.reference)
        check_loops(info)
        sys.stdout.buffer.write(encode(info))
    else:
        cli.error("Supply --source and --files or --reference alone")
