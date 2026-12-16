"""Bind both Linux programs to the bounded prefetch kernels in the published screening object."""
from argparse import ArgumentParser
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import re
import subprocess as sp
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
PATH = Path("results/desktop/avx512/q4-decode/four")
FOUR = next(root/PATH for root in HERE.parents if (root/PATH/"collect.py").is_file())
PRIOR = {
    "collect.py":"da9a33b79c80801eae8a8349107ac40185376c4e6059ef126fb4dc52c6c0822d",
    "build.py":"8bc0d37808fa454a611673f05e0e4349be398cc91ce22568fc60addf92c6b64e",
    "gemv.py":"4e005ea117209f46f29170633fe3542a8218379d6c272fd3a5822f04f801411b",
    "native.py":"5189b3258102201c76a8c1254f9f2338d843d0fa91388e36af9a6ea436d19684",
    "build.json":"4a7d213e972974545e92383e6cada5dd3e02483d20c5c35f096c7c4de2ab7cc3",
    "source.sha256":"7ccb88f05722cf82fd17602e11dc2445716b992b7de8ac3af87718628c064f93",
}


def previous():
    # Load a private copy of the published helpers so this study can reuse
    # the build checks and append-only writer without changing their files.
    for k,h in PRIOR.items():
        if sha256((FOUR/k).read_bytes()).hexdigest()!=h:
            raise ValueError("Changed four-row input "+k)
    spec = spec_from_file_location("fixed_rows", FOUR/"collect.py")
    mod = module_from_spec(spec)
    with patch.dict(sys.modules), patch.object(sys,"path",[str(FOUR),*sys.path]):
        for name in ("build","native","gemv"):
            sys.modules.pop(name,None)
        spec.loader.exec_module(mod)
        for helper in (mod.build,mod.native,mod.gemv):
            if Path(helper.__file__).resolve().parent!=FOUR:
                raise ValueError("Unexpected four-row helper")
    return mod


four = previous()
digest, need, encode = four.digest, four.need, four.build.encode
old = json.loads((FOUR/"build.json").read_bytes())
four.build.UNITS["tests/kquants.cpp"].append("src/desktop/q4rows_512.hpp")
base_receipt = four.build.receipt
ASSEMBLY = "src/desktop/kquants_vl.S"
SYMBOLS = {"x4":"llmcpu_q4raw4_512","t0_2":"llmcpu_q4raw4_prefetch_t0_2","t1_6":"llmcpu_q4raw4_prefetch_t1_6"}
REFERENCE = (FOUR/"prefetch/receipt.json").read_bytes()
need(digest(REFERENCE)=="4516ec245ee8c08a5d16d628aee7e710ddf1d3e90a2fe9104be8a724899b5cb5","Changed screen receipt")


def objdump(path,*flags):
    return sp.check_output(["objdump",*flags,path],text=True).splitlines()


def loops(path):
    """Keep every byte, including local branches, except 12 PC-relative displacements.

    Hash each referenced 64-byte vector in load order, then zero only its
    displacement. Objects name .rodata plus a PC32 addend. The linker resolves
    this to a signed displacement from the end of the instruction.
    """
    parts, = [line.split() for line in objdump(path,"-h") if " .rodata " in line]
    size,vma,_,offset = [int(x,16) for x in parts[2:6]]
    with path.open("rb") as f:
        relocatable = int.from_bytes(f.read(18)[16:18],"little")==1
        f.seek(offset)
        data = f.read(size)
    relocs = {}
    if relocatable:
        for line in objdump(path,"-r","-j",".text"):
            if re.match("[0-9a-f]+ ",line):
                addr,kind,source = line.split()
                relocs[int(addr,16)] = kind,source
    result = {}
    for label,name in SYMBOLS.items():
        listing = objdump(path,"-d","--disassemble="+name,"-Mintel","--insn-width=16")
        first, = [int(s.split()[0],16) for s in listing if s.endswith(" <"+name+">:")]
        code,constants = bytearray(),bytearray()
        hints,used = [],set()
        for line in listing:
            if not re.match(r"\s*[0-9a-f]+:\t",line):
                continue
            addr,raw,op = line.split("\t")
            need(int(addr[:-1],16)==first+len(code),"Discontinuous code "+name)
            insn = bytes.fromhex(raw)
            if "[rip" in op:
                need("ZMMWORD PTR" in op and len(insn)==10,"Expected vector constant")
                pos = first+len(code)+len(insn)-4
                if relocatable:
                    kind,source = relocs[pos]
                    need(kind=="R_X86_64_PC32" and re.fullmatch(r"\.rodata[+-]0x[0-9a-f]+",source)
                         and insn[-4:]==bytes(4),"Unexpected relocation")
                    target = int(source.removeprefix(".rodata"),16)+4
                    used.add(pos)
                else:
                    target = pos+4+int.from_bytes(insn[-4:],"little",signed=True)-vma
                need(0<=target<=size-64 and (target+vma)%64==0,"Wrong constant range")
                constants.extend(data[target:target+64])
                insn = insn[:-4]+bytes(4)
            if op.startswith("prefetch"):
                hints.append(" ".join(op.split()))
            code.extend(insn)
        need(first%32==0 and code.endswith(b"\xc3") and len(constants)==12*64,"Invalid code or data "+name)
        need({p for p in relocs if first<=p<first+len(code)}==used,"Other relocation "+name)
        want = []
        if label!="x4":
            level,distance = label.split("_")
            want = [f"prefetch{level} BYTE PTR [{ptr}+{int(distance)*144+start:#x}]"
                    for ptr in ("r8","r8+r11*1","r10","r10+r11*1") for start in (16,80)]
        need(hints==want,"Changed prefetch addresses "+name)
        result[label] = dict(code=digest(code),constants=digest(constants),bytes=len(code),hints=len(hints))
    return result


def expected_loops():
    # Recompute with --reference using variants.o from the screening study.
    const = "0c7317d00061e805dfb3d6aa55b923c01a7bbf3986829c8f812371a67781025c"
    return {
        "x4":dict(bytes=1196,hints=0,constants=const,
                  code="45f290be28cb3de92200da9dd7be5aad4ac272a4072256e7e94296709f7c30ee"),
        "t0_2":dict(bytes=1271,hints=8,constants=const,
                    code="f70069521b65b5158827b1140e226fca1ddce0b35df723e784973be9a1308baf"),
        "t1_6":dict(bytes=1271,hints=8,constants=const,
                    code="99e322cbcdbd8d5cb969dca8d3790e85ac76961a9a08bd6cd96b02fe8a0898fc")}


def check_loops(info):
    need(encode(info)==encode(expected_loops()),"Kernel differs from the screening object")


def changed(raw):
    data = json.loads(raw)
    check_loops(data.get("loops"))
    for k in ("server","checker"):
        need(data[k]!=old[k],"Previous build still in use for "+k)
    for k in ("src/desktop/dispatch.cpp",ASSEMBLY,"tests/kquants.cpp"):
        need(data["units"][k]["object"]!=old["units"][k]["object"],"Stale object "+k)


def receipt(source,code,delta):
    root = source.resolve()
    folder = root/"build/linux"
    data = json.loads(base_receipt(root,code,delta))
    files = json.loads((folder/"compile_commands.json").read_bytes())
    def product(key):
        row, = [r for r in files if (Path(r["directory"])/r["file"]).resolve()==root/key]
        obj = folder/row["output"]
        need(digest(obj.read_bytes())==data["units"][key]["object"],"Object changed "+key)
        return obj

    markers = [b"LLMCPU_Q4_GEMV4",b"LLMCPU_Q4_PREFETCH"]
    markers.extend(f"llmcpu Q4_K prefetch {label} AVX-512 VNNI".encode() for label in ("t0_2","t1_6"))
    dispatch = product("src/desktop/dispatch.cpp").read_bytes()
    need(all(m in dispatch for m in markers) and all(name.encode() in dispatch for name in SYMBOLS.values()),
         "Missing prefetch controls or kernel references in dispatcher")
    data["loops"] = loops(product(ASSEMBLY))
    check_loops(data["loops"])
    for name,key in (("llama-server","server"),("check-kquants","checker")):
        path = folder/"bin"/name
        program = path.read_bytes()
        need(digest(program)==data[key] and all(m in program for m in markers),
             "Missing prefetch controls in "+name)
        check_loops(loops(path))
    raw = encode(data)
    changed(raw)
    return raw


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--source",type=Path)
    cli.add_argument("--files",type=Path)
    cli.add_argument("--reference",type=Path,help="Check the original screening object instead")
    args = cli.parse_args()
    if args.reference and not (args.source or args.files):
        need(digest(args.reference.read_bytes())==json.loads(REFERENCE)["products"]["variants.o"],
             "Unexpected screening object")
        info = loops(args.reference)
        check_loops(info)
        sys.stdout.buffer.write(encode(info))
    elif args.source and args.files and not args.reference:
        sys.stdout.buffer.write(receipt(args.source,digest((args.files/"source.sha256").read_bytes()),
                                        digest((args.files/"release.patch").read_bytes())))
    else:
        cli.error("Provide --source and --files, or --reference alone")
