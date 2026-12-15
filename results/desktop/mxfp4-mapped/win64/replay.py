"""Rebuild both MXFP4 ABI probes. Run on AVX-512 VNNI Linux x86-64."""
import argparse
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile

from abi import (FAIL, NAMES, coff, digest, elf_sections, elf_table, fingerprint,
                 require, validate_probe)

HERE = Path(__file__).resolve().parent
SRC = HERE/"src"
WIN = SRC/"windows"


def invoke(*cmd):
    return subprocess.run([str(c) for c in cmd], check=True, text=True, stdout=subprocess.PIPE).stdout


def exported(obj):
    items = re.findall(r"^([0-9a-fA-F]+) T (win_llmcpu_mx_mapped_\w+)$",
                       invoke("nm", "--defined-only", "--extern-only", obj), re.M)
    found = {name: int(address,16) for address,name in items}
    require(len(items) == 3 and set(found) == {"win_"+n for n in NAMES}, "Missing Win64 entry point")
    return found


def check_image(binary, record, image):
    symbols = exported(binary)
    start = symbols["win_"+NAMES[0]]
    require(start%64 == 0, "Unaligned constant table")
    for name,offset in record["symbols"].items():
        require(symbols["win_"+name] == start+offset, "Incorrect COFF entry offset")
    origin, code = elf_table(binary.read_bytes())[".text"]
    pos = start-origin
    require(pos >= 0 and code[pos:pos+len(image)] == image, "COFF machine code changed at link")
    return digest(image)


def machine_object(work, record, image):
    # Use the Windows machine bytes directly. Their 18 REL32 fields were
    # resolved by abi.coff(). The assembler only emits bytes and labels.
    lines = [".text", ".p2align 6"]
    pdata = bytes.fromhex(record["pdata"])
    offset = 0
    def emit(first,end):
        for i in range(first,end,16):
            lines.append(".byte " + ",".join(map(str,image[i:min(end,i+16)])))
    for i,name in enumerate(NAMES):
        start,end,_ = struct.unpack_from("<III",pdata,12*i)
        emit(offset,start)
        lines.extend([f".globl win_{name}",f".type win_{name},@function",
                      f"win_{name}:",f".size win_{name},{end-start}"])
        emit(start,end)
        offset = end
    emit(offset,len(image))
    lines.append('.section .note.GNU-stack,"",@progbits')
    asm, obj = work/"coff.s", work/"coff.o"
    asm.write_text("\n".join(lines)+"\n")
    invoke("gcc","-c",asm,"-o",obj)
    check_image(obj,record,image)
    return obj


def gcc_object(work):
    text = invoke("gcc","-E","-P","-x","assembler-with-cpp","-D_WIN32=1",WIN/"mx_mapped_512.S")
    text = re.sub(r"^[ \t]*\.seh_\w+.*$", "", text, flags=re.M)
    text = text.replace('.section .rdata,"dr"', '.section .rodata')
    text += '\n.section .note.GNU-stack,"",@progbits\n'
    asm, obj = work/"gcc.s", work/"gcc.o"
    asm.write_text(text)
    invoke("gcc","-c",asm,"-o",obj)
    rename = work/"rename.txt"
    rename.write_text("".join(f"{n} win_{n}\n" for n in sorted(NAMES)))
    invoke("objcopy","--redefine-syms",rename,obj)
    exported(obj)
    return obj


def prepare_caller(case,work,repo):
    # Both callers see the same extra neighboring single-input file.
    # The corrected caller's angle brackets force the candidate -I path.
    ggml = repo/".deps/llama.cpp/ggml"
    inc = [WIN,repo/"src/desktop",ggml/"include",ggml/"src",ggml/"src/ggml-cpu"]
    src = SRC/("legacy/check.cpp" if case=="v1" else "guard.cpp")
    local, deps, obj = work/(case+".cpp"), work/(case+".d"), work/(case+".o")
    shutil.copyfile(src,local)
    invoke("g++","-std=c++17","-O3","-DNDEBUG","-march=x86-64-v3","-DPRIVATE_KERNEL",
           *(f"-I{p}" for p in inc),"-MMD","-MF",deps,"-MT","guard.o","-c",local,"-o",obj)
    files = [Path(s).resolve() for s in shlex.split(deps.read_text().replace("\\\n"," "))
             if s.endswith("/mx_mapped.inc")]
    expected = (work if case=="v1" else WIN)/"mx_mapped.inc"
    require(files == [expected], "Incorrect include selection in "+case)
    refs = sorted(re.findall(r"^\s*U (llmcpu_mx_mapped_\w+)$",
                             invoke("nm","--undefined-only",obj), re.M))
    require(refs == sorted(NAMES[:1] if case=="v1" else NAMES), "Unexpected assembly calls in "+case)
    return obj, dict(include_sha256=fingerprint(expected), references=refs)


def guarded(case,binary,refs):
    env = dict(PATH=os.environ["PATH"], LLMCPU_STOCK="0", LLMCPU_MX_MAPPED="1", LLMCPU_TRACE="1")
    neg = subprocess.run([binary],env=dict(env,LLMCPU_ABI_CLOBBER="1"),text=True,capture_output=True)
    require(neg.returncode==90 and neg.stderr.splitlines()==[FAIL] and not neg.stdout,
            "Clobber detection failed")
    pos = subprocess.run([binary],env=env,text=True,capture_output=True)
    require(pos.returncode==0, f"{case} failed with {pos.returncode} {pos.stderr[-500:]}")
    combined = pos.stdout + pos.stderr
    validate_probe(case,neg.stderr,combined,refs)
    return dict(accepted=case=="v2",clobber_exit=neg.returncode,negative=neg.stderr,
                positive=combined,executable_sha256=fingerprint(binary))


def build(args,work,saved):
    asm = WIN/"mx_mapped_512.S"
    require(fingerprint(asm)==saved["sources"]["src/windows/mx_mapped_512.S"],"Changed assembler source")
    cmd = [args.zig] if args.zig else [sys.executable,"-B","-m","ziglang"]
    obj = work/"mx.obj"
    invoke(*cmd,"cc","-target","x86_64-windows-msvc","-c",asm,"-o",obj)
    record,image = coff(obj.read_bytes(),True)
    # COFF timestamp, debug metadata and symbol numbering may vary.
    comparable = lambda r: {k:v for k,v in r.items() if k!="file_sha256"}
    require(comparable(record)==comparable(saved["coff"]),"COFF instructions, data or unwind rows changed")
    result = dict(coff=record)
    print("Verified three COFF entries, unwind rows and 18 REL32 constants",flush=True)
    if args.coff_only:
        return result
    repo = args.repo.resolve()
    build_dir = args.build.resolve() if args.build else repo/"build/linux"
    lib = build_dir/"llama/ggml/src"
    libs = [lib/f"libggml{s}.a" for s in ("-cpu","","-base")]
    require(all(p.is_file() for p in libs),"Build the accelerated desktop static archives first")
    result["archives"] = {p.name:fingerprint(p) for p in libs}
    linux = {}
    for part in ("linux","windows"):
        path = work/(part+".o")
        invoke("gcc","-c",SRC/part/"mx_mapped_512.S","-o",path)
        linux[part] = elf_sections(path.read_bytes())
    require(linux["linux"]==linux["windows"],"Linux instruction, constant or relocation change")
    result["linux"] = linux
    print("Linux .text, .rodata and .rela.text match",flush=True)
    invoke("gcc","-c",SRC/"adapter.s","-o",work/"adapter.o")
    invoke("gcc","-O2","-c","-DENTRY_COUNT=3",SRC/"driver.c","-o",work/"driver.o")
    shutil.copyfile(SRC/"legacy/mx_mapped.inc",work/"mx_mapped.inc")
    objects = dict(gcc=gcc_object(work),coff=machine_object(work,record,image))
    result["probes"] = {}
    for case in ("v1","v2"):
        caller, report = prepare_caller(case,work,repo)
        require(report["include_sha256"] == saved["probes"][case]["include_sha256"],"Different include")
        result["probes"][case] = report
        for name, target in objects.items():
            binary = work/"bridge"
            invoke("g++",caller,target,work/"adapter.o",work/"driver.o","-Wl,--start-group",
                   *libs,"-Wl,--end-group","-ldl","-lm","-pthread","-o",binary)
            if name=="coff":
                report["linked_image_sha256"] = check_image(binary,record,image)
            report[name] = guarded(case,binary,report["references"])
            outcome = "rejected as expected" if case=="v1" else "accepted"
            print(case,name,outcome,report[name]["positive"].splitlines()[-1],flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo",type=Path,default=Path("."))
    parser.add_argument("--build",type=Path,help="CMake build directory. Defaults to REPO/build/linux")
    parser.add_argument("--zig",help="Use this Zig executable in place of the ziglang Python package")
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--coff-only",action="store_true",help="Check the compiled Windows object without executing it")
    args = parser.parse_args()
    saved = json.loads((HERE/"evidence/record.json").read_text())
    for path,sha in saved["sources"].items():
        require(fingerprint(HERE/path)==sha,"Source mismatch "+path)
    out = args.out.resolve()
    out.mkdir()
    with tempfile.TemporaryDirectory(dir=out) as td:
        result = build(args,Path(td),saved)
    (out/"report.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
    print("Saved",out.name+"/report.json")

if __name__=="__main__":
    main()
