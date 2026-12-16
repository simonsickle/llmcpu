"""Replay the guarded Q4_K screen and verify actual prefetch dispatch on Linux."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess as sp
import sys
from tempfile import TemporaryDirectory
from types import ModuleType


HERE = Path(__file__).resolve().parent
FOUR = Path("results/desktop/avx512/q4-decode/four")
X4 = "LLMCPU_Q4_GEMV4"
HINT = "LLMCPU_Q4_PREFETCH"
ACTIVE = {X4:"1",HINT:"t0_2"}
OTHER = {X4:"1",HINT:"t1_6"}
CONTROLS = {
    "unset":{},
    "baseline":{X4:"1"},
    "t0_2":ACTIVE,
    "t1_6":OTHER,
    "empty":{X4:"1",HINT:""},
    "zero":{X4:"1",HINT:"0"},
    "unselected":{X4:"1",HINT:"t0_4"},
    "suffix":{X4:"1",HINT:"t1_6 "},
    "x4-unset":{HINT:"t0_2"},
    "x4-zero":OTHER|{X4:"0"},
    "x4-invalid":ACTIVE|{X4:"01"},
    "forced-vl":OTHER|{"LLMCPU_AVX512":"256"},
    "avx2-t0":ACTIVE|{"LLMCPU_AVX512":"0","LLMCPU_VNNI":"0"},
    "avx2-t1":OTHER|{"LLMCPU_AVX512":"0","LLMCPU_VNNI":"0"},
    "stock":ACTIVE|{"LLMCPU_STOCK":"1"},
    "raw-off":OTHER|{"LLMCPU_RAW_Q4":"0"},
    "pairs-off":ACTIVE|{"LLMCPU_NO_PAIRS":"1"},
    "sgemm-off":OTHER|{"LLMCPU_NO_SGEMM":"1"},
}
WIDE = {"baseline","t0_2","t1_6","empty","zero","unselected","suffix"}
MARKER = "llmcpu Q4_K dense x4 AVX-512 VNNI"
X4_SYMBOLS = ["llmcpu_q4raw4_512","llmcpu_q4raw4_prefetch_t0_2","llmcpu_q4raw4_prefetch_t1_6"]
FIRST = "PASS AVX2-only dispatch excludes all three x4 symbols"
CODE = "PASS x4, T0_2 and T1_6 instruction bytes match the original screen before relocation"
DIRECT = "PASS 288 guarded views and 49536 FP32 scores per kernel against the original x1"
FINAL = "PASS 18 controls, guarded dispatch, stock parity and 36 raw Q4_K graphs per control"


def line(label):
    hint = label if label in ("t0_2","t1_6") else "off"
    return f"PASS {label} x4={int(label in WIDE)} prefetch={hint}"


def expected():
    return "\n".join([FIRST,CODE,DIRECT,*map(line,CONTROLS),FINAL,""]).encode()


def read(name,digest):
    folder = next(p/FOUR for p in HERE.parents if (p/FOUR/name).is_file())
    raw = (folder/name).read_bytes()
    if sha256(raw).hexdigest()!=digest:
        raise ValueError("Changed prior fixture "+name)
    return raw


def load(name,digest):
    module = ModuleType("prior")
    module.__file__ = str(FOUR/name)
    exec(compile(read(name,digest),name,"exec"),module.__dict__)
    return module


def body(obj,symbol):
    dump = sp.check_output(["objdump","-dw","--disassemble="+symbol,obj],text=True)
    code = b"".join(bytes.fromhex(s.split("\t")[1]) for s in dump.splitlines() if s.count("\t")>=2)
    if not code:
        raise ValueError("Missing "+symbol)
    return code


def screen(root,tmp,lib):
    # Recover the published x4 source before these two candidates were
    # added. The original generator checks each source digest and bounds
    # all hints, including the final row group, before emitting any code.
    generator = load("prefetch/generate.py","31eee4d3225a35ffe86ece521a58e76880c864480ccc000dc76cdb08505ab3dd")
    folder = tmp/"src/desktop"
    folder.mkdir(parents=True)
    for file in generator.FILES:
        data = (root/"src/desktop"/file).read_bytes()
        if file=="q4rows_512.inc":
            kernel = read("kernel.inc","3cd058ea7b5f3f70c17508321706df1d4cce8908e4437fc54636961eb900b146")
            data = data.split(b"// Four rows share one activation",1)[0]+kernel
        (folder/file).write_bytes(data)
    asm = generator.render(tmp)
    receipt = json.loads(read("prefetch/receipt.json","4516ec245ee8c08a5d16d628aee7e710ddf1d3e90a2fe9104be8a724899b5cb5"))
    if sha256(asm).hexdigest()!=receipt["products"]["variants.S"]:
        raise ValueError("Changed screen assembly")
    (tmp/"screen.S").write_bytes(asm)
    sp.run(["cc","-c","screen.S","-o","prior.o"],cwd=tmp,check=True)
    (tmp/"candidate.o").write_bytes(sp.check_output(["ar","p",lib,"kquants_vl.S.o"]))
    for name in X4_SYMBOLS:
        if body(tmp/"prior.o",name)!=body(tmp/"candidate.o",name):
            raise ValueError("Changed instruction bytes "+name)
    print(CODE,flush=True)
    sp.run(["objcopy","--prefix-symbols=screen_","prior.o","screen.o"],cwd=tmp,check=True)
    (tmp/"dispatch.inc").write_bytes(read("check.cpp","9da95be8833d598bf2b522dd897e93ec279b7f6ff2254d2f29409fdcafb1e559"))
    (tmp/"screen.inc").write_bytes(read("prefetch/check.cpp","7498c42c453aebb15bb464a44705afa1f90aee308cba8b1d6a6ceab7bdbd3c2f"))


def verify(binary,args,env,label,proof):
    result = sp.run([binary,*args],env=env,stdout=sp.PIPE,stderr=sp.PIPE,text=True)
    trace = result.stderr.splitlines()
    hint = [f"llmcpu Q4_K prefetch {label} AVX-512 VNNI"] if label in ("t0_2","t1_6") else []
    if (result.returncode or result.stdout.splitlines().count(proof)!=1 or
            [s for s in trace if "Q4_K dense x4" in s]!=([MARKER] if label in WIDE else []) or
            [s for s in trace if "Q4_K prefetch" in s]!=hint):
        sys.stderr.write(result.stdout+result.stderr)
        raise RuntimeError(f"{binary.name} failed for {label}")


def check(root,build):
    old = load("native.py","5189b3258102201c76a8c1254f9f2338d843d0fa91388e36af9a6ea436d19684")
    records = json.loads((build/"compile_commands.json").read_bytes())
    cc = old.recipe(root,build,records,"src/desktop/dispatch.cpp")
    cxx = old.recipe(root,build,records,"tests/kquants.cpp")
    env = {k:v for k,v in os.environ.items() if not k.startswith(("LLMCPU_","GGML_","LLAMA_"))}
    env["LLMCPU_TRACE"]="1"
    folder = build/"llama/ggml/src"
    libs = [folder/("libggml"+tag+".a") for tag in ("-cpu","","-base")]
    with TemporaryDirectory() as t:
        tmp = Path(t)
        restricted = tmp/"dispatch.o"
        sp.run([*cc,"-DLLMCPU_TEST_AVX2_ONLY","-c",root/"src/desktop/dispatch.cpp","-o",restricted],
               cwd=build,env=env,check=True)
        if ("llmcpu_q4raw4_" in sp.check_output(["nm",restricted],text=True) or
                HINT.encode() in restricted.read_bytes()):
            raise ValueError("Prefetch in AVX2-only dispatch")
        print(FIRST,flush=True)
        screen(root,tmp,libs[0])
        def compile_check(target,options):
            sp.run([*cxx,"-std=c++17","-I",tmp,*options,HERE/"check.cpp",tmp/"screen.o",
                    "-Wl,--start-group",*libs,"-Wl,--end-group","-lm","-pthread","-ldl","-o",tmp/target],
                   cwd=build,env=env,check=True)
        compile_check("direct",["-DDIRECT_GUARDS"])
        verify(tmp/"direct",[],env,"direct",
               "PASS 288 guarded views, 49536 FP32 scores per kernel, baseline and six variants match x1")
        print(DIRECT,flush=True)
        names = X4_SYMBOLS+["llmcpu_q4raw_prepared_512","llmcpu_q4raw_prep_512"]
        compile_check("mapped",["-Wl,--wrap="+name for name in names])
        for label,settings in CONTROLS.items():
            raw = label not in ("stock","raw-off")
            dense = raw and label not in ("pairs-off","sgemm-off")
            vnni = not label.startswith("avx2-")
            wide = vnni and label!="forced-vl"
            child = env|settings|{"EXPECTED_DISTANCE":{"t0_2":"2","t1_6":"6"}.get(label,"0")}
            args = [str(int(v)) for v in (label in WIDE,dense,raw,wide,vnni)]
            verify(tmp/"mapped",args,child,label,"PASS 264 guarded strips, 96 dense projections, 12 GGML graphs")
            verify(build/"bin/check-kquants",["--raw-q4"],child,label,
                   "Raw Q4_K dots, panels and 36 full GGML graphs match stock.")
            print(line(label),flush=True)
        print(FINAL,flush=True)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--build",type=Path)
    args = parser.parse_args()
    root = args.source.resolve(strict=True)
    check(root,(args.build or root/"build/linux").resolve(strict=True))
