"""Check ordinary and restricted AVX-512 Q4_K prompt tile dispatch on Linux."""
from argparse import ArgumentParser
import importlib.util
import json
import os
from pathlib import Path
import re
import shlex
import subprocess as sp
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
FLAG = "LLMCPU_FOLD4_W16"
ON = {FLAG:"1"}
CONTROLS = {
    "unset":{},
    "empty":{FLAG:""},
    "zero":{FLAG:"0"},
    "invalid":{FLAG:"01"},
    "one":ON,
    "forced-vl":ON|{"LLMCPU_AVX512":"256"},
    "avx2":ON|{"LLMCPU_AVX512":"0","LLMCPU_VNNI":"0"},
    "stock":ON|{"LLMCPU_STOCK":"1"},
    "raw-off":ON|{"LLMCPU_RAW_Q4":"0"},
    "fold-off":ON|{"LLMCPU_FOLD4":"0"},
}
FIRST = "PASS restricted fold4 object has no W16 references"
SECOND = "PASS both FP32 epilogues with 136 guarded tiles each"
ABI = "PASS Win64 assembly calls on Linux with W16 disabled and enabled"
FINAL = "PASS Q4_K dense 16x8 controls, graph parity, fallback and signed zero"
MARKER = "llmcpu Q4_K dense 16x8 AVX-512 VNNI"
PROOF = "Raw Q4_K dots, panels and 36 full GGML graphs match stock."
GUARD = "PASS 136 guarded tiles and capacity checks"


def line(label):
    return f"PASS {label} W16={int(label=='one')} dispatch and guarded outputs"


def expected():
    return "\n".join([FIRST,*map(line,CONTROLS),SECOND,ABI,FINAL,""]).encode()


def recipe(root,build,records,path):
    [row]=[rec for rec in records if Path(rec["file"]).resolve()==root/path]
    if Path(row["directory"]).resolve()!=build:
        raise ValueError("Unexpected compiler working directory")
    words=shlex.split(row["command"])
    start=words.index("-o")
    if words[start+2:]!=["-c",row["file"]] or "-DLLMCPU_TEST_AVX2_ONLY" in words:
        raise ValueError(f"Expected an ordinary CMake compile for {path}")
    return words[:start]


def verify(binary,options,env,on,proof,*,abi=False):
    result=sp.run([binary,*options],env=env,capture_output=True,text=True)
    markers = [s for s in result.stderr.splitlines() if "Q4_K dense 16x8" in s]
    if (result.returncode or result.stdout.splitlines().count(proof)!=1 or
            markers!=([MARKER] if on else []) or
            (abi and not re.search(r"Entered [1-9]\d* of \d+ Win64 assembly wrappers",result.stderr))):
        sys.stderr.write(result.stdout+result.stderr)
        raise RuntimeError(f"{binary.name} failed with status {result.returncode}")


def windows(root,build,tmp,env):
    # Execute _WIN32 assembly through the same bridge as the existing ABI suite.
    spec=importlib.util.spec_from_file_location("win64",root/"scripts/check_win64_abi.py")
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    binary=module.link(module.build_config(build),build,tmp)
    probe=sp.run([binary],capture_output=True,text=True,env=env|{"LLMCPU_ABI_CLOBBER":"1"})
    if probe.returncode!=90 or "Win64 ABI mismatch in abi_probe, xmm6" not in probe.stderr:
        raise RuntimeError("Missing ABI negative control")
    for on in (False,True):
        verify(binary,["--raw-q4"],env|(ON if on else {}),on,PROOF,abi=True)


def check(root,build):
    records=json.loads((build/"compile_commands.json").read_bytes())
    cc=recipe(root,build,records,"src/desktop/fold4.cpp")
    cxx=recipe(root,build,records,"tests/kquants.cpp")
    env={k:v for k,v in os.environ.items() if not k.startswith(("LLMCPU_","GGML_","LLAMA_"))}
    env["LLMCPU_TRACE"]="1"
    lib=build/"llama/ggml/src"
    archives=[lib/("libggml"+tag+".a") for tag in ("-cpu","","-base")]
    with TemporaryDirectory() as temp:
        tmp=Path(temp)
        def run(args):
            return sp.run(args,cwd=build,env=env,input="",stdout=sp.PIPE,text=True,check=True).stdout
        fold=root/"src/desktop/fold4.cpp"
        restricted=tmp/"restricted.o"
        run([*cc,"-DLLMCPU_TEST_AVX2_ONLY","-c",fold,"-o",restricted])
        if "llmcpu_f4" in run(["nm","-u",restricted]):
            raise ValueError("Restricted dispatcher unexpectedly uses the new kernel")
        print(FIRST,flush=True)
        fused="#define __FMA__ " in run([*cc,"-dM","-E","-x","c++","-"])
        names=("llmcpu_f4x8","llmcpu_f4w16","llmcpu_f4w_fma_512","llmcpu_f4w_tile_512")
        def link(path,objects):
            run([*cxx,"-std=c++17",HERE/"check.cpp",*objects,*["-Wl,--wrap="+k for k in names],
                 "-Wl,--start-group",*archives,"-Wl,--end-group","-lm","-pthread","-ldl","-o",path])
        checker=tmp/"guarded"
        link(checker,[])
        for label,settings in CONTROLS.items():
            child=env|settings
            enabled=label=="one"
            verify(checker,[str(int(enabled)),str(int(fused))],child,enabled,GUARD)
            if label in ("one","unset","avx2","forced-vl"):
                verify(build/"bin/check-kquants",["--raw-q4"],child,enabled,PROOF)
            print(line(label),flush=True)
        verify(build/"bin/check-kquants",["--fold5"],env|ON,False,
               "Q5_K matches compiled tiled FP32 outputs with padded rows, extreme sums and partial tiles.")
        # Transform both sides of the same direct comparison together.
        # The independent compiled GGML graph controls use the original flags.
        opposite=tmp/"opposite.o"
        run([*cc,"-mno-fma" if fused else "-mfma","-c",fold,"-o",opposite])
        other=tmp/"alternate"
        link(other,[opposite])
        verify(other,["1",str(int(not fused))],env|ON,True,GUARD)
        print(SECOND,flush=True)
        windows(root,build,tmp,env)
        print(ABI,flush=True)
        print(FINAL,flush=True)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--source",type=Path,required=True)
    cli.add_argument("--build",type=Path)
    args=cli.parse_args()
    source=args.source.resolve(strict=True)
    check(source,(args.build or source/"build/linux").resolve(strict=True))
