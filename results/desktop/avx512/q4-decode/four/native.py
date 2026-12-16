"""Exercise mapped Q4_K singleton dispatch against the linked stock implementation."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import shlex
import subprocess as sp
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
FLAG = "LLMCPU_Q4_GEMV4"
ON = {FLAG:"1"}
CONTROLS = {
    "unset":{},
    "zero":{FLAG:"0"},
    "invalid":{FLAG:"01"},
    "one":ON,
    "forced-vl":ON|{"LLMCPU_AVX512":"256"},
    "avx2":ON|{"LLMCPU_AVX512":"0","LLMCPU_VNNI":"0"},
    "stock":ON|{"LLMCPU_STOCK":"1"},
    "raw-off":ON|{"LLMCPU_RAW_Q4":"0"},
    "pairs-off":ON|{"LLMCPU_NO_PAIRS":"1"},
    "sgemm-off":ON|{"LLMCPU_NO_SGEMM":"1"},
    "empty":{FLAG:""},
}
FIRST = "PASS AVX2-only dispatch has no Q4_K x4 reference"
FINAL = "PASS Q4_K dense x4 with 11 controls and isolated fallback"
MARKER = "llmcpu Q4_K dense x4 AVX-512 VNNI"


def line(label):
    return f"PASS {label} x4={int(label=='one')} dispatch, guards, graphs and stock parity"


def expected():
    return "\n".join([FIRST,*map(line,CONTROLS),FINAL,""]).encode()


def recipe(root,build,records,path):
    [row]=[rec for rec in records if Path(rec["file"]).resolve()==root/path]
    if Path(row["directory"]).resolve()!=build:
        raise ValueError("Unexpected compiler working directory")
    words=shlex.split(row["command"])
    start=words.index("-o")
    if words[start+2:]!=["-c",row["file"]] or "-DLLMCPU_TEST_AVX2_ONLY" in words:
        raise ValueError(f"Expected an ordinary CMake compile for {path}")
    return words[:start]


def verify(binary,options,env,on,proof):
    result=sp.run([binary,*options],env=env,stdout=sp.PIPE,stderr=sp.PIPE,text=True)
    diagnostics=result.stderr.splitlines()
    if (result.returncode or result.stdout.splitlines().count(proof)!=1 or
            diagnostics.count(MARKER)!=int(on) or
            [s for s in diagnostics if "Q4_K dense x4" in s] != ([MARKER] if on else [])):
        sys.stderr.write(result.stdout+result.stderr)
        raise RuntimeError(f"{binary.name} failed with status {result.returncode}")


def check(root,build):
    records=json.loads((build/"compile_commands.json").read_bytes())
    cc=recipe(root,build,records,"src/desktop/dispatch.cpp")
    cxx=recipe(root,build,records,"tests/kquants.cpp")
    env={k:v for k,v in os.environ.items() if not k.startswith(("LLMCPU_","GGML_","LLAMA_"))}
    env["LLMCPU_TRACE"]="1"
    lib=build/"llama/ggml/src"
    archives=[lib/("libggml"+tag+".a") for tag in ("-cpu","","-base")]
    with TemporaryDirectory() as temp:
        tmp=Path(temp)
        def run(args):
            return sp.run(args,cwd=build,env=env,stdout=sp.PIPE,text=True,check=True).stdout
        restricted=tmp/"restricted.o"
        run([*cc,"-DLLMCPU_TEST_AVX2_ONLY","-c",root/"src/desktop/dispatch.cpp","-o",restricted])
        if "llmcpu_q4raw4_512" in run(["nm",restricted]):
            raise ValueError("Restricted dispatcher unexpectedly uses the new kernel")
        print(FIRST,flush=True)
        checker=tmp/"mapped"
        names=["llmcpu_q4raw4_512","llmcpu_q4raw_prepared_512","llmcpu_q4raw_prep_512"]
        run([*cxx,"-std=c++17",HERE/"check.cpp",*["-Wl,--wrap="+k for k in names],
             "-Wl,--start-group",*archives,"-Wl,--end-group","-lm","-pthread","-ldl","-o",checker])
        for label,settings in CONTROLS.items():
            child=env|settings
            enabled=label=="one"
            raw=label not in ("raw-off","stock")
            dense=raw and label not in ("pairs-off","sgemm-off")
            wide=label not in ("avx2","forced-vl")
            args=[str(int(v)) for v in (enabled,dense,raw,wide,label!="avx2")]
            verify(checker,args,child,enabled,"PASS 264 guarded strips, 96 dense projections, 12 GGML graphs")
            verify(build/"bin/check-kquants",["--raw-q4"],child,enabled,
                   "Raw Q4_K dots, panels and 36 full GGML graphs match stock.")
            print(line(label),flush=True)
        print(FINAL,flush=True)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--source",type=Path,required=True)
    cli.add_argument("--build",type=Path)
    args=cli.parse_args()
    source=args.source.resolve(strict=True)
    check(source,(args.build or source/"build/linux").resolve(strict=True))
