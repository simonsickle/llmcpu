"""Verify mapped Q4_K scheduling, actual queue use and isolated AVX2 fallback."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import shlex
import subprocess as sp
import sys
from tempfile import TemporaryDirectory

FOUR="LLMCPU_Q4_GEMV4"
FLAG="LLMCPU_Q4_QUEUE"
ON={FOUR:"1",FLAG:"1"}
CONTROLS={
    "unset":{},
    "static":{FOUR:"1"},
    "queue":ON,
    "x4-unset":{FLAG:"1"},
    "x4-zero":ON|{FOUR:"0"},
    "x4-invalid":ON|{FOUR:"01"},
    "invalid":ON|{FLAG:"01"},
    "zero":ON|{FLAG:"0"},
    "empty":ON|{FLAG:""},
    "forced-vl":ON|{"LLMCPU_AVX512":"256"},
    "avx2":ON|{"LLMCPU_AVX512":"0","LLMCPU_VNNI":"0"},
    "stock":ON|{"LLMCPU_STOCK":"1"},
    "raw-off":ON|{"LLMCPU_RAW_Q4":"0"},
    "pairs-off":ON|{"LLMCPU_NO_PAIRS":"1"},
    "sgemm-off":ON|{"LLMCPU_NO_SGEMM":"1"},
}
X4={"static","queue","invalid","zero","empty"}
FIRST="PASS isolated AVX2 matrix has no queue marker and dispatch has no Q4_K x4 reference"
FINAL="PASS Q4_K x4 row queue with 15 controls and isolated fallback"
MARKER="llmcpu Q4_K x4 row queue AVX-512 VNNI"
BASE="llmcpu Q4_K dense x4 AVX-512 VNNI"


def line(label):
    return f"PASS {label} x4={int(label in X4)} queue={int(label=='queue')} guards, counter and stock parity"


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


def verify(binary,env,label):
    result=sp.run([binary,"--raw-q4"],env=env,stdout=sp.PIPE,stderr=sp.PIPE,text=True)
    diagnostics=result.stderr.splitlines()
    proof=result.stdout.splitlines()
    if (result.returncode or
            proof.count("Raw Q4_K dots, panels and 36 full GGML graphs match stock.")!=1 or
            proof.count("Q4_K queue cuts, guards, counter and four concurrent graphs match stock.")!=1 or
            [s for s in diagnostics if "Q4_K x4 row queue" in s]!=([MARKER] if label=="queue" else []) or
            [s for s in diagnostics if "Q4_K dense x4" in s]!=([BASE] if label in X4 else [])):
        sys.stderr.write(result.stdout+result.stderr)
        raise RuntimeError(f"{label} failed with status {result.returncode}")


def check(root,build):
    records=json.loads((build/"compile_commands.json").read_bytes())
    env={k:v for k,v in os.environ.items() if not k.startswith(("LLMCPU_","GGML_","LLAMA_"))}
    env["LLMCPU_TRACE"]="1"
    with TemporaryDirectory() as temp:
        tmp=Path(temp)
        def run(args):
            return sp.run(args,cwd=build,env=env,stdout=sp.PIPE,text=True,check=True).stdout
        for name in ("matrix","dispatch"):
            path=f"src/desktop/{name}.cpp"
            cc=recipe(root,build,records,path)
            restricted=tmp/(name+".o")
            run([*cc,"-DLLMCPU_TEST_AVX2_ONLY","-c",root/path,"-o",restricted])
            if MARKER.encode() in restricted.read_bytes() or "llmcpu_q4raw4_512" in run(["nm",restricted]):
                raise ValueError(f"Restricted {name} unexpectedly includes the queue or x4 kernel")
        print(FIRST,flush=True)
        for label,settings in CONTROLS.items():
            verify(build/"bin/check-kquants",env|settings,label)
            print(line(label),flush=True)
        print(FINAL,flush=True)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--source",type=Path,required=True)
    cli.add_argument("--build",type=Path)
    args=cli.parse_args()
    source=args.source.resolve(strict=True)
    check(source,(args.build or source/"build/linux").resolve(strict=True))
