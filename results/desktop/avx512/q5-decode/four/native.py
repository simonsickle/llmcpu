"""Check both Q5_K x4 arithmetic variants and the real GGML dispatch."""
from argparse import ArgumentParser
import os
from pathlib import Path
import subprocess as sp
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
FLAG = "LLMCPU_Q5_GEMV4"
ON = {FLAG:"1"}
CONTROLS = {
    "unset":{},
    "zero":{FLAG:"0"},
    "empty":{FLAG:""},
    "invalid":{FLAG:"01"},
    "one":ON,
    "forced-vl":ON|{"LLMCPU_AVX512":"256"},
    "avx2":ON|{"LLMCPU_AVX512":"0","LLMCPU_VNNI":"0"},
    "stock":ON|{"LLMCPU_STOCK":"1"},
    "raw-off":ON|{"LLMCPU_RAW_Q5":"0"},
    "pairs-off":ON|{"LLMCPU_NO_PAIRS":"1"},
    "sgemm-off":ON|{"LLMCPU_NO_SGEMM":"1"},
}
GUARDS = "PASS 944 guarded Q5_K x4 calls and 40192 scores in all four rounding modes"
MARKER = "llmcpu Q5_K dense x4 AVX-512 VNNI"
GRAPHS = "Raw Q5_K dots, panels and 36 full GGML graphs match stock."


def line(label):
    return f"PASS {label} x4={int(label=='one')} Q5_K dots, panels and 36 GGML graphs"


def expected():
    return "\n".join([GUARDS,*map(line,CONTROLS),""]).encode()


def arithmetic(root):
    with TemporaryDirectory() as tmp:
        exe = Path(tmp)/"q5"
        sp.run(["c++","-std=c++17","-O2","-mfma","-mf16c","-ffp-contract=off","-frounding-math",
                HERE/"check.cpp",root/"src/desktop/kquants_vl.S","-o",exe],check=True)
        if sp.check_output([exe])!=(GUARDS+"\n").encode():
            raise ValueError("Incomplete guarded arithmetic checks")
        print(GUARDS,flush=True)


def dispatch(checker):
    env = {k:v for k,v in os.environ.items() if not k.startswith(("LLMCPU_","GGML_","LLAMA_"))}
    env["LLMCPU_TRACE"] = "1"
    for label,settings in CONTROLS.items():
        run = sp.run([checker,"--raw-q5"],env=env|settings,capture_output=True,text=True)
        markers = [s for s in run.stderr.splitlines() if "Q5_K dense x4" in s]
        if (run.returncode or run.stdout.splitlines().count(GRAPHS)!=1 or
                markers!=([MARKER] if label=="one" else [])):
            raise ValueError(f"Unexpected {label} dispatch or scores ({run.returncode})\n"
                             +run.stderr+run.stdout)
        print(line(label),flush=True)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--source",type=Path,required=True)
    cli.add_argument("--standalone",action="store_true",help="Only test the assembly against x1 and scalar dots")
    args = cli.parse_args()
    root = args.source.resolve(strict=True)
    arithmetic(root)
    if not args.standalone:
        dispatch(root/"build/linux/bin/check-kquants")
