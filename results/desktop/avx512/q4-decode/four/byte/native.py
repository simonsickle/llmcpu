"""Check both four-row Q4_K implementations against stock GGML and one another."""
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
PREV = Path("results/desktop/avx512/q4-decode/four")
BASE = next(d/PREV for d in HERE.parents if (d/PREV/"native.py").is_file())


def pinned(name,digest):
    data = (BASE/name).read_bytes()
    if sha256(data).hexdigest()!=digest:
        raise ValueError("Changed Q4_K test helper "+name)
    return data


old = ModuleType("original")
old.__file__ = str(BASE/"native.py")
exec(compile(pinned("native.py","5189b3258102201c76a8c1254f9f2338d843d0fa91388e36af9a6ea436d19684"),
             old.__file__,"exec"),old.__dict__)
CHECK = pinned("check.cpp","9da95be8833d598bf2b522dd897e93ec279b7f6ff2254d2f29409fdcafb1e559")
DP = "LLMCPU_Q4_GEMV4_DP"
MARKER = "llmcpu Q4_K x4 byte dots AVX-512 VNNI"
# The earlier eleven environments cover x4 enablement and all fallbacks.
# Request byte dots in each, then separately check the new setting itself.
CONTROLS = {label:v|{DP:"1"} for label,v in old.CONTROLS.items()}
CONTROLS.update(original=old.ON,dp_zero=old.ON|{DP:"0"},dp_invalid=old.ON|{DP:"01"},
                dp_empty=old.ON|{DP:""})
ORIGINAL = {"original","dp_zero","dp_invalid","dp_empty"}
FIRST = "PASS AVX2-only dispatch has no Q4_K x4 references"
PROOF = "PASS 264 guarded strips, 96 dense projections, 12 GGML graphs"
LINKED = "Raw Q4_K dots, panels and 36 full GGML graphs match stock."


def line(label):
    return f"PASS {label} original={int(label in ORIGINAL)} byte={int(label=='one')} guards and GGML"


def expected():
    return "\n".join([FIRST,*map(line,CONTROLS),""]).encode()


def verify(binary,args,env,proof,label):
    run = sp.run([binary,*args],env=env,capture_output=True,text=True)
    lines = run.stderr.splitlines()
    expected_markers = ([old.MARKER] if label in ORIGINAL else [old.MARKER,MARKER] if label=="one" else [])
    if (run.returncode or run.stdout.splitlines().count(proof)!=1 or
            sorted(s for s in lines if "Q4_K dense x4" in s or "Q4_K x4 byte" in s)!=sorted(expected_markers)):
        sys.stderr.write(run.stdout+run.stderr)
        raise ValueError(f"{binary.name} {label} failed ({run.returncode})")


def check(root):
    build = root/"build/linux"
    records = json.loads((build/"compile_commands.json").read_bytes())
    cc = old.recipe(root,build,records,"src/desktop/dispatch.cpp")
    cxx = old.recipe(root,build,records,"tests/kquants.cpp")
    env = {k:v for k,v in os.environ.items() if not k.startswith(("LLMCPU_","GGML_","LLAMA_","CHECK_Q4_"))}
    env["LLMCPU_TRACE"]="1"
    lib = build/"llama/ggml/src"
    archives = [lib/("libggml"+tag+".a") for tag in ("-cpu","","-base")]
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        restricted = folder/"restricted.o"
        sp.run([*cc,"-DLLMCPU_TEST_AVX2_ONLY","-c",root/"src/desktop/dispatch.cpp","-o",restricted],
               cwd=build,env=env,check=True)
        if b"llmcpu_q4raw4_" in sp.check_output(["nm",restricted]):
            raise ValueError("AVX2-only dispatcher references an x4 kernel")
        print(FIRST,flush=True)
        checker = folder/"mapped"
        (folder/"baseline.inc").write_bytes(CHECK)
        names = ("llmcpu_q4raw4_512","llmcpu_q4raw4_dp_512","llmcpu_q4raw_prepared_512","llmcpu_q4raw_prep_512")
        sp.run([*cxx,"-std=c++17","-I",folder,HERE/"check.cpp",*["-Wl,--wrap="+k for k in names],
                "-Wl,--start-group",*archives,"-Wl,--end-group","-lm","-pthread","-ldl","-o",checker],
               cwd=build,env=env,check=True)
        for label,settings in CONTROLS.items():
            child = env|settings
            enabled = label=="one" or label in ORIGINAL
            if label=="one":
                child["CHECK_Q4_BYTE_DOTS"]="1"
            raw = label not in ("raw-off","stock")
            dense = raw and label not in ("pairs-off","sgemm-off")
            wide = label not in ("avx2","forced-vl")
            args = [str(int(v)) for v in (enabled,dense,raw,wide,label!="avx2")]
            verify(checker,args,child,PROOF,label)
            verify(build/"bin/check-kquants",["--raw-q4"],child,LINKED,label)
            print(line(label),flush=True)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--source",type=Path,required=True)
    args = cli.parse_args()
    check(args.source.resolve(strict=True))
