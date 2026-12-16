"""Verify merged Q4_K selectors with the Linux check-kquants executable."""
from argparse import ArgumentParser
from collections import Counter
import os
from pathlib import Path
import subprocess as sp
import sys

WIDE="AVX-512 VNNI"
VL="AVX-VNNI"
AVX2="AVX2"
TWO={"LLMCPU_Q4_TWO":"split"}
GROUP={"LLMCPU_Q4_RAW_BATCH":"1"}
BOTH=TWO|GROUP
LIMIT={"LLMCPU_AVX512":"256"}
BASE={"LLMCPU_AVX512":"0","LLMCPU_VNNI":"0"}
RAW="Raw Q4_K dots, panels and 36 full GGML graphs match stock."
TILES="Q4_K matches compiled tiled FP32 outputs with padded rows, extreme sums and partial tiles."


def cases():
    # An isolated inapplicable selector must leave ordinary dispatch in place.
    for name,isa,opts in (("auto",WIDE,{}),("vl",VL,LIMIT),("avx2",AVX2,BASE)):
        yield name+"-default",isa,opts,"off"
        yield name+"-two",isa,opts|TWO,"split" if isa==WIDE else "off"
        yield name+"-group",isa,opts|GROUP,"off" if isa==WIDE else "group"
        yield name+"-both",isa,opts|BOTH,"split" if isa==WIDE else "group"
    yield "vnni-off",AVX2,LIMIT|BOTH|{"LLMCPU_VNNI":"0"},"group"
    yield "auto-invalid",WIDE,GROUP|{"LLMCPU_Q4_TWO":"split "},"off"
    yield "avx2-invalid",AVX2,BASE|TWO|{"LLMCPU_Q4_RAW_BATCH":"01"},"off"
    yield "auto-no-sgemm",WIDE,BOTH|{"LLMCPU_NO_SGEMM":"1"},"off"
    yield "avx2-no-sgemm",AVX2,BASE|BOTH|{"LLMCPU_NO_SGEMM":"1"},"off"
    yield "vl-no-pairs",VL,LIMIT|BOTH|{"LLMCPU_NO_PAIRS":"1"},"off"
    yield "vl-raw-off",VL,LIMIT|BOTH|{"LLMCPU_RAW_Q4":"0"},"off"
    yield "stock",WIDE,BOTH|{"LLMCPU_STOCK":"1"},"off"


CASES=tuple(cases())
FINAL=f"PASS {len(CASES)} controls and {36*len(CASES)} raw Q4_K graph checks against stock"


def evidence(isa,settings,choice):
    stock=settings.get("LLMCPU_STOCK")=="1"
    raw=not stock and settings.get("LLMCPU_RAW_Q4")!="0"
    quant="stock" if stock else WIDE if isa==WIDE else AVX2
    markers=["llmcpu Q8_K quantize "+quant]
    markers.append("llmcpu Q4_K raw dot "+isa if raw else "llmcpu Q4_K raw stock")
    # The raw test also runs singleton strips, padded panels and tails.
    if raw and "LLMCPU_NO_PAIRS" not in settings:
        markers.append("llmcpu Q4_K raw GEMV "+isa)
        if isa==WIDE:
            markers.append("llmcpu Q4_K rows "+WIDE)
    if choice=="split":
        markers.append("llmcpu Q4_K two split "+WIDE)
    elif choice=="group":
        markers.append("llmcpu Q4_K raw rows "+isa)
    return [RAW,TILES] if raw else [RAW],markers


def validate(case,stdout,stderr):
    name,isa,settings,choice=case
    proofs,markers=evidence(isa,settings,choice)
    if stdout.splitlines()!=proofs:
        raise ValueError(f"{name} missing or unexpected numerical checks")
    watch=("Q4_K two","Q4_K raw ","Q4_K rows","Q4_K dense x4","Q8_K quantize")
    lines=stderr.splitlines()
    actual=[s for s in lines if any(tag in s for tag in watch)]
    if Counter(actual)!=Counter(markers):
        raise ValueError(f"{name} expected {markers!r}, observed {actual!r}")
    for s in lines:
        if not s.startswith("llmcpu "):
            continue
        if isa==AVX2 and ("VNNI" in s or "AVX-512" in s):
            raise ValueError(f"{name} unexpected ISA {s}")
        if isa==VL and "AVX-512" in s and s!="llmcpu VNNI encoding AVX-512VL":
            raise ValueError(f"{name} unexpected wide operation {s}")


def line(case):
    name,isa,settings,choice=case
    _,markers=evidence(isa,settings,choice)
    return f"PASS {name} selected={choice} " + " | ".join(s.removeprefix("llmcpu ") for s in markers)


def expected():
    return "\n".join([*map(line,CASES),FINAL,""]).encode()


def check(root):
    binary=root/"build/linux/bin/check-kquants"
    env={k:v for k,v in os.environ.items() if not k.startswith(("LLMCPU_","GGML_","LLAMA_"))}
    env.update(LC_ALL="C",LLMCPU_TRACE="1",LLMCPU_STOCK="0",LLMCPU_BATCH_MIN="2",LLMCPU_MATRIX_ROWS="0")
    for case in CASES:
        name,_,settings,_=case
        result=sp.run([binary,"--raw-q4"],env=env|settings,text=True,capture_output=True,timeout=120)
        if result.returncode:
            sys.stderr.write(result.stdout+result.stderr)
            raise RuntimeError(f"{name} failed with status {result.returncode}")
        validate(case,result.stdout,result.stderr)
        print(line(case),flush=True)
    print(FINAL,flush=True)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--source",type=Path,required=True)
    check(cli.parse_args().source.resolve(strict=True))
