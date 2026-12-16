"""Exercise two and four simultaneous Q4_K inputs with the same Linux executable."""
from argparse import ArgumentParser
from hashlib import sha256
import os
from pathlib import Path
import subprocess as sp
import sys
from types import ModuleType

# The two-slot probe already checks the raw products, ISA, pair and group
# markers. Add the four-input trace independently, including co-dispatch.
REFERENCE=Path("results/desktop/batching/qwen25/two/native.py")
path=next(p/REFERENCE for p in Path(__file__).resolve().parents if (p/REFERENCE).is_file())
source=path.read_bytes()
if sha256(source).hexdigest()!="b7d1f386105e50f1a713bc331ecddb20073c4b03c798c96547d37dd366694560":
    raise ValueError("Changed two-slot native probe")
two=ModuleType("two_slot_native")
two.__file__=str(path)
exec(compile(source,str(path),"exec"),two.__dict__)

FOUR={"LLMCPU_Q4_FOUR":"1"}
ALL=two.BOTH|FOUR
MARKER="llmcpu Q4_K four split AVX-512 VNNI"


def cases():
    # Expected dispatch of the two wide products and the narrow grouped
    # product. The latter is mutually exclusive with both wide paths.
    subsets=(
        ("default",{},"off",False,False),
        ("two",two.TWO,"split",False,False),
        ("four",FOUR,"off",True,False),
        ("group",two.GROUP,"off",False,True),
        ("two-four",two.TWO|FOUR,"split",True,False),
        ("two-group",two.BOTH,"split",False,True),
        ("four-group",FOUR|two.GROUP,"off",True,True),
        ("all",ALL,"split",True,True),
    )
    for tag,flags,pair,four,group in subsets:
        yield "auto-"+tag,two.WIDE,flags,pair,four
        for name,isa,restriction in (("avx2",two.AVX2,two.BASE),("vl",two.VL,two.LIMIT)):
            yield name+"-"+tag,isa,flags|restriction,"group" if group else "off",False
    yield "bad-four",two.WIDE,ALL|{"LLMCPU_Q4_FOUR":"01"},"split",False
    yield "bad-two",two.WIDE,ALL|{"LLMCPU_Q4_TWO":"split "},"off",True
    yield "bad-wide",two.WIDE,ALL|{"LLMCPU_Q4_TWO":"1","LLMCPU_Q4_FOUR":"1 "},"off",False
    yield "bad-group",two.AVX2,two.BASE|ALL|{"LLMCPU_Q4_RAW_BATCH":"01"},"off",False
    yield "auto-no-sgemm",two.WIDE,ALL|{"LLMCPU_NO_SGEMM":"1"},"off",False
    yield "avx2-no-sgemm",two.AVX2,two.BASE|ALL|{"LLMCPU_NO_SGEMM":"1"},"off",False
    yield "auto-no-pairs",two.WIDE,ALL|{"LLMCPU_NO_PAIRS":"1"},"off",False
    yield "vl-no-pairs",two.VL,two.LIMIT|ALL|{"LLMCPU_NO_PAIRS":"1"},"off",False
    yield "auto-raw-off",two.WIDE,ALL|{"LLMCPU_RAW_Q4":"0"},"off",False
    yield "vl-raw-off",two.VL,two.LIMIT|ALL|{"LLMCPU_RAW_Q4":"0"},"off",False
    yield "stock",two.WIDE,ALL|{"LLMCPU_STOCK":"1"},"off",False
    yield "vnni-off",two.AVX2,two.LIMIT|ALL|{"LLMCPU_VNNI":"0"},"group",False


CASES=tuple(cases())
FINAL=f"PASS {len(CASES)} controls and {36*len(CASES)} raw Q4_K graph checks against stock"


def validate(case,stdout,stderr):
    two.validate(case[:4],stdout,stderr)
    actual=[s for s in stderr.splitlines() if "Q4_K four" in s]
    if actual!=([MARKER] if case[4] else []):
        raise ValueError(f"{case[0]} unexpected four-input markers {actual!r}")


def line(case):
    name,isa,flags,choice,four=case
    _,markers=two.evidence(isa,flags,choice)
    if four:
        markers.append(MARKER)
    return f"PASS {name} " + " | ".join(s.removeprefix("llmcpu ") for s in markers)


def expected():
    return "\n".join([*map(line,CASES),FINAL,""]).encode()


def check(root):
    binary=root/"build/linux/bin/check-kquants"
    env={k:v for k,v in os.environ.items() if not k.startswith(("LLMCPU_","GGML_","LLAMA_"))}
    env.update(LC_ALL="C",LLMCPU_TRACE="1",LLMCPU_STOCK="0",LLMCPU_BATCH_MIN="2",LLMCPU_MATRIX_ROWS="0")
    for case in CASES:
        result=sp.run([binary,"--raw-q4"],env=env|case[2],text=True,capture_output=True,timeout=120)
        if result.returncode:
            sys.stderr.write(result.stdout+result.stderr)
            raise RuntimeError(f"{case[0]} failed with status {result.returncode}")
        validate(case,result.stdout,result.stderr)
        print(line(case),flush=True)
    print(FINAL,flush=True)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--source",type=Path,required=True)
    check(cli.parse_args().source.resolve(strict=True))
