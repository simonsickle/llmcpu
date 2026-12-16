"""Check the four-row byte-dot dependencies in both linked programs."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import sys
from types import ModuleType

BASE = Path("results/desktop/avx512/q5-decode/four")


def helper(name,expected):
    path = next(p/BASE/name for p in Path(__file__).resolve().parents if (p/BASE/name).is_file())
    raw = path.read_bytes()
    if sha256(raw).hexdigest()!=expected:
        raise ValueError("Different replay module "+name)
    module = ModuleType("shared_"+path.stem)
    module.__file__ = str(path)
    exec(compile(raw,str(path),"exec"),module.__dict__)
    return module


shared = helper("build.py","48a543bd38dadfae139764cce3626bc7287bef58584fec0bcb735da7ef08506f")
prior,encode,digest,receipt = shared.prior,shared.encode,shared.digest,shared.receipt
OPTIONS,GENERATED,UNITS = shared.OPTIONS,shared.GENERATED,shared.UNITS
UNITS["src/desktop/kquants_vl.S"][-1] = "src/desktop/q4four_dp_512.inc"


def binary(path):
    raw = path.read_bytes()
    if not raw.startswith(b"\x7fELF") or any(s not in raw for s in (
            b"llmcpu Q4_K x4 byte dots AVX-512 VNNI",b"LLMCPU_Q4_GEMV4_DP",
            b"llmcpu_q4raw4_512",b"llmcpu_q4raw4_dp_512")):
        raise ValueError("Missing Q4_K x4 variant in "+str(path))
    return digest(raw)


shared.base.binary = binary

if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--source",type=Path,required=True)
    cli.add_argument("--files",type=Path,required=True)
    a = cli.parse_args()
    sys.stdout.buffer.write(receipt(a.source,digest((a.files/"source.sha256").read_bytes()),
                                    digest((a.files/"release.patch").read_bytes())))
