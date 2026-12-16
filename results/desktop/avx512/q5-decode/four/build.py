"""Check the Q5_K kernel dependencies and record both linked programs."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import sys
from types import ModuleType


def prior(name,expected):
    rel = Path("results/desktop/avx512/q4-decode/four")/name
    path = next(d/rel for d in Path(__file__).resolve().parents if (d/rel).is_file())
    raw = path.read_bytes()
    if sha256(raw).hexdigest()!=expected:
        raise ValueError("Different build or replay helper "+name)
    mod = ModuleType("q4_"+path.stem)
    mod.__file__ = str(path)
    exec(compile(raw,str(path),"exec"),mod.__dict__)
    return mod


base = prior("build.py","8bc0d37808fa454a611673f05e0e4349be398cc91ce22568fc60addf92c6b64e")
encode,digest,receipt = base.encode,base.digest,base.receipt
OPTIONS,GENERATED,UNITS = base.OPTIONS,base.GENERATED,base.UNITS
UNITS["src/desktop/dispatch.cpp"].append("src/desktop/q5raw.inc")
UNITS["src/desktop/kquants_vl.S"].extend(["src/desktop/q4raw_512.inc","src/desktop/q5four_512.inc"])


def binary(path):
    raw = path.read_bytes()
    if not raw.startswith(b"\x7fELF") or any(s not in raw for s in (
            b"llmcpu Q5_K dense x4 AVX-512 VNNI",b"LLMCPU_Q5_GEMV4",
            b"llmcpu_q5raw4_512_split",b"llmcpu_q5raw4_512_fma")):
        raise ValueError("Missing Q5_K x4 code in "+str(path))
    return digest(raw)


base.binary = binary

if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--source",type=Path,required=True)
    cli.add_argument("--files",type=Path,required=True)
    args = cli.parse_args()
    sys.stdout.buffer.write(receipt(args.source,digest((args.files/"source.sha256").read_bytes()),
                                    digest((args.files/"release.patch").read_bytes())))
