"""Use the four-row comparison's build checker with the prefill objects and marker."""
from argparse import ArgumentParser
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
REF = Path("results/desktop/avx512/q4-decode/four")
FOUR = next(root/REF for root in HERE.parents if (root/REF/"collect.py").is_file())
MARKER = b"llmcpu Q4_K dense 16x8 AVX-512 VNNI"
UNITS = {"src/desktop/fold4.cpp":["src/desktop/rows.h","src/desktop/tiles.hpp"],
         "src/desktop/dispatch.cpp":["src/desktop/rows.h"],
         "src/desktop/kquants_vl.S":["src/desktop/fold4_512.inc"],
         "tests/kquants.cpp":["tests/fold4.inc"]}


def helpers():
    expected = {name:h for h,name in (line.split("  ",1) for line in (FOUR/"SHA256SUMS").read_text().splitlines())}
    files = ("build.py","collect.py","gemv.py","native.py","launch.sha256")
    found = {name:sha256((FOUR/name).read_bytes()).hexdigest() for name in files}
    if not found.items()<=expected.items():
        raise ValueError("Changed four-row checker")
    return found


def previous():
    helpers()
    spec = spec_from_file_location("prompt_archive", FOUR/"collect.py")
    module = module_from_spec(spec)
    with patch.dict(sys.modules), patch.object(sys,"path",[str(FOUR),*sys.path]):
        for name in ("build","native","gemv"):
            sys.modules.pop(name,None)
        spec.loader.exec_module(module)
        for helper in (module.build,module.native,module.gemv):
            if Path(helper.__file__).resolve().parent!=FOUR:
                raise ValueError("Unexpected dependency")
    return module


four = previous()
need, digest, encode = four.need, four.digest, four.build.encode


def binary(path):
    body = path.read_bytes()
    need(body.startswith(b"\x7fELF") and MARKER in body, "Missing 16×8 executable "+str(path))
    return digest(body)


def receipt(source, code, delta):
    with patch.multiple(four.build, UNITS=UNITS, binary=binary):
        info = json.loads(four.build.receipt(source,code,delta))
    return encode(info | dict(helpers=helpers()))


def check(raw, server, source, delta):
    info = json.loads(raw)
    need(raw==encode(info) and info.pop("helpers")==helpers(), "Changed checker or encoding")
    with patch.object(four.build,"UNITS",UNITS):
        four.check_build(encode(info),server,source,delta)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--source",type=Path,required=True)
    cli.add_argument("--files",type=Path,required=True)
    opt = cli.parse_args()
    sys.stdout.buffer.write(receipt(opt.source,digest((opt.files/"source.sha256").read_bytes()),
                                    digest((opt.files/"release.patch").read_bytes())))
