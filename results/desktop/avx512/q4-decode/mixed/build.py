"""Check the original four-row build inputs and the extra Q6_K translation unit."""
from argparse import ArgumentParser
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
PARENT = Path("results/desktop/avx512/q4-decode/four")
FOUR = next(root/PARENT for root in HERE.parents if (root/PARENT/"collect.py").is_file())
EXTRA = {"build/linux/desktop-matmul.c":["src/desktop/rows.h","src/desktop/matrix.inc"]}
HELPERS = ("build.py","collect.py","patch.py","kernel.inc","native.py","check.cpp","gemv.py",
           "base.txt","parent.sha256","source.sha256","after.sha256","launch.sha256","release.patch.gz")


def previous():
    # The two studies have identically named helpers. Keep the earlier
    # imports private, so they cannot replace this study's live driver.
    spec = spec_from_file_location("q4_study", FOUR/"collect.py")
    study = module_from_spec(spec)
    with patch.dict(sys.modules), patch.object(sys,"path",[str(FOUR),*sys.path]):
        for name in ("build","native","gemv"):
            sys.modules.pop(name,None)
        spec.loader.exec_module(study)
        for helper in (study.build,study.native,study.gemv):
            if Path(helper.__file__).resolve().parent!=FOUR:
                raise ValueError("Wrong four-row helper")
    return study


four = previous()
encode = four.build.encode
digest = four.digest
need = four.need


def helpers():
    sums = {k:h for h,k in (s.split("  ",1) for s in (FOUR/"SHA256SUMS").read_text().splitlines())}
    checked = {k:digest((FOUR/k).read_bytes()) for k in HELPERS}
    need(checked.items()<=sums.items(), "Changed four-row helper or build inputs")
    return checked


def check(raw, server, source, delta):
    info = json.loads(raw)
    need(raw==encode(info) and info.pop("four")==helpers(), "Wrong previous build or tools")
    with patch.dict(four.build.UNITS,EXTRA):
        four.check_build(encode(info),server,source,delta)
    need(len({u["object"] for u in info["units"].values()})==5 and
         "desktop-matmul.c" in info["generated"], "Missing combined object or generated source")


def receipt(source, code, delta):
    root = source.resolve()
    tree = root/"build/linux"
    for name in ("check-kquants","llama-server"):
        need(b"llmcpu Q6_K dense strip AVX-512 VNNI" in (tree/"bin"/name).read_bytes(),
             "Missing Q6_K strip marker in "+name)
    need((tree/"desktop-matmul.c").read_text().count("llmcpu_q6_gemv(")==1, "Missing Q6_K call")
    with patch.dict(four.build.UNITS,EXTRA):
        info = json.loads(four.build.receipt(root,code,delta))
    return encode(info | {"four":helpers()})


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--source",type=Path,required=True)
    cli.add_argument("--files",type=Path,required=True)
    args = cli.parse_args()
    sys.stdout.buffer.write(receipt(args.source,digest((args.files/"source.sha256").read_bytes()),
                                    digest((args.files/"release.patch").read_bytes())))
