"""Record the four-row kernels, row scheduler and check-kquants build."""
from argparse import ArgumentParser
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
PATH = Path("results/desktop/avx512/q4-decode/four")
FOUR = next(root/PATH for root in HERE.parents if (root/PATH/"collect.py").is_file())
PRIOR = {
    "collect.py":"da9a33b79c80801eae8a8349107ac40185376c4e6059ef126fb4dc52c6c0822d",
    "build.py":"8bc0d37808fa454a611673f05e0e4349be398cc91ce22568fc60addf92c6b64e",
    "gemv.py":"4e005ea117209f46f29170633fe3542a8218379d6c272fd3a5822f04f801411b",
    "native.py":"5189b3258102201c76a8c1254f9f2338d843d0fa91388e36af9a6ea436d19684",
    "build.json":"4a7d213e972974545e92383e6cada5dd3e02483d20c5c35f096c7c4de2ab7cc3",
    "source.sha256":"7ccb88f05722cf82fd17602e11dc2445716b992b7de8ac3af87718628c064f93",
}


def previous():
    # Load a private copy of the published helpers so this study can reuse
    # the build checks and append-only writer without changing their files.
    for k,h in PRIOR.items():
        if sha256((FOUR/k).read_bytes()).hexdigest()!=h:
            raise ValueError("Changed four-row input "+k)
    spec = spec_from_file_location("fixed_rows", FOUR/"collect.py")
    mod = module_from_spec(spec)
    with patch.dict(sys.modules), patch.object(sys,"path",[str(FOUR),*sys.path]):
        for name in ("build","native","gemv"):
            sys.modules.pop(name,None)
        spec.loader.exec_module(mod)
        for helper in (mod.build,mod.native,mod.gemv):
            if Path(helper.__file__).resolve().parent!=FOUR:
                raise ValueError("Unexpected four-row helper")
    return mod


four = previous()
digest, need, encode = four.digest, four.need, four.build.encode
old = json.loads((FOUR/"build.json").read_bytes())
# Both the dispatcher and the executor consume the tile interface.
for unit in ("src/desktop/dispatch.cpp","src/desktop/matrix.cpp"):
    four.build.UNITS[unit].append("src/desktop/tiles.hpp")
base_receipt = four.build.receipt


def changed(raw):
    data = json.loads(raw)
    for k in ("server","checker"):
        need(data[k]!=old[k],"Previous build still in use for "+k)
    for k in ("src/desktop/dispatch.cpp","src/desktop/matrix.cpp","tests/kquants.cpp"):
        need(data["units"][k]["object"]!=old["units"][k]["object"],"Stale object "+k)


def receipt(source, code, delta):
    for name in ("check-kquants","llama-server"):
        need(b"llmcpu Q4_K x4 row queue AVX-512 VNNI" in (source/"build/linux/bin"/name).read_bytes(),
             "Missing queue marker in "+name)
    raw = base_receipt(source,code,delta)
    changed(raw)
    return raw


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--source",type=Path,required=True)
    cli.add_argument("--files",type=Path,required=True)
    args = cli.parse_args()
    sys.stdout.buffer.write(receipt(args.source,digest((args.files/"source.sha256").read_bytes()),
                                    digest((args.files/"release.patch").read_bytes())))
