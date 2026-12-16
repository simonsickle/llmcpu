"""Verify the special-token index in the compiled vocabulary and checker."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import sys
from types import ModuleType

PIECES = Path("results/desktop/checks/pieces")
REF = next(p/PIECES for p in Path(__file__).resolve().parents if (p/PIECES/"build.py").is_file())


def helper(file,expected):
    path = REF/file
    raw = path.read_bytes()
    if sha256(raw).hexdigest()!=expected:
        raise ValueError("Changed vocabulary helper "+file)
    module = ModuleType("vocabulary_"+path.stem)
    module.__file__ = str(path)
    exec(compile(raw,module.__file__,"exec"),module.__dict__)
    return module


pieces = helper("build.py","4f603fd2170c6726bb89aadb352ad3692767e1867e54e88a77f4923408e598e8")
pieces.MARKS = ("llmcpu indexed BPE specials","llmcpu parallel BPE vocabulary","LLMCPU_SPECIAL_INDEX")
OPTIONS,HEADER = pieces.OPTIONS,pieces.HEADER
digest,encode,receipt = pieces.digest,pieces.encode,pieces.receipt


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--source",type=Path,required=True)
    cli.add_argument("--files",type=Path,required=True)
    args = cli.parse_args()
    sys.stdout.buffer.write(receipt(args.source,digest((args.files/"source.sha256").read_bytes()),
                                    digest((args.files/"release.patch").read_bytes())))
