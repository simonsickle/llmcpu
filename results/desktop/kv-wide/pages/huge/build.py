"""Bind the Linux huge-page hint to both memory object and CPU server."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import sys
from types import ModuleType

PARENT = Path("results/desktop/kv-wide/pages/build.py")
original = next(p/PARENT for p in Path(__file__).resolve().parents if (p/PARENT).is_file())
code = original.read_bytes()
if sha256(code).hexdigest()!="3aa1199d0c79130cc055a957391f69da44ce2098868a065a78591e3681f8c950":
    raise ValueError("KV build verifier changed")
pages = ModuleType("page_build")
pages.__file__ = str(original)
exec(compile(code,pages.__file__,"exec"),pages.__dict__)
pages.MARKERS += ("LLMCPU_KV_HUGE",)
OPTIONS,HEADERS = pages.OPTIONS,pages.HEADERS
digest,encode,receipt = pages.digest,pages.encode,pages.receipt


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--source",type=Path,required=True)
    cli.add_argument("--files",type=Path,required=True)
    args = cli.parse_args()
    sys.stdout.buffer.write(receipt(args.source,digest((args.files/"source.sha256").read_bytes()),
                                    digest((args.files/"release.patch").read_bytes())))
