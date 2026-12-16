"""Verify a Python-only change against the four-input Q4_K server and checker."""
from argparse import ArgumentParser
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from types import ModuleType

HERE = Path(__file__).resolve().parent
STUDY = Path("results/desktop/avx512/q4-decode/four-inputs/serve")
ROOT = next(p for p in HERE.parents if (p/STUDY/"build.py").is_file())
BASE = "072541b57395f39893b74ea3e9e9c7e4b1235144b30648e121fed87805d4e085"
PARENT = "3df0e6b2d493db3ffeb042dab95f54d8566420a84a69aab2a13ec23aa0ca0a77"

# The original verifier checks all three kernel families in the objects,
# the Linux server and the checker, including resolved table references.
quad = ModuleType("four_input_build")
quad.__file__ = str(ROOT/STUDY/"build.py")
body = Path(quad.__file__).read_bytes()
if sha256(body).hexdigest()!="36e374b5be9addb77fe5c0fb0b2e2820e004726353aec196680160090466b261":
    raise ValueError("Changed four-input build verifier")
exec(compile(body,quad.__file__,"exec"),quad.__dict__)
pinned,need,digest,encode = quad.pinned,quad.need,quad.digest,quad.encode
manifest,ledger,SERVER = quad.manifest,quad.ledger,quad.SERVER
parent = manifest(quad.locked(ROOT/STUDY/"source.sha256",PARENT))
BEFORE = {k:parent[k] for k in ("scripts/batch_prompts.py","scripts/local.py","tests/test_batch_prompts.py")}
original = quad.locked(ROOT/STUDY/"build.json","b53d4df71a3f93651cb02586ab7602a6e703deee0ce29780994c5360a71816d5")
previous = json.loads(original)
quad.check_build(original,parent|{SERVER:previous["server"]},PARENT,previous["patch"])


def check_sources(files,source):
    code = {k:h for k,h in files.items() if not k.startswith(("driver/","build/"))}
    need(code.keys()==parent.keys() and code|BEFORE==parent and digest(ledger(code))==source and
         all(code[k]!=h and re.fullmatch("[0-9a-f]{64}",code[k]) for k,h in BEFORE.items()),
         "Expected exactly three client and test changes")


def check_build(raw,files,source,delta):
    check_sources(files,source)
    data = json.loads(raw)
    need(encode(data)==raw and data.get("source")==source and data.get("patch")==delta and
         re.fullmatch("[0-9a-f]{64}",delta),"Changed deployment or patch")
    # Only the deployment identifiers differ from a receipt of the same
    # binary on the preceding native tree. Verify all other fields there.
    native = encode(data|{"source":PARENT,"patch":previous["patch"]})
    quad.check_build(native,parent|{SERVER:files[SERVER]},PARENT,previous["patch"])
    if files[SERVER]==previous["server"]:
        need(native==original,"Changed original build evidence")


def receipt(source,code,delta):
    root = source.resolve(strict=True)
    folder = (root/"build/linux").resolve(strict=True)
    compiled = folder.parent.parent
    need(folder==compiled/"build/linux","Unexpected build directory")
    # A new reproduction can compile in place. The recorded measurements
    # reuse an existing build via a symlink, so verify that entire source
    # tree too and require the exact previously measured linked programs.
    shared = compiled!=root
    if shared:
        need(all(digest((compiled/k).read_bytes())==h for k,h in parent.items()),
             "Shared build inputs changed")
    files = {k:digest((root/k).read_bytes()) for k in parent}
    check_sources(files,code)
    files[SERVER] = digest((root/SERVER).read_bytes())
    if shared:
        need(files[SERVER]==previous["server"],"Different shared server")
    raw = quad.receipt(compiled,code,delta)
    check_build(raw,files,code,delta)
    return raw


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True,help="Source with Linux Release build")
    parser.add_argument("--files",type=Path,required=True,help="Directory with source.sha256 and release.patch[.gz]")
    args = parser.parse_args()
    raw = (args.files/"source.sha256").read_bytes()
    code = digest(raw)
    check_sources(manifest(raw),code)
    patch = args.files/"release.patch"
    delta = digest(patch.read_bytes() if patch.is_file() else gzip.decompress(patch.with_suffix(".patch.gz").read_bytes()))
    sys.stdout.buffer.write(receipt(args.source,code,delta))
