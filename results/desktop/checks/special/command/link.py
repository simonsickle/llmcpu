"""Check that the chat build uses the vocabulary object from the checker study."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess as sp
import sys


SPECIAL = Path("results/desktop/checks/special")
ROOT = next(p for p in Path(__file__).resolve().parents if (p/"results/desktop/checks/pieces").is_dir())
PARENT = ROOT/SPECIAL
SOURCE = "150877d1cbf0bb9f0e5e87320f3840d771936f9f4597c582092c1d71d284626a"
LIB = "llama/src/libllama.a"
PROGRAMS = {"checker":"bin/check-desktop-logits","server":"bin/llama-server"}


def digest(data):
    return sha256(data).hexdigest()


def encode(obj):
    return (json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()


def record(server, source=None):
    build = (PARENT/"build.json").read_bytes()
    info = json.loads(build)
    if digest((PARENT/"source.sha256").read_bytes())!=SOURCE or info["source"]!=SOURCE:
        raise ValueError("Different vocabulary sources")
    member, = re.findall(r" -o ([^ ]+\.o) ",info["command"])
    result = dict(source=SOURCE,build=digest(build),checker=info["checker"],server=server,
                  library=LIB,member=member,object=info["object"])
    if source is not None:
        tree = source/"build/linux"

        def inputs(name):
            text = sp.check_output(["ninja","-t","query",name],cwd=tree,text=True)
            return [s.strip().removeprefix("| ") for s in text.split("  outputs:")[0].splitlines()]

        for key,path in PROGRAMS.items():
            data = (tree/path).read_bytes()
            if (LIB not in inputs(path) or digest(data)!=result[key] or not data.startswith(b"\x7fELF") or
                    any(s not in data for s in (b"llmcpu indexed BPE specials",b"LLMCPU_SPECIAL_INDEX"))):
                raise ValueError("Unlinked or changed "+path)
        blob = sp.check_output(["ar","p",LIB,Path(member).name],cwd=tree)
        if (member not in inputs(LIB) or blob!=(tree/member).read_bytes() or digest(blob)!=info["object"]):
            raise ValueError("Different static vocabulary member")
    return encode(result)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--source",type=Path,required=True)
    cli.add_argument("--server-sha",required=True)
    a = cli.parse_args()
    sys.stdout.buffer.write(record(a.server_sha,a.source))
