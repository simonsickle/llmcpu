"""Check the prompt operator in a Linux server with native, Microsoft ABI or restricted functions."""
from argparse import ArgumentParser
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p/"results/desktop/kv-wide/server/protocol.py").is_file())
SOURCE = ROOT/"results/desktop/avx512/prompt-attention/mask/rows/serve"
if not (SOURCE/"rows.py").is_file():
    SOURCE = ROOT/"local-runs/slot98/rows-live"
ROWS_PIN = "b1552a579cb0d2dd2ed04e2d25efdf4902a1f675c1e3015397b9fbeb4eeb48b6"
PINS = {
    "src/desktop/CMakeLists.txt":"f4e57e8bb8dce8117a6d82a9158153c8e86c4e29d1cba8f0389f3c9b1cbe13cc",
    "src/desktop/fa512.inc":"78337a6ffa6bf03b0a1543fc63bfb6c21a82c1a3b7bcf5194f4203e1581a72b7",
    "src/desktop/fa512_external.cpp":"5c4ec5eff18deefa532216779c567e436b8408c4c7e8e69f13815d9645deff34",
    "src/desktop/fa512_external.h":"0ceb4aff6cb869c8ce46963bf686622ee060b4b19beb59232e7ce3a42ab257ee",
    "src/desktop/fa512_math.inc":"f367473fc7cba0dcf4d3c2d2d5023a8d7b4e9db0ea6f918fde5d0bee02dc0906",
}
SERVERS = {
    "normal":"b540e75fbe0e3e170d625d1eec20d63ae233b5bca0d726e43b59fda3344829eb",
    "external":"c6394431cd16b2bb72e0f62bb122654c19d25d613792072c4d7de9f373c6fa5d",
    "restricted":"e85dbf6bf6823c880808087304a42141bd311402ee0782e213dc2549e38850cf",
}


def parent(name,pin):
    path = SOURCE/(name+".py")
    raw = path.read_bytes()
    if sha256(raw).hexdigest()!=pin:
        raise ValueError("Changed row-bound helper "+name)
    mod = ModuleType("prior_"+name)
    mod.__file__ = str(path)
    exec(compile(raw,str(path),"exec"),mod.__dict__)
    return mod


rows = parent("rows",ROWS_PIN)
need,show = rows.need,rows.show


def read_pins(path):
    pins = rows.base.manifest(path.read_bytes())
    need(pins==PINS,"Different prompt source inputs")
    return pins


@contextmanager
def driver(pins):
    need(pins==PINS,"Unexpected source manifest")
    # These five files replace the two changed files in the prior protocol.
    with patch.object(rows.base,"CHANGED",set(pins)), rows.driver(pins) as (p,serve,bank,anchors):
        tools,start = p.tools,serve.start
        p.tools = lambda: tools() | {"windows.py":p.digest(Path(__file__))}
        def launch(stack,rr,args,cfg,arm,receipt):
            # The three links share one source tree. Resolve the selected binary
            # without changing the CPU launcher's bundled-server options. The
            # original observer checks the child path, flags and environment.
            resolve = rr.local.runtime
            def runtime(backend,server,env):
                need(backend=="cpu" and server is None,"Wrong launch route")
                return resolve(backend,args.binary,env)
            with patch.object(rr.local,"runtime",runtime):
                return start(stack,rr,args,cfg,arm,receipt)
        serve.start = launch
        yield p,serve,bank,anchors


def check(p,doc,server_sha,anchors):
    need(server_sha in SERVERS.values(),"Unknown server")
    rows.verify(p,doc,server_sha,"check",anchors,avx2=server_sha==SERVERS["restricted"])


def verify(doc,pins,server_sha):
    with driver(pins) as (p,_,_,anchors):
        check(p,doc,server_sha,anchors)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("check","audit"))
    cli.add_argument("--variant",choices=SERVERS,required=True)
    cli.add_argument("--pins",type=Path,default=HERE.parent/"after.sha256")
    cli.add_argument("--repo",type=Path)
    cli.add_argument("--binary",type=Path)
    cli.add_argument("--out",type=Path,required=True)
    args = cli.parse_args()
    args.server_sha = SERVERS[args.variant]
    args.weights,args.avx2 = "mapped",args.variant=="restricted"
    with driver(read_pins(args.pins)) as (p,serve,_,anchors):
        if args.action=="check":
            rejected = args.out.with_suffix(".rejected.json")
            need(args.repo and args.binary and args.out.parent.is_dir() and
                 not any(f.exists() or f.is_symlink() for f in (args.out,rejected)),
                 "Supply --repo, --binary and a fresh report path")
            doc = serve.capture(args,None)
            try:
                doc["summary"] = p.evaluate(doc)
                check(p,doc,args.server_sha,anchors)
            except Exception:
                with rejected.open("xb") as f:
                    f.write((json.dumps(doc,indent=2,allow_nan=False)+"\n").encode())
                raise
            raw = (json.dumps(doc,separators=(",",":"),allow_nan=False)+"\n").encode()
        else:
            raw = args.out.read_bytes()
        doc = p.read(raw)
        check(p,doc,args.server_sha,anchors)
        if args.action=="check":
            with args.out.open("xb") as f:
                f.write(raw)
        show(p,doc,raw)


if __name__=="__main__":
    main()
