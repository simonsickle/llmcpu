"""Recheck a freshly built production server against the historical HTTP proofs."""
import argparse
from contextlib import redirect_stdout
from importlib.util import module_from_spec, spec_from_file_location
from io import StringIO
from pathlib import Path
import subprocess

import archive as a
import buildproof
import protocol as p
from protocol import HERE,digest,eq,need
from serve import show

LAUNCHERS=("scripts/local.py","scripts/batch_prompts.py")


from buildproof import KERNEL, ORIGINAL, BRANCH, kernel_form


def state(meta,repo,binary,revision):
    def git(*args):
        return subprocess.check_output(["git",*args])
    commit=git("rev-parse","--verify",revision+"^{commit}").decode().strip()
    launchers={k:p.sha(git("show",commit+":"+k)) for k in LAUNCHERS}
    for key,h in launchers.items():
        need(digest(repo/key)==h,"Launcher differs from committed revision "+key)
    inputs=p.source(repo)
    data=(repo/KERNEL).read_bytes()
    kernel=kernel_form(meta,data)
    eq(inputs,meta["sources"]|{"scripts/local.py":launchers["scripts/local.py"],KERNEL:p.sha(data)},
       "Different native or helper source")
    unit=repo/"tests/paired_attention.inc"
    guard=digest(unit) if unit.exists() else None
    if guard:
        need(guard==buildproof.check_unit(),"Different integrated attention fixture")
    return dict(launch_commit=commit,launchers=launchers,kernel=kernel,guard=guard,sources=inputs,
                server_sha256=digest(binary))


def files(stamp):
    # Only the launcher digest may change in the copied measurement protocol.
    raw=(HERE/"protocol.py").read_bytes()
    old=p.PINS["scripts/local.py"].encode()
    new=stamp["launchers"]["scripts/local.py"].encode()
    need(raw.count(old)==1,"Expected one original launcher pin")
    return {"driver/serve.py":(HERE/"serve.py").read_bytes(),"driver/protocol.py":raw.replace(old,new),
            "results/desktop/document-alignment/staff.csv":p.STAFF.read_bytes(),
            "server.sha256":(stamp["server_sha256"]+"  llama-server\n").encode(),
            "runtime.json":a.encode(stamp)}


def prepare(work,stamp):
    work.mkdir()
    for name,data in files(stamp).items():
        target=work/name
        target.parent.mkdir(parents=True,exist_ok=True)
        with target.open("xb") as f:
            f.write(data)


def load_protocol(work,stamp):
    for name,data in files(stamp).items():
        need((work/name).read_bytes()==data,"Changed local input "+name)
    spec=spec_from_file_location("rebuilt_kv",work/"driver/protocol.py")
    fresh=module_from_spec(spec)
    spec.loader.exec_module(fresh)
    return fresh


def compare(meta,index,stamp,fresh,raw,log):
    doc=fresh.verify(p.read(raw))
    cfg=doc["settings"]
    need(cfg["kind"]=="check","Require a full score run")
    name="check-"+cfg["weights"]+("-avx2" if cfg["avx2"] else "")
    need(name in index,"Missing archived setting "+name)
    prior=a.capture(meta,index,name)
    need(doc["server_sha256"]==stamp["server_sha256"] and doc["sources"]==stamp["sources"],
         "Wrong rebuilt binary or source")
    for key in ("settings","bank","summary"):
        eq(doc[key],prior[key],"Changed "+key)
    for row,other in zip(doc["rows"],prior["rows"],strict=True):
        for key in ("case","input_sha256","tokens","text"):
            eq(row[key],other[key],"Changed "+key)
    console=StringIO()
    with redirect_stdout(console):
        show(doc,raw)
    need(console.getvalue().encode()==log,"Changed rebuilt console")
    return name,p.sha(raw),index[name]["json"]["sha256"]


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","verify"))
    parser.add_argument("--repo",type=Path,default=Path.cwd(),help="Source matching the new executable")
    parser.add_argument("--revision",help="Committed launcher revision in the current Git checkout")
    parser.add_argument("--binary",type=Path,required=True,help="New llama-server")
    parser.add_argument("--work",type=Path,required=True)
    parser.add_argument("--reports",nargs="+",type=Path)
    args=parser.parse_args()
    meta=buildproof.check()
    if args.action=="prepare":
        need(not args.reports,"Reports belong to verify")
        stamp=state(meta,args.repo,args.binary,args.revision or "HEAD")
        prepare(args.work,stamp)
        print("Prepared server",stamp["server_sha256"],"with launchers from",stamp["launch_commit"])
    else:
        need(args.reports,"Supply --reports with capture JSON paths")
        saved=p.read((args.work/"runtime.json").read_bytes())
        stamp=state(meta,args.repo,args.binary,args.revision or saved["launch_commit"])
        fresh=load_protocol(args.work,stamp)
        index=p.read(a.INDEX.read_bytes())
        for path in args.reports:
            result=compare(meta,index,stamp,fresh,path.read_bytes(),path.with_suffix(".log").read_bytes())
            print("MATCH",*result)
