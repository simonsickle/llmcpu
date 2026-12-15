"""Check the same UTF-8 --raw queue on fresh one, four and eight-slot CPU servers."""
import argparse
import fcntl
from hashlib import file_digest
import os
from pathlib import Path
import signal
import subprocess
import sys

import verify as v
from verify import need


def source_files(meta):
    return {**v.SOURCE["files"],**(v.SOURCE["guarded"] if meta["guarded"] else {})}


def snapshot(root,binary,meta):
    need(sorted(os.sched_getaffinity(0))==v.CPUS,"Run on CPUs 0,2,4")
    paths={k:root/k for k in source_files(meta)}
    paths.update({k:v.HERE/k for k in (*meta["drivers"],"source.json")})
    # local.py resolves these aliases relative to its own real location.
    base=paths["scripts/local.py"].resolve(strict=True).parents[1]
    server=base/"build/desktop/bin/llama-server"
    if not server.is_file():
        server=base/"build/linux/bin/llama-server"
    need(binary.samefile(server) and server.is_file() and os.access(server,os.X_OK),"Wrong executable")
    files={p.resolve(strict=True) for folder in (base/"models",Path.home()/".lmstudio/models")
           for p in folder.rglob(meta["model"]) if p.is_file()}
    need(len(files)==1,"Need exactly one local "+meta["model"])
    model=files.pop()
    need(model.name==meta["model"] and model.stat().st_size==meta["model_bytes"],"Wrong model")
    paths.update(server=server,model=model)

    def stamp(p):
        s=p.stat()
        return p.resolve(strict=True),s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns

    return {k:stamp(p) for k,p in paths.items()}


def preflight(files,meta,locked):
    checks={**source_files(meta),**meta["drivers"],"source.json":meta["source_sha256"],"server":meta["server_sha256"]}
    for k,h in checks.items():
        with files[k][0].open("rb") as f:
            need(file_digest(f,"sha256").hexdigest()==h,"Unexpected SHA-256 for "+k)
    need(file_digest(locked,"sha256").hexdigest()==meta["model_sha256"],"Unexpected model SHA-256")


def command(root,env,data,argv):
    with subprocess.Popen([sys.executable,*argv],cwd=root,env=env,stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True) as p:
        try:
            out,err=p.communicate(data,timeout=600)
        except BaseException:
            if p.returncode is None:
                try:
                    os.killpg(p.pid,signal.SIGKILL)
                except ProcessLookupError:
                    pass
            raise
    need(p.returncode==0 and not err,f"Command exit {p.returncode}. {err[-1500:].decode(errors='replace')}")
    return out


def run(args):
    need(sys.platform=="linux" and sys.version_info>=(3,11),"Use Linux Python 3.11+")
    meta=v.metadata(args.model,args.server_sha,args.guarded)
    data,_=v.inputs()
    root=args.repo.resolve(strict=True)
    env={k:t for k,t in os.environ.items() if not k.startswith(("PYTHON","LLMCPU_","LLAMA_","GGML_","OMP_"))}
    env.update(meta["env"])
    files=snapshot(root,args.binary,meta)
    first=None
    commands=[]
    with files["model"][0].open("rb") as locked:
        fcntl.flock(locked,fcntl.LOCK_EX|fcntl.LOCK_NB)
        preflight(files,meta,locked)
        for n in v.SLOTS:
            need(snapshot(root,args.binary,meta)==files,"File identity changed before launch")
            raw=command(root,env,data,v.argv(args.model,n))
            need(snapshot(root,args.binary,meta)==files,"File identity changed during launch")
            rows=v.parse_stdout(raw)
            if first is None:
                first=raw
            need(raw==first,"Command bytes differ from solo")
            commands.append(v.capture(args.model,n,raw))
            print(v.line(commands[-1]),flush=True)
    report=dict(meta=meta,answers=rows,commands=commands,summary=v.answers(rows)[1])
    body=v.encoded(report)
    v.verify(body,args.server_sha,args.guarded)
    if args.reference:
        v.compare(report,v.verify(args.reference.read_bytes()))
    return body


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",choices=v.MODELS)
    p.add_argument("--repo",type=Path,default=Path("."))
    p.add_argument("--binary",type=Path,required=True)
    p.add_argument("--server-sha",default=v.SERVER,help="Pin a later executable for a repeat")
    p.add_argument("--guarded",action="store_true",help="Require the optional selector guard on top of the original sources")
    p.add_argument("--reference",type=Path,help="Require a byte match to the original report for this model")
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    need(args.out.parent.is_dir() and not args.out.exists(),"Use a new output path")
    body=run(args)
    with args.out.open("xb") as f:
        f.write(body)
    print("Verified",args.out.name,v.digest(body),flush=True)
