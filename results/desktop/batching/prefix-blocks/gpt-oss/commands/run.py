"""Compare complete GPT-OSS batch_prompts.py processes on the same JSON Lines input."""
import argparse
import fcntl
from hashlib import file_digest
import os
from pathlib import Path
import sys

import stream
import validate as v
from validate import need


def snapshot(root,meta,proof):
    need(sorted(os.sched_getaffinity(0))==v.CPUS,"Use taskset -c 0,2,4")
    paths={name:root/name for name in meta["scripts"]}
    paths.update({name:v.HERE/name for name in meta["drivers"]})
    paths.update({name:v.SUITE/name for name in meta["fixture_sha256"]})
    paths["staff"]=root/v.a.FIXTURE
    # Match the alias and the bundled CPU executable lookup in local.py.
    base=paths["scripts/local.py"].resolve(strict=True).parents[1]
    models={p.resolve(strict=True) for d in (base/"models",Path.home()/".lmstudio/models")
            for p in d.rglob(meta["model_file"]) if p.is_file()}
    need(len(models)==1,"Need exactly one local "+meta["model_file"])
    model=models.pop()
    need(model.name==meta["model_file"] and model.stat().st_size==meta["model_bytes"],"Wrong model or size")
    server=base/"build/desktop/bin/llama-server"
    if not server.is_file():
        server=base/"build/linux/bin/llama-server"
    need(server.is_file() and os.access(server,os.X_OK),"No bundled CPU server")
    paths.update(server=server,model=model)
    if proof:
        paths["proof"]=proof

    def stamp(p):
        s=p.stat()
        return p.resolve(strict=True),s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns

    return {k:stamp(p) for k,p in paths.items()}


def check_files(initial,meta,locked):
    hashes={**meta["scripts"],**meta["drivers"],**meta["fixture_sha256"],
            "server":meta["server_sha256"],"staff":meta["staff_sha256"]}
    if meta["evidence"]:
        hashes["proof"]=meta["evidence"]["sha256"]
    for key,expected in hashes.items():
        need(v.digest(initial[key][0].read_bytes())==expected,"Changed "+key)
    need(file_digest(locked,"sha256").hexdigest()==meta["model_sha256"],"Wrong model SHA-256")


def run(args):
    need(sys.platform=="linux" and sys.version_info>=(3,11),"Use Linux Python 3.11+")
    root=args.repo.resolve(strict=True)
    staff=root/v.a.FIXTURE
    meta=v.metadata(args.case,args.pairs,args.server_sha,args.proof,staff)
    data=v.payload(args.case,staff)
    env={k:t for k,t in os.environ.items() if not k.startswith(("PYTHON","LLMCPU_","GGML_","LLAMA_","OMP_"))}
    env.update(meta["env"])
    initial=snapshot(root,meta,args.proof)
    records=[]
    baseline=None
    with initial["model"][0].open("rb") as locked:
        fcntl.flock(locked,fcntl.LOCK_EX|fcntl.LOCK_NB)
        check_files(initial,meta,locked)
        for i,pair in enumerate(v.order(meta["pairs"]),1):
            for arm in pair:
                need(snapshot(root,meta,args.proof)==initial,"File change before command")
                cmd=[sys.executable,*v.argv(meta,arm)]
                raw,total,arrivals=stream.execute(cmd,root,env,data,not meta["pairs"])
                need(snapshot(root,meta,args.proof)==initial,"File change during command")
                rows=v.parse(raw,meta)
                if baseline is None:
                    baseline=raw
                need(raw==baseline,"Different command stdout")
                records.append(v.launch(meta,arm,i,raw,total,arrivals))
                print(v.line(records[-1]),flush=True)
    doc=dict(meta=meta,answers=rows,launches=records,summary=v.summary(meta,rows,records))
    raw=v.encode(doc)
    v.verify(v.a.parse(raw),args.proof,args.server_sha,staff)
    return raw


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("case",choices=v.SCENARIOS)
    p.add_argument("--repo",type=Path,default=Path("."))
    p.add_argument("--pairs",type=int,choices=(0,4,8),default=0,help="Default is one untimed pair")
    p.add_argument("--proof",type=Path,help="Passing integrated score report, required for timing")
    p.add_argument("--server-sha",default=v.SERVER,help="Override for untimed repeats on a rebuilt CPU server")
    p.add_argument("--out",required=True,type=Path)
    args=p.parse_args()
    need(args.out.parent.is_dir() and not args.out.exists(),"Choose a new output file in an existing directory")
    raw=run(args)
    with args.out.open("xb") as f:
        f.write(raw)
    print("Verified",args.out.name,v.digest(raw),flush=True)


if __name__=="__main__":
    main()
