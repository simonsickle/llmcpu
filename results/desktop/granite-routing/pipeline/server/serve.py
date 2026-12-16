"""Verify or time strict matched Granite CPU server processes with one mapped GGUF."""
import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import protocol as p
from protocol import s, req, need, equal
sys.path.insert(0,str(p.BASE))
import run as base


def fixed(bench,model,tools,cfg,intact):
    runs={}
    n=cfg["threads"]
    for arm in ("upstream",*p.ARMS):
        intact()
        independent=arm=="upstream"
        binary=tools["upstream" if independent else "checker"]
        settings=base.env("upstream" if independent else "prior")
        if not independent:
            settings.update(p.controls(arm,True,server=False))
        records=[]
        evidence=bench.evidence
        def traced(mode,stderr,**kw):
            base.check_log(stderr)
            events=evidence(mode,stderr,**kw)
            markers=[x for x in stderr.decode(errors="replace").splitlines() if x.startswith(s.PREFIX)]
            p.require_trace(markers,p.fixed_markers(n,arm))
            records.extend(markers)
            # The generic checker shortens markers at the ISA suffix. Keep
            # the full ordered layer transcript separately before that step.
            return [x for x in events if not x.startswith(s.PREFIX)]
        with patch.object(bench,"run_environment",return_value=settings),patch.object(bench,"evidence",traced):
            values,events=bench.check_logits(binary,"upstream" if independent else "avx512",model,n,no_repack=True)
        runs[arm]=dict(values=values,events=events,granite=records)
        equal(runs["upstream"]["values"],values,"Fixed scores changed on "+arm)
        print("fixed",arm,values["logits"],"Granite markers",len(records),flush=True)
    p.check_fixed(runs,n,p.history(n))
    return runs


def strict_placement(pid,cfg):
    cores=set()
    for path in (Path("/proc")/str(pid)/"task").iterdir():
        try:
            mask=os.sched_getaffinity(int(path.name))
        except ProcessLookupError:
            continue
        need(mask<=set(cfg["cpus"]),"Worker escaped CPU mask")
        if len(mask)==1:
            cores.update(mask)
    seen=dict(leader=sorted(os.sched_getaffinity(pid)),singletons=sorted(cores))
    equal(seen,p.placement(cfg),f"Strict placement {seen}")
    return seen


def checked_args(cmd,env,binary,model,cfg,arm,proof):
    need(cmd[:3]==[str(binary),"-m",str(model)],"Unexpected executable or model")
    flags=cmd[3:].copy()
    flags[flags.index("--port")+1]="PORT"
    equal(flags,p.flags(cfg),f"Unexpected server arguments {flags}")
    controls={k:v for k,v in env.items() if k.startswith(("LLMCPU_","LLAMA_","GGML_")) and k!="LLAMA_API_KEY"}
    expected=p.controls(arm,proof)
    changes={k for k in set(controls)|set(expected) if controls.get(k)!=expected.get(k)}
    equal(controls,expected,f"Unexpected server controls {sorted(changes)}")
    return dict(args=flags,env=controls)


def launch(rr,slots,api,local,model,binary,cfg,plan,proof):
    _,arm,_=plan
    raw=[]
    launches=[]
    spawn=subprocess.Popen
    batch=local.batch_options
    original=local.running
    evidence=local.trace_evidence

    def environment(a):
        need(a==arm,"Arm changed")
        env=base.env("prior",proof)
        if arm!="default":
            env.update({s.FLAG:"1",p.FLAG:"1" if arm=="pipe" else "0"})
        if proof:
            env[p.DETAIL]="1"
        return env

    def strict(*args,**kw):
        actual=batch(*args,**kw)
        equal(actual,dict(cfg["batch"],strict=False),"Prompt configuration changed")
        return dict(actual,strict=True)

    def checked_spawn(cmd,*args,**kw):
        need(not launches,"Extra subprocess")
        launches.append(checked_args(cmd,kw["env"],binary,model,cfg,arm,proof))
        return spawn(cmd,*args,**kw)

    def checked_log(log):
        base.check_log(log)
        events=evidence(log)
        raw.extend(x for x in events if x.startswith((s.PREFIX,"llmcpu slots ","llmcpu delivered ")))
        # Detect partially logged or unparsed Granite events before dispatch
        # evidence is reduced to a set by generic request checks.
        equal(sum(x.startswith(s.PREFIX) for x in raw),log.count(s.PREFIX.encode()),"Malformed Granite trace")
        return events

    @contextmanager
    def checked(*args,**kw):
        with original(*args,ubatch_size=cfg["ubatch"],extra=("--cpu-strict","1","--no-log-prefix",
                      "--no-log-timestamps"),**kw) as client:
            need(client.ubatch_size==cfg["ubatch"] and len(launches)==1,"Server launch or prompt size")
            yield client
            launches[0]["placement"]=strict_placement(client.pid,cfg)

    # Use the existing local.py setup, text fixtures, SSE streamer and
    # independent delivered-ID checks. Inspect the exact final command too.
    with (patch.object(rr,"environment",environment),patch.object(local,"batch_options",strict),
          patch.object(local,"trace_evidence",checked_log),patch.object(subprocess,"Popen",checked_spawn),
          patch.object(local,"running",checked)):
        trial=rr.launch(api,local,model,binary,cfg,plan)
    trial["launch"]=launches[0]
    requests=trial["requests"]
    if proof:
        scores=trial["scores"]={}
        events=[line for line in raw if not line.startswith(s.PREFIX)]
        for r in requests:
            count=r["predicted_n"]
            args=SimpleNamespace(alias=s.MODEL,steps=count,scores=True)
            row=dict(name=r["case"],ids=r["prompt_ids"],tokens=r["stream_ids"],
                     prompt_n=r["prompt_n"],cache_n=r["cache_n"])
            slots.check_trace(args,"fresh",[row],events[:3*count])
            scores[r["case"]]=row["scores"]
            del events[:3*count]
        need(not events,"Extra server scores")
        trial["trace"]=p.require_trace(raw,p.transcript(cfg["threads"],arm,requests,scores))
    else:
        need(not any(line.startswith("llmcpu slots ") for line in raw),"Score capture during timings")
        trial["trace"]=[x for x in raw if x.startswith(s.PREFIX)]
        p.require_trace(trial["trace"],p.timing_markers(cfg["threads"],arm))
    return trial


def benchmark(args,cfg,files,tools,model,intact,bench,api,local):
    rr=base.module("requests_runner",s.REQUESTS/"run.py")
    prefix=s.DESKTOP/"batching/prefix-blocks"
    sys.path.insert(0,str(prefix))
    slots=base.module("score_checker",prefix/"run.py")
    need(rr.audit is req and slots.WIDTH[s.MODEL]==s.WIDTH and list(bench.CHUNKS)==s.CHUNKS,
         "Unexpected public dependencies")
    scoring=args.phase=="proof"
    prior=()
    doc=dict(kind=args.phase,config=cfg,files=files,trials=[])
    answers,kernels={},{}
    if scoring:
        doc["fixed"]=fixed(bench,model,tools,cfg,intact)
        released=next(t for t in p.history(cfg["threads"])["trials"] if t["arm"]=="prior")
        for row in released["requests"]:
            req.check_request(row,row["case"],answers)
    else:
        prior=p.read(args.proof)
        evidence,doc["proof_sha256"]=prior
        p.verify(evidence,server_sha=args.server_sha)
        need(evidence["kind"]=="proof","A completed score proof is required")
        equal(evidence["files"],files,"Different proof artifacts")
        equal(evidence["config"],cfg,"Different proof CPU or launch settings")
        for t,plan in zip(evidence["trials"],p.schedule(True),strict=True):
            p.check_launch(t,plan,cfg,True,answers,kernels)
    for plan in p.schedule(scoring):
        intact()
        trial=launch(rr,slots,api,local,model,tools["server"],cfg,plan,scoring)
        p.check_launch(trial,plan,cfg,scoring,answers,kernels)
        if scoring:
            equal(trial["scores"],released["scores"],"Score change on "+plan[1])
        doc["trials"].append(trial)
        print(plan[0],plan[1],"verified",*[r["case"] for r in trial["requests"]],flush=True)
    if scoring:
        doc["replay"]={}
        for row in doc["trials"][0]["requests"]:
            if row["case"] in (req.COLD,req.A):
                continue
            intact()
            replay=base.upstream(bench,tools["upstream"],model,True,row)
            doc["replay"][row["case"]]=replay
            print("replay",row["case"],replay["values"]["logits"],"scores",flush=True)
    else:
        doc["summary"]=p.clocks(doc["trials"])
    p.verify(doc,*prior,server_sha=args.server_sha)
    return doc


def run(args):
    repo=args.repo.resolve(strict=True)
    binary=args.binary.resolve(strict=True)
    checker=args.checker or binary.with_name("check-desktop-logits")
    tools=dict(server=binary,checker=checker.resolve(strict=True),upstream=args.upstream.resolve(strict=True))
    paths=p.manifest(repo,tools)
    cfg=p.config(args.workers)
    need(sorted(os.sched_getaffinity(0))==cfg["cpus"],f"Expected taskset CPUs {cfg['cpus']}")
    sys.path.insert(0,str(repo/"scripts"))
    import bench_avx512 as bench
    import bench_desktop as api
    import local
    import weight_cache
    need(Path(base.__file__).resolve()==p.BASE/"run.py","Unexpected helper")
    for m in (local,api,weight_cache,bench):
        equal(str(Path(m.__file__).resolve()),str(repo/"scripts"/(m.__name__+".py")),"Unexpected launcher path")
    model=local.resolve_model(s.MODEL).resolve(strict=True)
    need(weight_cache.shards(model)==[model] and model.stat().st_size==s.SIZE,"Unexpected GGUF layout")
    tracked={model,*paths.values()}
    if args.proof:
        tracked.add(args.proof)
    def stat(path):
        st=path.stat()
        return st.st_dev,st.st_ino,st.st_size,st.st_ctime_ns,st.st_mtime_ns
    with model.open("rb") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        need(os.path.samestat(os.fstat(lock.fileno()),model.stat()),"Model lock")
        start={path:stat(path) for path in tracked}
        def intact():
            need(all(stat(k)==v for k,v in start.items()) and sorted(os.sched_getaffinity(0))==cfg["cpus"],
                 "Input changed or CPU placement changed")
        files={name:p.digest(path) for name,path in paths.items()}
        p.identity(files,args.server_sha)
        if args.checker_sha:
            equal(files["checker"],args.checker_sha,"Checker SHA")
        equal(p.digest(model),s.GGUF,"Model SHA")
        intact()
        with p.workload(cfg):
            doc=benchmark(args,cfg,files,tools,model,intact,bench,api,local)
        intact()
        equal({k:p.digest(v) for k,v in paths.items()},files,"Final executable or source bytes")
        equal(p.digest(model),s.GGUF,"Final GGUF SHA")
        intact()
    return doc


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("proof","time","audit"))
    parser.add_argument("--workers",type=int,choices=(2,4))
    parser.add_argument("--repo",type=Path,default=Path.cwd())
    parser.add_argument("--binary",type=Path)
    parser.add_argument("--server-sha")
    parser.add_argument("--checker",type=Path)
    parser.add_argument("--checker-sha")
    parser.add_argument("--upstream",type=Path,default=p.ROOT/"build/upstream/bin/check-desktop-logits")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--proof",type=Path)
    args=parser.parse_args()
    if args.phase=="audit":
        doc,h=p.read(args.out)
        p.verify(doc,*(p.read(args.proof) if args.proof else ()),server_sha=args.server_sha)
    else:
        need(args.binary and args.workers and p.is_sha(args.server_sha),
             "Use --workers, --binary and --server-sha")
        need((args.phase=="time")==bool(args.proof),"Only timings require --proof")
        need(not args.out.exists() and args.out.parent.is_dir(),"Fresh output file required")
        doc=run(args)
        raw=(json.dumps(doc,allow_nan=False,separators=(",",":"))+"\n").encode()
        with args.out.open("xb") as f:
            f.write(raw)
        doc,h=p.read(args.out)
        p.verify(doc,*(p.read(args.proof) if args.proof else ()),server_sha=args.server_sha)
    p.show(doc)
    print("PASS",h)


if __name__=="__main__":
    main()

